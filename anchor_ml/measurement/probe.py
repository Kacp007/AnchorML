"""The transaction probe: :class:`TxProbe` sends a ``ContractCall`` one at a
time (sign, submit, wait for the receipt) and fills a ``TxMeasurement``. On
``INSTANT`` networks finality is inclusion; on ``TAG`` networks the
measurement is handed to the :class:`FinalityTracker`.

Time to inclusion runs from ``eth_sendRawTransaction`` returning until the
receipt is observed (resolution: the profile's ``receipt_poll_s``), plus the
coarser ``block.timestamp - submit time`` (1 s resolution; left empty in runs
with EVM snapshots, whose reverts rewind the block clock). Block timestamps
are fetched by :meth:`TxProbe.fill_block_timestamps` outside the timed series
and pipelines: after the run, and before every ``evm_revert`` that would drop
the blocks.

Each measurement also carries ``stored_records``, the number of items the
app's contracts hold before it (:meth:`TxProbe.count_stored_records` reads
them; every successful transaction adds one, as each of the app's writes
stores one item).
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple

from anchor_ml.anchoring.batches import SentTransaction
from anchor_ml.chain import ContractCall, receipt_cost, receipt_succeeded, to_hex
from anchor_ml.core.networks import FinalityMode, NetworkProfile
from anchor_ml.measurement.finality import FinalityTracker
from anchor_ml.measurement.transactions import SafeSource, TxMeasurement, WEI_PER_ETH, utc_iso


class TxProbe:
    """Sends calls one at a time and measures each as a :class:`TxMeasurement`.

    Every transaction it sends is kept in :attr:`sent`; the one still waiting
    for its receipt is :attr:`in_flight`, so an aborted run can report it.
    """

    def __init__(
        self,
        bc,
        *,
        run_id: str,
        tracker: Optional[FinalityTracker] = None,
        inclusion_timeout_s: Optional[float] = None,
    ):
        self.bc = bc
        self.w3 = bc.w3
        self.profile: NetworkProfile = bc.profile
        self.run_id = run_id
        self.tracker = tracker
        self.inclusion_timeout_s = inclusion_timeout_s
        self.sent: List[TxMeasurement] = []
        self.in_flight: Optional[TxMeasurement] = None
        # Items held by the app's contracts; None until read (or unreadable).
        self.stored_records: Optional[int] = None
        # False once the chain's clock stops following wall-clock time: each
        # ``evm_revert`` rewinds Anvil's block timestamps by the time the
        # reverted blocks covered, so ``inclusion_block_s`` would be wrong.
        self.block_clock_comparable = True

    def count_stored_records(self) -> Optional[int]:
        """Read the contracts' item counts (four ``eth_call``); None if any fails."""
        bc = self.bc
        try:
            self.stored_records = (bc.get_model_count() + bc.get_inference_count()
                                   + bc.get_batch_count() + bc.get_audit_count())
        except Exception:
            self.stored_records = None
        return self.stored_records

    def _send(self, call: ContractCall, *, op: str, iteration: int,
              warmup: bool) -> Tuple[TxMeasurement, Any]:
        sent = self.bc.sign_and_submit(call)
        m = TxMeasurement(
            run_id=self.run_id,
            network=self.profile.key,
            op=op,
            iteration=iteration,
            warmup=warmup,
            tx_hash=sent.tx_hash,
            nonce=sent.nonce,
            tx_type=sent.tx_type,
            submitted_at_utc=utc_iso(sent.submitted_unix),
            calldata_bytes=call.calldata_size,
            gas_limit=sent.gas_limit,
            sign_ms=sent.sign_ms,
            submit_rpc_ms=sent.submit_ms,
            submitted_perf=sent.submitted_perf,
            submitted_unix=sent.submitted_unix,
            stored_records=self.stored_records,
        )
        self.sent.append(m)
        self.in_flight = m
        receipt, seen_perf = self.bc.wait_for_receipt(sent.tx_hash, self.inclusion_timeout_s)
        m.inclusion_ms = (seen_perf - sent.submitted_perf) * 1000
        m.block_number = int(receipt["blockNumber"])
        m.block_hash = to_hex(receipt.get("blockHash"))
        m.status = "success" if receipt_succeeded(receipt) else "reverted"
        if m.status == "success" and self.stored_records is not None:
            self.stored_records += 1
        cost = receipt_cost(receipt)
        m.gas_used = cost.gas_used
        m.effective_gas_price_wei = cost.effective_gas_price_wei
        m.execution_cost_wei = cost.execution_cost_wei
        m.l1_fee_wei = cost.l1_fee_wei
        m.l1_gas_used = cost.l1_gas_used
        m.cost_wei = cost.total_cost_wei
        m.cost_eth = None if cost.total_cost_wei is None else cost.total_cost_wei / WEI_PER_ETH
        if self.profile.finality_mode is FinalityMode.INSTANT:
            m.safe_ms = m.inclusion_ms
            m.finality_ms = m.inclusion_ms
            m.safe_source = SafeSource.INSTANT.value
            m.reorged = False
        elif self.tracker is not None:
            self.tracker.track(m)
        self.in_flight = None
        return m, receipt

    def fill_block_timestamps(self) -> None:
        """Add block timestamps and ``inclusion_block_s`` to every sent
        transaction with a block (one ``eth_getBlockByNumber`` per block).

        A block whose hash is no longer the transaction's (reverted or
        reorganised away) leaves the timestamp empty.
        """
        blocks = {}
        for m in self.sent:
            if m.block_number is None or m.block_timestamp is not None:
                continue
            if m.block_number not in blocks:
                try:
                    block = self.w3.eth.get_block(m.block_number)
                    blocks[m.block_number] = (to_hex(block.get("hash")).lower(),
                                              int(block["timestamp"]))
                except Exception:
                    blocks[m.block_number] = ("", None)
            block_hash, timestamp = blocks[m.block_number]
            if m.block_hash and block_hash and block_hash != m.block_hash.lower():
                continue
            m.block_timestamp = timestamp
            if (m.block_timestamp is not None and m.submitted_unix
                    and self.block_clock_comparable):
                # Coarse (1 s block timestamps); may be slightly negative when
                # the block's slot started before the submit returned.
                m.inclusion_block_s = m.block_timestamp - m.submitted_unix

    def measure(self, call: ContractCall, *, op: str, iteration: int = 0,
                warmup: bool = False) -> TxMeasurement:
        """Send *call*, wait for its receipt and return the measurement."""
        return self._send(call, op=op, iteration=iteration, warmup=warmup)[0]

    def sender(self, *, op: str, iteration: int = 0, warmup: bool = False):
        """A ``batches.anchor_batch`` sender measured by this probe.

        The tx hash is reported only after the receipt is seen, so the batch
        file rewrite never counts towards the inclusion time.
        """

        def send(call: ContractCall, on_submitted: Callable[[str], None]) -> SentTransaction:
            m, receipt = self._send(call, op=op, iteration=iteration, warmup=warmup)
            on_submitted(m.tx_hash)
            return SentTransaction(m.tx_hash, receipt, m)

        return send
