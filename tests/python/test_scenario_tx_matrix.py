import unittest

from eth_abi import decode as abi_decode
from eth_account.typed_transactions import TypedTransaction
from hexbytes import HexBytes

from anchor_ml.chain import BlockchainService
from anchor_ml.core.csvio import read_csv
from fake_chain import FakeProject, FakeProvider, fake_web3, receipt, rpc_error
from anchor_ml.measurement.transactions import TX_COLUMNS
from anchor_ml.measurement.runner import SUMMARY_COLUMNS, Runner
from anchor_ml.measurement.scenarios.tx_matrix import Operation, TxMatrixScenario


class TxMatrixTestCase(unittest.TestCase):
    """Whole runs against the fake node, local profile (finality = inclusion)."""

    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy("localhost", 1337)
        self.ctx = self.project.context("localhost")
        self.provider = FakeProvider(chain_id=1337)
        self.provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0])
        self.bc = self.service(self.ctx, self.provider)

    @staticmethod
    def service(ctx, provider):
        return BlockchainService(context=ctx, web3=fake_web3(provider), sleep=lambda s: None)

    def run_matrix(self, bc=None, *, ops=(Operation.STORE,), model_id=1, warmup=1,
                   repetitions=3, **kw):
        bc = bc or self.bc
        scenario = TxMatrixScenario(bc, ops=ops, model_id=model_id, warmup=warmup)
        runner = Runner(bc, scenario, repetitions=repetitions, seed=1,
                        results=bc.ctx.results, log=lambda line: None, **kw)
        return runner.run()


class TxMatrixRunTests(TxMatrixTestCase):
    def test_complete_run_appends_to_the_cumulative_csv(self):
        result = self.run_matrix()
        self.assertIsNone(result.aborted)
        self.assertEqual(len(result.units), 4)
        self.assertEqual({u.payload.safe_source for u in result.units}, {"instant"})
        self.assertEqual(result.cumulative_path, self.ctx.results.tx_matrix_cumulative())
        self.assertEqual(result.cumulative_path.name, "localhost_tx_matrix.csv")
        self.assertIsNone(result.repetitions_path)  # only unit-level metrics

    def test_files_keep_their_names_and_the_raw_columns(self):
        result = self.run_matrix()
        self.assertEqual(result.raw_path, self.ctx.results.tx_matrix_raw(result.run_id))
        self.assertEqual(result.summary_path, self.ctx.results.tx_matrix_summary(result.run_id))
        raw = read_csv(result.raw_path)
        self.assertEqual(list(raw[0]), TX_COLUMNS)
        self.assertEqual([r["warmup"] for r in raw], ["True", "False", "False", "False"])

    def test_summary_uses_the_common_schema(self):
        result = self.run_matrix(ops=tuple(Operation), model_id=7, repetitions=2)
        rows = read_csv(result.summary_path)
        self.assertEqual(list(rows[0]), SUMMARY_COLUMNS)
        self.assertEqual({r["param"] for r in rows}, {"registerModel", "storeRecord"})
        self.assertEqual({r["scenario"] for r in rows}, {"tx_matrix"})
        self.assertEqual({r["level"] for r in rows}, {"unit", "drift"})
        drift = [r for r in rows if r["level"] == "drift"]
        self.assertEqual({r["param"] for r in drift}, {"registerModel", "storeRecord"})
        self.assertEqual({r["metric"] for r in drift}, {"inclusion_ms_per_1000_records"})
        gas = [r for r in rows if r["metric"] == "gas_used"]
        self.assertEqual({r["n"] for r in gas}, {"2"})
        # Instant finality: safe and finality times would repeat inclusion.
        self.assertFalse({"safe_ms", "finality_ms"} & {r["metric"] for r in rows})
        self.assertIn("inclusion_block_s", {r["metric"] for r in rows})
        self.assertEqual(read_csv(result.run_path)[0]["network"], "localhost")

    def test_operations_are_interleaved(self):
        result = self.run_matrix(ops=tuple(Operation), model_id=7, repetitions=6)
        orders = [[c.param for c in order] for order in result.visit_order]
        self.assertIn(["registerModel", "storeRecord"], orders)
        self.assertIn(["storeRecord", "registerModel"], orders)

    def test_an_rpc_error_aborts_without_touching_the_cumulative_csv(self):
        sent = []

        def send(params):
            if len(sent) == 2:
                raise ValueError("nonce too low")
            sent.append(params)
            return "0x" + f"{len(sent):064x}"

        self.provider.handlers["eth_sendRawTransaction"] = send
        result = self.run_matrix()
        self.assertIn("nonce too low", result.aborted)
        self.assertFalse(self.ctx.results.tx_matrix_cumulative().exists())
        self.assertEqual(len(read_csv(result.raw_path)), 2)
        self.assertIn("nonce too low", read_csv(result.run_path)[0]["incomplete"])

    def test_an_inclusion_timeout_keeps_the_stuck_transaction(self):
        self.provider.handlers["eth_getTransactionReceipt"] = lambda p: None
        result = self.run_matrix(inclusion_timeout_s=0.01)
        self.assertIn("ReceiptTimeout", result.aborted)
        self.assertEqual([u.payload.status for u in result.units], ["timeout"])
        self.assertEqual(read_csv(result.raw_path)[0]["status"], "timeout")

    def test_a_failing_network_description_aborts_like_any_rpc_error(self):
        self.provider.handlers["eth_getBlockByNumber"] = lambda p: rpc_error("rate limited", code=-32005)
        result = self.run_matrix()
        self.assertIn("rate limited", result.aborted)
        self.assertTrue(result.summary_path.exists())
        self.assertFalse(self.ctx.results.tx_matrix_cumulative().exists())

    def test_every_registered_model_version_is_distinct(self):
        sent = []

        def send(params):
            sent.append(params[0])
            return "0x" + f"{len(sent):064x}"

        self.provider.handlers["eth_sendRawTransaction"] = send
        result = self.run_matrix(ops=(Operation.REGISTER,), model_id=None, warmup=2,
                                 repetitions=2)
        self.assertIsNone(result.aborted)
        versions = []
        for raw in sent:
            data = bytes(TypedTransaction.from_bytes(HexBytes(raw)).as_dict()["data"])
            # registerModel(name, version, ...): the version is the second argument.
            versions.append(abi_decode(["string", "string"], data[4:], strict=False)[1])
        self.assertEqual(len(versions), 4)
        self.assertEqual(len(set(versions)), 4, versions)

    def test_store_without_a_model_id_registers_a_setup_model_first(self):
        # No ModelRegistered log in the fake receipt: the id comes from modelCount().
        self.provider.handlers["eth_call"] = lambda p: "0x" + f"{4:064x}"
        result = self.run_matrix(model_id=None, warmup=0, repetitions=1)
        self.assertIsNone(result.aborted)
        # setup registerModel + one storeRecord; only the latter is a unit.
        self.assertEqual(self.provider.methods().count("eth_sendRawTransaction"), 2)
        self.assertEqual(len(result.units), 1)
        self.assertEqual(result.units[0].payload.status, "success")

    def test_a_finality_timeout_is_written_but_never_appended(self):
        # Base Sepolia tracks the finalized tag; the fake chain never finalizes
        # block 101, so the run measures everything but cannot complete.
        self.project.deploy("baseSepolia", 84532)
        ctx = self.project.context("baseSepolia")
        provider = FakeProvider(chain_id=84532)
        provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0])
        result = self.run_matrix(self.service(ctx, provider), warmup=0, repetitions=2,
                                 finality_timeout_s=0.01)
        self.assertIsNone(result.aborted)
        self.assertIn("finality timeout", result.incomplete)
        self.assertEqual(len(read_csv(result.raw_path)), 2)
        self.assertIn("finality timeout", read_csv(result.run_path)[0]["incomplete"])
        self.assertIsNone(result.cumulative_path)
        self.assertFalse(ctx.results.tx_matrix_cumulative().exists())

    def test_rpc_url_keys_never_reach_the_abort_reason(self):
        ctx = self.project.context("localhost", RPC_URL="http://127.0.0.1:8545/key/SECRET99")

        def send(params):
            raise ConnectionError("cannot reach http://127.0.0.1:8545/key/SECRET99")

        self.provider.handlers["eth_sendRawTransaction"] = send
        result = self.run_matrix(self.service(ctx, self.provider), warmup=0, repetitions=1)
        self.assertNotIn("SECRET99", result.aborted)
        self.assertNotIn("SECRET99", read_csv(result.run_path)[0]["incomplete"])


class ResultFileTests(TxMatrixTestCase):
    def test_runs_append_to_the_network_cumulative_csv(self):
        first = self.run_matrix()
        second = self.run_matrix()
        cumulative = read_csv(self.ctx.results.tx_matrix_cumulative())
        self.assertEqual(list(cumulative[0]), SUMMARY_COLUMNS)
        self.assertEqual(len(cumulative), len(first.summary) + len(second.summary))

    def test_anvil_and_base_sepolia_never_share_a_file(self):
        self.project.deploy("baseSepolia", 84532)
        public = self.project.context("baseSepolia")
        provider = FakeProvider(chain_id=84532)
        provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0])
        written = []
        for bc, kw in ((self.bc, {}), (self.service(public, provider), {"track_finality": False})):
            result = self.run_matrix(bc, **kw)
            written.append({result.raw_path, result.summary_path, result.cumulative_path})
        self.assertFalse(written[0] & written[1])
        for path in written[0]:
            self.assertTrue(path.name.startswith("localhost_tx_matrix"), path.name)
        for path in written[1]:
            self.assertTrue(path.name.startswith("baseSepolia_tx_matrix"), path.name)


if __name__ == "__main__":
    unittest.main()
