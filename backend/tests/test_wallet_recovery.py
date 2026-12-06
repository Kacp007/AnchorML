import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.wallet import resolve_wallet_transaction

TX = {"from": "0x" + "cd" * 20, "to": "0x" + "a4" * 20, "data": "0x1234"}
H = "0x" + "ab" * 32


class _Finder:
    def __init__(self, answer=None):
        self.answer = answer
        self.calls = []

    def __call__(self, tx, since_block):
        self.calls.append((tx, since_block))
        return self.answer


class WalletRecoveryTests(unittest.TestCase):
    def test_pending_never_searches_the_chain(self):
        finder = _Finder(answer=H)  # an identical earlier tx exists
        outcome = resolve_wallet_transaction("pending", None, TX, 90, finder)
        self.assertEqual(outcome.status, "pending")
        self.assertIsNone(outcome.tx_hash)
        self.assertEqual(finder.calls, [])

    def test_success_uses_the_hash_metamask_returned(self):
        finder = _Finder()
        outcome = resolve_wallet_transaction("success", H, TX, 90, finder)
        self.assertEqual((outcome.status, outcome.tx_hash, outcome.recovered), ("success", H, False))
        self.assertEqual(finder.calls, [])

    def test_error_recovers_a_tx_mined_since_the_prompt(self):
        finder = _Finder(answer=H)
        outcome = resolve_wallet_transaction("error", "nonce too low", TX, 90, finder)
        self.assertEqual((outcome.status, outcome.tx_hash, outcome.recovered), ("success", H, True))
        self.assertEqual(finder.calls, [(TX, 90)])

    def test_error_without_a_match_is_an_error(self):
        outcome = resolve_wallet_transaction("error", "User rejected", TX, 90, _Finder())
        self.assertEqual(outcome.status, "error")
        self.assertIn("User rejected", outcome.error)

    def test_error_without_a_prompt_block_never_searches(self):
        finder = _Finder(answer=H)
        outcome = resolve_wallet_transaction("error", "boom", TX, None, finder)
        self.assertEqual(outcome.status, "error")
        self.assertEqual(finder.calls, [])

    def test_a_failing_search_is_reported_as_the_wallet_error(self):
        def broken(tx, since_block):
            raise ConnectionError("rpc down")

        outcome = resolve_wallet_transaction("error", "nonce too low", TX, 90, broken)
        self.assertEqual(outcome.status, "error")
        self.assertIn("nonce too low", outcome.error)


if __name__ == "__main__":
    unittest.main()
