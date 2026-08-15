import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.formatting import format_accuracy, format_duration_ms, format_timestamp
from core.hashing import hash_to_bytes32, normalize_hash


class NormalizeHashTests(unittest.TestCase):
    """Hashes arrive bare from Python, 0x-prefixed from Solidity, and pasted
    by users in any case; every comparison must agree on one form."""

    def test_all_spellings_of_one_digest_agree(self):
        digest = "AB" * 32
        forms = [digest, digest.lower(), f"0x{digest}", f"  0x{digest.lower()}  "]
        self.assertEqual({normalize_hash(f) for f in forms}, {"ab" * 32})

    def test_empty_and_missing_values_normalize_to_empty(self):
        for value in ("", "   ", None):
            self.assertEqual(normalize_hash(value), "")

    def test_bytes32_conversion_accepts_either_prefix(self):
        digest = "ab" * 32
        self.assertEqual(hash_to_bytes32(digest), hash_to_bytes32(f"0x{digest}"))
        self.assertEqual(len(hash_to_bytes32(digest)), 32)

    def test_bytes32_rejects_a_wrong_length_digest(self):
        with self.assertRaises(ValueError):
            hash_to_bytes32("abcd")


class FormattingTests(unittest.TestCase):
    def test_accuracy_is_rendered_from_basis_points(self):
        self.assertEqual(format_accuracy(9550), "95.50%")
        self.assertEqual(format_accuracy(10000), "100.00%")

    def test_generative_models_report_no_accuracy_rather_than_zero(self):
        # Seq2seq and causal-LM runs register 0; "0.00%" would read as a model
        # that gets everything wrong.
        for value in (0, -1, None, "not-a-number"):
            self.assertEqual(format_accuracy(value), "n/a")

    def test_timestamps_are_utc_and_tolerate_a_missing_value(self):
        self.assertEqual(format_timestamp(1700000000), "2023-11-14 22:13")
        self.assertEqual(format_timestamp(0), "-")
        self.assertEqual(format_timestamp(None), "-")

    def test_durations_switch_unit_at_sensible_thresholds(self):
        self.assertEqual(format_duration_ms(12.34), "12.3 ms")
        self.assertEqual(format_duration_ms(2500), "2.50 s")
        self.assertEqual(format_duration_ms(120000), "2.00 min")
        self.assertEqual(format_duration_ms(None), "n/a")


if __name__ == "__main__":
    unittest.main()
