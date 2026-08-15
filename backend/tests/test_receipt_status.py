import sys
import unittest
from pathlib import Path

from hexbytes import HexBytes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.blockchain import canonical_calldata, receipt_succeeded


class CalldataTests(unittest.TestCase):
    def test_bytes_and_hex_strings_agree(self):
        raw = bytes.fromhex("aabb")
        self.assertEqual(canonical_calldata(raw), "0xaabb")
        self.assertEqual(canonical_calldata(HexBytes(raw)), "0xaabb")
        self.assertEqual(canonical_calldata("0xAABB"), "0xaabb")
        self.assertEqual(canonical_calldata("AABB"), "0xaabb")

    def test_empty_values_are_0x(self):
        self.assertEqual(canonical_calldata(None), "0x")
        self.assertEqual(canonical_calldata(b""), "0x")


class ReceiptStatusTests(unittest.TestCase):
    def test_integer_status_one_succeeds(self):
        self.assertTrue(receipt_succeeded({"status": 1}))
        self.assertFalse(receipt_succeeded({"status": 0}))

    def test_hexbytes_status_one_succeeds(self):
        # web3.py sometimes stores status as HexBytes(b"\x01"); `!= 1` is True
        # for that object, which used to mark a mined MetaMask tx as reverted.
        self.assertTrue(receipt_succeeded({"status": HexBytes(b"\x01")}))
        self.assertFalse(receipt_succeeded({"status": HexBytes(b"\x00")}))


if __name__ == "__main__":
    unittest.main()
