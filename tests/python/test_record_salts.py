import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from anchor_ml.core.context import StateDir
from anchor_ml.core.hashing import SALT_BYTES, new_salt, sha256_salted_text
from anchor_ml.integrity.record_salts import (
    RecordSalts,
    SaltNotFound,
    find_salts,
    load_salts,
    record_hashes,
    salt_file_name,
    salt_record,
    save_salts,
)


class SaltedHashTests(unittest.TestCase):
    def test_salt_then_utf8_text(self):
        salt = bytes(range(32))
        self.assertEqual(sha256_salted_text(salt, "zażółć"),
                         hashlib.sha256(salt + "zażółć".encode("utf-8")).hexdigest())

    def test_a_salt_has_32_bytes(self):
        self.assertEqual(len(new_salt()), SALT_BYTES)
        self.assertNotEqual(new_salt(), new_salt())
        with self.assertRaises(ValueError):
            sha256_salted_text(b"short", "x")

    def test_salts_parse_from_hex_with_or_without_prefix(self):
        salts = RecordSalts.new()
        self.assertEqual(RecordSalts.from_hex(salts.input_hex, "0x" + salts.output_hex), salts)
        with self.assertRaises(ValueError):
            RecordSalts.from_hex("abcd", salts.output_hex)

    def test_input_and_output_get_their_own_salt(self):
        record = salt_record("same", "same")
        self.assertNotEqual(record.input_hash, record.output_hash)


class SaltStoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = StateDir(Path(tmp.name), "bench")

    def test_saved_salts_are_found_by_the_input_hash(self):
        record = salt_record("q", "a")
        path = save_salts(self.state, record, model_id=7)
        self.assertEqual(path, self.state.path(salt_file_name(record.input_hash)))
        self.assertEqual(path.parent.name, "bench")
        self.assertEqual(find_salts(self.state, "0x" + record.input_hash.upper()), record.salts)
        self.assertEqual(load_salts(self.state, record.input_hash), record.salts)
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(doc["model_id"], 7)
        self.assertEqual([p.name for p in path.parent.iterdir()], [path.name])

    def test_hashes_are_recomputed_from_the_stored_salts(self):
        record = salt_record("q", "a")
        save_salts(self.state, record)
        self.assertEqual(record_hashes(self.state, "q", "a", record.input_hash),
                         (record.input_hash, record.output_hash))

    def test_given_salts_take_precedence_over_the_store(self):
        record = salt_record("q", "a")
        self.assertEqual(record_hashes(self.state, "q", "a", record.input_hash, record.salts),
                         (record.input_hash, record.output_hash))

    def test_a_missing_salt_file_is_an_error_never_a_match(self):
        self.assertIsNone(find_salts(self.state, "11" * 32))
        with self.assertRaises(SaltNotFound) as caught:
            record_hashes(self.state, "q", "a", "11" * 32)
        self.assertIn("bench", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
