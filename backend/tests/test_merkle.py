import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.hashing import keccak256
from merkle import (
    MerkleTree,
    leaf_hash,
    process_proof,
    proof_size_bytes,
    to_hex,
    verify,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "merkle_vectors.json"
VECTORS = json.loads(FIXTURE.read_text(encoding="utf-8"))["vectors"]


def _leaves(vector):
    return [leaf_hash(int(m), int(i), a, b) for m, i, a, b in vector["values"]]


def _flip(value: str) -> str:
    """The same hex hash with its last byte changed."""
    raw = bytearray.fromhex(value[2:])
    raw[-1] ^= 0x01
    return "0x" + raw.hex()


class KeccakTests(unittest.TestCase):
    def test_is_ethereum_keccak_not_sha3(self):
        self.assertEqual(
            keccak256(b"").hex(),
            "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470")


class GoldenVectorTests(unittest.TestCase):
    """Output pinned to @openzeppelin/merkle-tree (scripts/merkle-vectors.js)."""

    def test_fixture_covers_the_agreed_sizes(self):
        self.assertEqual([v["k"] for v in VECTORS], [1, 2, 3, 5, 10, 100])

    def test_leaf_hashes_match_the_reference(self):
        for vector in VECTORS:
            with self.subTest(k=vector["k"]):
                self.assertEqual([to_hex(h) for h in _leaves(vector)], vector["leaf_hashes"])

    def test_root_and_every_proof_match_the_reference(self):
        for vector in VECTORS:
            with self.subTest(k=vector["k"]):
                tree = MerkleTree.build(_leaves(vector))
                self.assertEqual(tree.leaf_count, vector["k"])
                self.assertEqual(to_hex(tree.root), vector["root"])
                self.assertEqual([[to_hex(h) for h in tree.proof(i)] for i in range(vector["k"])],
                                 vector["proofs"])

    def test_every_reference_proof_verifies(self):
        for vector in VECTORS:
            for i, proof in enumerate(vector["proofs"]):
                with self.subTest(k=vector["k"], i=i):
                    self.assertTrue(verify(vector["root"], vector["leaf_hashes"][i], proof))

    def test_a_single_leaf_is_its_own_root(self):
        vector = VECTORS[0]
        tree = MerkleTree.build(_leaves(vector))
        self.assertEqual(tree.root, tree.leaf(0))
        self.assertEqual(tree.proof(0), [])

    def test_proof_length_is_floor_or_ceil_of_log2_k(self):
        for vector in VECTORS:
            k = vector["k"]
            allowed = {math.floor(math.log2(k)), math.ceil(math.log2(k))}
            with self.subTest(k=k):
                self.assertTrue({len(p) for p in vector["proofs"]} <= allowed)
                self.assertEqual(proof_size_bytes(vector["proofs"][0]), 32 * len(vector["proofs"][0]))


class TamperingTests(unittest.TestCase):
    def test_a_flipped_byte_in_a_proof_is_rejected(self):
        for vector in VECTORS[1:]:
            root, leaves = vector["root"], vector["leaf_hashes"]
            for i, proof in enumerate(vector["proofs"]):
                for j in range(len(proof)):
                    bad = list(proof)
                    bad[j] = _flip(bad[j])
                    with self.subTest(k=vector["k"], i=i, j=j):
                        self.assertFalse(verify(root, leaves[i], bad))

    def test_a_flipped_leaf_or_root_is_rejected(self):
        for vector in VECTORS:
            root, leaves, proofs = vector["root"], vector["leaf_hashes"], vector["proofs"]
            for i in range(vector["k"]):
                with self.subTest(k=vector["k"], i=i):
                    self.assertFalse(verify(root, _flip(leaves[i]), proofs[i]))
                    self.assertFalse(verify(_flip(root), leaves[i], proofs[i]))

    def test_a_proof_does_not_verify_another_leaf(self):
        vector = VECTORS[4]  # k = 10
        self.assertFalse(verify(vector["root"], vector["leaf_hashes"][1], vector["proofs"][0]))

    def test_changing_any_leaf_field_changes_the_leaf(self):
        h1, h2 = "11" * 32, "22" * 32
        base = leaf_hash(7, 0, h1, h2)
        for other in (leaf_hash(8, 0, h1, h2), leaf_hash(7, 1, h1, h2),
                      leaf_hash(7, 0, h2, h2), leaf_hash(7, 0, h1, h1)):
            self.assertNotEqual(base, other)


class InputTests(unittest.TestCase):
    def test_hashes_are_accepted_as_hex_with_or_without_prefix_or_as_bytes(self):
        h1, h2 = "ab" * 32, "cd" * 32
        expected = leaf_hash(3, 4, "0x" + h1, "0x" + h2)
        self.assertEqual(leaf_hash(3, 4, h1, h2.upper()), expected)
        self.assertEqual(leaf_hash(3, 4, bytes.fromhex(h1), bytes.fromhex(h2)), expected)

    def test_values_outside_uint256_or_bytes32_are_refused(self):
        h = "11" * 32
        with self.assertRaises(ValueError):
            leaf_hash(-1, 0, h, h)
        with self.assertRaises(ValueError):
            leaf_hash(1 << 256, 0, h, h)
        with self.assertRaises(ValueError):
            leaf_hash(1, 0, "11" * 31, h)

    def test_an_empty_tree_is_refused(self):
        with self.assertRaises(ValueError):
            MerkleTree.build([])

    def test_proof_of_a_missing_leaf_is_refused(self):
        tree = MerkleTree.build(_leaves(VECTORS[2]))
        for i in (-1, 3):
            with self.assertRaises(IndexError):
                tree.proof(i)

    def test_leaves_are_addressed_in_the_order_given(self):
        leaves = _leaves(VECTORS[3])
        tree = MerkleTree.build(leaves)
        reversed_tree = MerkleTree.build(list(reversed(leaves)))
        self.assertEqual(tree.root, reversed_tree.root)
        for i, leaf in enumerate(leaves):
            self.assertEqual(tree.leaf(i), leaf)
            self.assertEqual(process_proof(leaf, tree.proof(i)), tree.root)


if __name__ == "__main__":
    unittest.main()
