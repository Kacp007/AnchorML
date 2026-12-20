"""
Merkle trees for batched anchoring, byte-compatible with OpenZeppelin.

The layout is ``StandardMerkleTree`` from ``@openzeppelin/merkle-tree``, which
``MerkleProof`` checks on chain (``InferenceStore.verifyBatchRecord``), so a
proof built here verifies in the contract and vice versa (ADR 0001):

* leaf = keccak256(keccak256(abi.encode(uint256 modelId, uint256 index,
  bytes32 inputHash, bytes32 outputHash))): hashed twice, so a 64-byte inner
  node can never pass for a leaf;
* leaves are sorted by hash and stored at the end of an array-form complete
  binary tree (root at position 0, children of ``i`` at ``2i+1`` and ``2i+2``);
* an inner node is keccak256 of its two children in ascending order, so a
  proof needs no left/right flags;
* a proof lists the sibling hashes from the leaf up to the root. A batch of one
  has root = leaf and an empty proof.

Pure: no chain access and no I/O. Hashes come back as raw 32-byte values;
inputs also accept hex, with or without ``0x``. ``tests/python/fixtures/merkle_vectors.json``
(from ``scripts/merkle-vectors.js``) pins the output to the reference library.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple, Union

from anchor_ml.core.hashing import hash_to_bytes32, keccak256

HashLike = Union[bytes, bytearray, str]

HASH_BYTES = 32
# The leaf's ABI types, in order (the OZ library calls this the leaf encoding).
LEAF_ENCODING = ("uint256", "uint256", "bytes32", "bytes32")
_UINT256_LIMIT = 1 << 256


def to_bytes32(value: HashLike) -> bytes:
    """A 32-byte hash from raw bytes or hex (with or without ``0x``)."""
    if isinstance(value, (bytes, bytearray)):
        if len(value) != HASH_BYTES:
            raise ValueError(f"Expected {HASH_BYTES} bytes, got {len(value)}")
        return bytes(value)
    return hash_to_bytes32(value)


def _uint256(value: int, name: str) -> bytes:
    number = int(value)
    if not 0 <= number < _UINT256_LIMIT:
        raise ValueError(f"{name} does not fit in uint256: {value}")
    return number.to_bytes(32, "big")


def leaf_hash(model_id: int, index: int, input_hash: HashLike, output_hash: HashLike) -> bytes:
    """The batch leaf of one inference record (``InferenceStore.batchLeaf``)."""
    encoded = (_uint256(model_id, "model id") + _uint256(index, "index")
               + to_bytes32(input_hash) + to_bytes32(output_hash))
    return keccak256(keccak256(encoded))


def node_hash(a: bytes, b: bytes) -> bytes:
    """An inner node: keccak256 of the two children, smaller first."""
    return keccak256(a + b if a <= b else b + a)


def process_proof(leaf: HashLike, proof: Sequence[HashLike]) -> bytes:
    """The root that *proof* leads to from *leaf*."""
    node = to_bytes32(leaf)
    for sibling in proof:
        node = node_hash(node, to_bytes32(sibling))
    return node


def verify(root: HashLike, leaf: HashLike, proof: Sequence[HashLike]) -> bool:
    """Whether *proof* places *leaf* under *root*, as ``MerkleProof.verify`` decides."""
    return process_proof(leaf, proof) == to_bytes32(root)


def proof_size_bytes(proof: Sequence[HashLike]) -> int:
    """Size of a proof as calldata hashes: 32 bytes each."""
    return HASH_BYTES * len(proof)


@dataclass(frozen=True)
class MerkleTree:
    """A built tree. Leaves are addressed by the position they were given in."""

    nodes: Tuple[bytes, ...]
    # positions[i]: where the i-th leaf passed to build() sits in ``nodes``.
    positions: Tuple[int, ...]

    @classmethod
    def build(cls, leaves: Sequence[HashLike]) -> "MerkleTree":
        """Build the tree over *leaves* (already hashed), in StandardMerkleTree layout."""
        hashed = [to_bytes32(leaf) for leaf in leaves]
        count = len(hashed)
        if count == 0:
            raise ValueError("A Merkle tree needs at least one leaf")
        size = 2 * count - 1
        nodes: List[bytes] = [b""] * size
        positions = [0] * count
        # Ascending hash order (stable for equal hashes), filled from the end.
        for rank, given in enumerate(sorted(range(count), key=hashed.__getitem__)):
            position = size - 1 - rank
            nodes[position] = hashed[given]
            positions[given] = position
        for i in range(size - 1 - count, -1, -1):
            nodes[i] = node_hash(nodes[2 * i + 1], nodes[2 * i + 2])
        return cls(tuple(nodes), tuple(positions))

    @property
    def root(self) -> bytes:
        return self.nodes[0]

    @property
    def leaf_count(self) -> int:
        return len(self.positions)

    def leaf(self, i: int) -> bytes:
        """The hash of the i-th leaf given to :meth:`build`."""
        return self.nodes[self._position(i)]

    def proof(self, i: int) -> List[bytes]:
        """Inclusion proof of the i-th leaf given to :meth:`build`."""
        position = self._position(i)
        proof: List[bytes] = []
        while position > 0:
            # Odd positions are left children: the sibling is to the right.
            proof.append(self.nodes[position + 1 if position % 2 else position - 1])
            position = (position - 1) // 2
        return proof

    def _position(self, i: int) -> int:
        if not 0 <= i < len(self.positions):
            raise IndexError(f"Leaf {i} is not in a tree of {len(self.positions)} leaves")
        return self.positions[i]


def to_hex(value: bytes) -> str:
    """``0x``-prefixed lowercase hex, the form the EVM tooling prints."""
    return "0x" + bytes(value).hex()
