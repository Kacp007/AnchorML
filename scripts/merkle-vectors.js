// Golden vectors for anchor_ml/anchoring/merkle.py, produced by the reference
// implementation (@openzeppelin/merkle-tree StandardMerkleTree, the layout
// that OpenZeppelin's MerkleProof verifies on chain).

import { StandardMerkleTree } from "@openzeppelin/merkle-tree";
import { createHash } from "crypto";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const OUT = path.join(ROOT, "tests", "python", "fixtures", "merkle_vectors.json");
const LIBRARY = JSON.parse(
  fs.readFileSync(path.join(ROOT, "node_modules", "@openzeppelin", "merkle-tree", "package.json"), "utf8")
);

// abi.encode(uint256 modelId, uint256 index, bytes32 inputHash, bytes32 outputHash)
const LEAF_ENCODING = ["uint256", "uint256", "bytes32", "bytes32"];
// k = 1 (root = leaf, empty proof), odd sizes (unbalanced trees) and the
// sizes the measurements use.
const SIZES = [1, 2, 3, 5, 10, 100];
// k = 5 uses a model id wider than 64 bits to pin the full uint256 encoding.
const MODEL_IDS = { 5: 2n ** 255n + 12345n };

const sha256 = (text) => "0x" + createHash("sha256").update(text, "utf8").digest("hex");

function vector(k) {
  const modelId = (MODEL_IDS[k] ?? 7n).toString();
  // The record hashes are SHA-256 of text, like the app's query/answer hashes.
  const values = Array.from({ length: k }, (_, i) => [
    modelId,
    String(i),
    sha256(`query ${k}/${i}`),
    sha256(`answer ${k}/${i}`),
  ]);
  const tree = StandardMerkleTree.of(values, LEAF_ENCODING);
  return {
    k,
    values,
    leaf_hashes: values.map((value) => tree.leafHash(value)),
    root: tree.root,
    proofs: values.map((_, i) => tree.getProof(i)),
  };
}

// JSON with short arrays (value tuples, proofs) kept on one line.
function format(value, indent = "") {
  const inner = indent + "  ";
  if (Array.isArray(value)) {
    if (value.length <= 8 && value.every((v) => typeof v !== "object" || v === null)) {
      return JSON.stringify(value);
    }
    return "[\n" + value.map((v) => inner + format(v, inner)).join(",\n") + "\n" + indent + "]";
  }
  if (value !== null && typeof value === "object") {
    const entries = Object.entries(value).map(([key, v]) => `${inner}${JSON.stringify(key)}: ${format(v, inner)}`);
    return "{\n" + entries.join(",\n") + "\n" + indent + "}";
  }
  return JSON.stringify(value);
}

const doc = {
  generator: `${LIBRARY.name} ${LIBRARY.version} StandardMerkleTree (scripts/merkle-vectors.js)`,
  leaf_encoding: LEAF_ENCODING,
  vectors: SIZES.map(vector),
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, format(doc) + "\n");
console.log(`Wrote ${doc.vectors.length} vectors (k = ${SIZES.join(", ")}) to ${path.relative(ROOT, OUT)}`);
