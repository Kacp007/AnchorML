// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

import {IAccessControl} from "@openzeppelin/contracts/access/IAccessControl.sol";
import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";

/**
 * @title InferenceStore
 * @dev Stores AI inference records on-chain for tamper-proof auditing.
 *      Each record links a user query hash to the model response hash,
 *      allowing future verification that neither was altered.
 *
 *      Records are anchored either one per transaction (storeRecord) or as a
 *      batch: one Merkle root commits to k records of one model
 *      (storeBatchRoot). Batch trees follow OpenZeppelin's StandardMerkleTree:
 *      double-hashed leaves of abi.encode(modelId, index, inputHash,
 *      outputHash) and sorted-pair keccak256 nodes, so anyone can check a
 *      record's inclusion proof with verifyBatchRecord.
 */
contract InferenceStore {
    bytes32 public constant AUDITOR_ROLE = keccak256("AUDITOR_ROLE");
    IAccessControl public immutable accessRegistry;

    error AuditorRoleRequired(address account);

    constructor(address _accessRegistry) {
        require(_accessRegistry != address(0), "Access registry cannot be zero");
        accessRegistry = IAccessControl(_accessRegistry);
    }

    modifier onlyAuditor() {
        if (!accessRegistry.hasRole(AUDITOR_ROLE, msg.sender)) {
            revert AuditorRoleRequired(msg.sender);
        }
        _;
    }

    struct InferenceRecord {
        address user;
        uint64 timestamp;
        uint256 modelId;
        bytes32 inputHash;
        bytes32 outputHash;
    }

    mapping(uint256 => InferenceRecord) public records;
    uint256 public recordCount;

    mapping(address => uint256[]) private userRecords;

    // Same metadata as an InferenceRecord (submitter, time, model, the
    // commitment) in the same number of storage slots, so the cost of the
    // two anchoring strategies differs only by strategy.
    struct BatchRecord {
        address submitter;
        uint64 timestamp;
        uint256 modelId;
        bytes32 root;
        uint256 count;
    }

    mapping(uint256 => BatchRecord) public batches;
    uint256 public batchCount;

    mapping(address => uint256[]) private userBatches;

    event RecordStored(
        uint256 indexed recordId,
        address indexed user,
        uint256 modelId,
        bytes32 inputHash,
        bytes32 outputHash,
        uint256 timestamp
    );

    event BatchRootStored(
        uint256 indexed batchId,
        address indexed submitter,
        uint256 indexed modelId,
        bytes32 root,
        uint256 count,
        uint256 timestamp
    );

    /**
     * @dev Store a new inference record.
     * @param _modelId  Identifier of the model used for inference
     * @param _inputHash  SHA-256 hash of the user query
     * @param _outputHash SHA-256 hash of the model response
     */
    function storeRecord(
        uint256 _modelId,
        bytes32 _inputHash,
        bytes32 _outputHash
    ) public onlyAuditor returns (uint256) {
        require(_inputHash != bytes32(0), "Input hash cannot be empty");
        require(_outputHash != bytes32(0), "Output hash cannot be empty");
        require(_modelId > 0, "Model ID cannot be empty");

        recordCount++;
        uint256 recordId = recordCount;

        records[recordId] = InferenceRecord({
            user: msg.sender,
            timestamp: uint64(block.timestamp),
            modelId: _modelId,
            inputHash: _inputHash,
            outputHash: _outputHash
        });

        userRecords[msg.sender].push(recordId);

        emit RecordStored(
            recordId,
            msg.sender,
            _modelId,
            _inputHash,
            _outputHash,
            block.timestamp
        );

        return recordId;
    }

    /**
     * @dev Retrieve a single inference record.
     */
    function getRecord(uint256 _recordId) public view returns (
        address user,
        uint64 timestamp,
        uint256 modelId,
        bytes32 inputHash,
        bytes32 outputHash
    ) {
        require(_recordId > 0 && _recordId <= recordCount, "Invalid record ID");
        InferenceRecord memory r = records[_recordId];
        return (r.user, r.timestamp, r.modelId, r.inputHash, r.outputHash);
    }

    function getRecordsByUser(address _user) public view returns (uint256[] memory) {
        return userRecords[_user];
    }

    function verifyRecord(
        uint256 _recordId,
        bytes32 _inputHash,
        bytes32 _outputHash
    ) public view returns (bool) {
        require(_recordId > 0 && _recordId <= recordCount, "Invalid record ID");
        InferenceRecord memory r = records[_recordId];
        return r.inputHash == _inputHash && r.outputHash == _outputHash;
    }

    // ------------------------------------------------------------------
    // Batched anchoring
    // ------------------------------------------------------------------

    /**
     * @dev Anchor a batch of inference records of one model by its Merkle root.
     * @param _root    Root of the batch tree (see batchLeaf for the leaves)
     * @param _count   Number of records in the batch (leaf indexes 0.._count-1)
     * @param _modelId Model every record of the batch belongs to
     */
    function storeBatchRoot(
        bytes32 _root,
        uint256 _count,
        uint256 _modelId
    ) public onlyAuditor returns (uint256) {
        require(_root != bytes32(0), "Batch root cannot be empty");
        require(_count > 0, "Batch cannot be empty");
        require(_modelId > 0, "Model ID cannot be empty");

        batchCount++;
        uint256 batchId = batchCount;

        batches[batchId] = BatchRecord({
            submitter: msg.sender,
            timestamp: uint64(block.timestamp),
            modelId: _modelId,
            root: _root,
            count: _count
        });

        userBatches[msg.sender].push(batchId);

        emit BatchRootStored(batchId, msg.sender, _modelId, _root, _count, block.timestamp);

        return batchId;
    }

    function getBatch(uint256 _batchId) public view returns (
        address submitter,
        uint64 timestamp,
        uint256 modelId,
        bytes32 root,
        uint256 count
    ) {
        require(_batchId > 0 && _batchId <= batchCount, "Invalid batch ID");
        BatchRecord memory b = batches[_batchId];
        return (b.submitter, b.timestamp, b.modelId, b.root, b.count);
    }

    function getBatchesByUser(address _user) public view returns (uint256[] memory) {
        return userBatches[_user];
    }

    /**
     * @dev The leaf committing to one batched record: StandardMerkleTree's
     *      double hash, which keeps leaves distinct from inner nodes.
     */
    function batchLeaf(
        uint256 _modelId,
        uint256 _index,
        bytes32 _inputHash,
        bytes32 _outputHash
    ) public pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(_modelId, _index, _inputHash, _outputHash))));
    }

    /**
     * @dev Whether record `_index` of batch `_batchId` has these hashes.
     *      The leaf is built with the batch's model, so a proof only holds
     *      for the model the batch was anchored under.
     */
    function verifyBatchRecord(
        uint256 _batchId,
        uint256 _index,
        bytes32 _inputHash,
        bytes32 _outputHash,
        bytes32[] calldata _proof
    ) public view returns (bool) {
        require(_batchId > 0 && _batchId <= batchCount, "Invalid batch ID");
        BatchRecord memory b = batches[_batchId];
        if (_index >= b.count) {
            return false;
        }
        return MerkleProof.verifyCalldata(_proof, b.root, batchLeaf(b.modelId, _index, _inputHash, _outputHash));
    }
}
