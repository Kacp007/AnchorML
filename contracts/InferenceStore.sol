// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

import {IAccessControl} from "@openzeppelin/contracts/access/IAccessControl.sol";

/**
 * @title InferenceStore
 * @dev Stores AI inference records on-chain for tamper-proof auditing.
 *      Each record links a user query hash to the model response hash,
 *      allowing future verification that neither was altered.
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

    event RecordStored(
        uint256 indexed recordId,
        address indexed user,
        uint256 modelId,
        bytes32 inputHash,
        bytes32 outputHash,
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
}
