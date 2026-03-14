// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

/**
 * @title InferenceStore
 * @dev Stores AI inference records on-chain for tamper-proof auditing.
 *      Each record links a user query hash to the model response hash,
 *      allowing future verification that neither was altered.
 */
contract InferenceStore {

    struct InferenceRecord {
        address user;
        bytes32 inputHash;
        bytes32 outputHash;
        uint256 timestamp;
        string modelId;
    }

    mapping(uint256 => InferenceRecord) public records;
    uint256 public recordCount;

    mapping(address => uint256[]) private userRecords;

    event RecordStored(
        uint256 indexed recordId,
        address indexed user,
        string modelId,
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
        string memory _modelId,
        bytes32 _inputHash,
        bytes32 _outputHash
    ) public returns (uint256) {
        require(_inputHash != bytes32(0), "Input hash cannot be empty");
        require(_outputHash != bytes32(0), "Output hash cannot be empty");
        require(bytes(_modelId).length > 0, "Model ID cannot be empty");

        recordCount++;
        uint256 recordId = recordCount;

        records[recordId] = InferenceRecord({
            user: msg.sender,
            inputHash: _inputHash,
            outputHash: _outputHash,
            timestamp: block.timestamp,
            modelId: _modelId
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
        bytes32 inputHash,
        bytes32 outputHash,
        uint256 timestamp,
        string memory modelId
    ) {
        require(_recordId > 0 && _recordId <= recordCount, "Invalid record ID");
        InferenceRecord memory r = records[_recordId];
        return (r.user, r.inputHash, r.outputHash, r.timestamp, r.modelId);
    }

    /**
     * @dev Get all record IDs belonging to a user.
     */
    function getRecordsByUser(address _user) public view returns (uint256[] memory) {
        return userRecords[_user];
    }

    /**
     * @dev Verify that the supplied hashes match what was stored on-chain.
     *      Returns true only if both input and output hashes match.
     */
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
