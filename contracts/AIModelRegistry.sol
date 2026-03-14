// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

/**
 * @title AIModelRegistry
 * @dev Register and manage AI models on-chain with full training provenance:
 *      model hash, dataset hash, training parameters, evaluation metrics,
 *      and an optional IPFS CID for off-chain storage.
 */
contract AIModelRegistry {

    struct AIModel {
        string modelName;
        string modelVersion;
        bytes32 modelHash;
        bytes32 datasetHash;
        string trainingParams;
        uint256 accuracy;       // scaled x100, e.g. 9500 = 95.00%
        string ipfsCid;
        address owner;
        uint256 timestamp;
        string modelType;
        string description;
        bool isActive;
    }

    mapping(uint256 => AIModel) public models;
    uint256 public modelCount;
    mapping(address => uint256[]) public ownerModels;

    event ModelRegistered(
        uint256 indexed modelId,
        string modelName,
        bytes32 modelHash,
        bytes32 datasetHash,
        address indexed owner,
        uint256 timestamp
    );

    event ModelDeactivated(
        uint256 indexed modelId,
        address indexed owner,
        uint256 timestamp
    );

    event ModelUpdated(
        uint256 indexed modelId,
        string description,
        uint256 timestamp
    );

    /**
     * @dev Register a new AI model with training provenance metadata.
     */
    function registerModel(
        string memory _modelName,
        string memory _modelVersion,
        bytes32 _modelHash,
        bytes32 _datasetHash,
        string memory _trainingParams,
        uint256 _accuracy,
        string memory _ipfsCid,
        string memory _modelType,
        string memory _description
    ) public returns (uint256) {
        require(bytes(_modelName).length > 0, "Model name cannot be empty");
        require(_modelHash != bytes32(0), "Model hash cannot be empty");

        modelCount++;
        uint256 modelId = modelCount;

        models[modelId] = AIModel({
            modelName: _modelName,
            modelVersion: _modelVersion,
            modelHash: _modelHash,
            datasetHash: _datasetHash,
            trainingParams: _trainingParams,
            accuracy: _accuracy,
            ipfsCid: _ipfsCid,
            owner: msg.sender,
            timestamp: block.timestamp,
            modelType: _modelType,
            description: _description,
            isActive: true
        });

        ownerModels[msg.sender].push(modelId);

        emit ModelRegistered(
            modelId,
            _modelName,
            _modelHash,
            _datasetHash,
            msg.sender,
            block.timestamp
        );

        return modelId;
    }

    /**
     * @dev Get model details by ID.
     */
    function getModel(uint256 _modelId) public view returns (
        string memory modelName,
        string memory modelVersion,
        bytes32 modelHash,
        bytes32 datasetHash,
        string memory trainingParams,
        uint256 accuracy,
        string memory ipfsCid,
        address owner,
        uint256 timestamp,
        string memory modelType,
        string memory description,
        bool isActive
    ) {
        require(_modelId > 0 && _modelId <= modelCount, "Invalid model ID");
        AIModel memory m = models[_modelId];
        return (
            m.modelName, m.modelVersion, m.modelHash,
            m.datasetHash, m.trainingParams, m.accuracy, m.ipfsCid,
            m.owner, m.timestamp, m.modelType, m.description, m.isActive
        );
    }

    function deactivateModel(uint256 _modelId) public {
        require(_modelId > 0 && _modelId <= modelCount, "Invalid model ID");
        require(models[_modelId].owner == msg.sender, "Only owner can deactivate");
        require(models[_modelId].isActive, "Model already deactivated");

        models[_modelId].isActive = false;
        emit ModelDeactivated(_modelId, msg.sender, block.timestamp);
    }

    function updateModelDescription(uint256 _modelId, string memory _description) public {
        require(_modelId > 0 && _modelId <= modelCount, "Invalid model ID");
        require(models[_modelId].owner == msg.sender, "Only owner can update");

        models[_modelId].description = _description;
        emit ModelUpdated(_modelId, _description, block.timestamp);
    }

    function getModelsByOwner(address _owner) public view returns (uint256[] memory) {
        return ownerModels[_owner];
    }

    function verifyModelHash(uint256 _modelId, bytes32 _hash) public view returns (bool) {
        require(_modelId > 0 && _modelId <= modelCount, "Invalid model ID");
        return models[_modelId].modelHash == _hash;
    }
}
