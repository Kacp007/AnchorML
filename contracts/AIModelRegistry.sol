// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

import {IAccessControl} from "@openzeppelin/contracts/access/IAccessControl.sol";

/**
 * @title AIModelRegistry
 * @dev Register and manage AI models on-chain with full training provenance:
 *      model hash, dataset hash, training parameters, evaluation metrics,
 *      and an optional IPFS CID for off-chain storage.
 */
contract AIModelRegistry {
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

    struct AIModel {
        address owner;
        uint64 timestamp;
        uint32 accuracy;       // scaled x100, e.g. 9500 = 95.00%
        bool isActive;
        bytes32 modelHash;
        bytes32 datasetHash;
        bytes32 provenanceHash; // SHA-256 of the off-chain provenance manifest
        string modelName;
        string modelVersion;
        string trainingParams;
        string ipfsCid;
        string modelType;
        string description;
        string metadataURI;     // pointer to the full provenance manifest
    }

    mapping(uint256 => AIModel) public models;
    uint256 public modelCount;
    mapping(address => uint256[]) public ownerModels;

    event ModelRegistered(
        uint256 indexed modelId,
        string modelName,
        bytes32 modelHash,
        bytes32 datasetHash,
        bytes32 provenanceHash,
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
        uint32 _accuracy,
        string memory _ipfsCid,
        string memory _modelType,
        string memory _description,
        bytes32 _provenanceHash,
        string memory _metadataURI
    ) public onlyAuditor returns (uint256) {
        require(bytes(_modelName).length > 0, "Model name cannot be empty");
        require(_modelHash != bytes32(0), "Model hash cannot be empty");

        modelCount++;
        uint256 modelId = modelCount;

        models[modelId] = AIModel({
            owner: msg.sender,
            timestamp: uint64(block.timestamp),
            accuracy: _accuracy,
            isActive: true,
            modelHash: _modelHash,
            datasetHash: _datasetHash,
            provenanceHash: _provenanceHash,
            modelName: _modelName,
            modelVersion: _modelVersion,
            trainingParams: _trainingParams,
            ipfsCid: _ipfsCid,
            modelType: _modelType,
            description: _description,
            metadataURI: _metadataURI
        });

        ownerModels[msg.sender].push(modelId);

        emit ModelRegistered(
            modelId,
            _modelName,
            _modelHash,
            _datasetHash,
            _provenanceHash,
            msg.sender,
            block.timestamp
        );

        return modelId;
    }

    /**
     * @dev Get model details by ID.
     */
    function getModel(uint256 _modelId) public view returns (
        address owner,
        uint64 timestamp,
        uint32 accuracy,
        bool isActive,
        bytes32 modelHash,
        bytes32 datasetHash,
        string memory modelName,
        string memory modelVersion,
        string memory trainingParams,
        string memory ipfsCid,
        string memory modelType,
        string memory description,
        bytes32 provenanceHash,
        string memory metadataURI
    ) {
        require(_modelId > 0 && _modelId <= modelCount, "Invalid model ID");
        AIModel memory m = models[_modelId];
        return (
            m.owner, m.timestamp, m.accuracy, m.isActive,
            m.modelHash, m.datasetHash, m.modelName, m.modelVersion,
            m.trainingParams, m.ipfsCid, m.modelType, m.description,
            m.provenanceHash, m.metadataURI
        );
    }

    function deactivateModel(uint256 _modelId) public onlyAuditor {
        require(_modelId > 0 && _modelId <= modelCount, "Invalid model ID");
        require(models[_modelId].owner == msg.sender, "Only owner can deactivate");
        require(models[_modelId].isActive, "Model already deactivated");

        models[_modelId].isActive = false;
        emit ModelDeactivated(_modelId, msg.sender, block.timestamp);
    }

    function updateModelDescription(
        uint256 _modelId,
        string memory _description
    ) public onlyAuditor {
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
