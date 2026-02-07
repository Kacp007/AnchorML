// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

/**
 * @title AIModelRegistry
 * @dev Contract for registering and managing AI models on blockchain
 */
contract AIModelRegistry {
    
    struct AIModel {
        string modelName;
        string modelVersion;
        bytes32 modelHash;
        address owner;
        uint256 timestamp;
        string modelType;
        string description;
        bool isActive;
    }
    
    // Mapping from model ID to AIModel
    mapping(uint256 => AIModel) public models;
    
    // Counter for model IDs
    uint256 public modelCount;
    
    // Mapping from owner address to their model IDs
    mapping(address => uint256[]) public ownerModels;
    
    // Events
    event ModelRegistered(
        uint256 indexed modelId,
        string modelName,
        bytes32 modelHash,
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
     * @dev Register a new AI model
     * @param _modelName Name of the AI model
     * @param _modelVersion Version of the model
     * @param _modelHash Hash of the model file (SHA256)
     * @param _modelType Type of the model (e.g., CNN, RNN, Transformer)
     * @param _description Description of the model
     */
    function registerModel(
        string memory _modelName,
        string memory _modelVersion,
        bytes32 _modelHash,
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
            msg.sender,
            block.timestamp
        );
        
        return modelId;
    }
    
    /**
     * @dev Get model details by ID
     * @param _modelId ID of the model
     */
    function getModel(uint256 _modelId) public view returns (
        string memory modelName,
        string memory modelVersion,
        bytes32 modelHash,
        address owner,
        uint256 timestamp,
        string memory modelType,
        string memory description,
        bool isActive
    ) {
        require(_modelId > 0 && _modelId <= modelCount, "Invalid model ID");
        AIModel memory model = models[_modelId];
        
        return (
            model.modelName,
            model.modelVersion,
            model.modelHash,
            model.owner,
            model.timestamp,
            model.modelType,
            model.description,
            model.isActive
        );
    }
    
    /**
     * @dev Deactivate a model (only owner can deactivate)
     * @param _modelId ID of the model
     */
    function deactivateModel(uint256 _modelId) public {
        require(_modelId > 0 && _modelId <= modelCount, "Invalid model ID");
        require(models[_modelId].owner == msg.sender, "Only owner can deactivate");
        require(models[_modelId].isActive, "Model already deactivated");
        
        models[_modelId].isActive = false;
        
        emit ModelDeactivated(_modelId, msg.sender, block.timestamp);
    }
    
    /**
     * @dev Update model description (only owner can update)
     * @param _modelId ID of the model
     * @param _description New description
     */
    function updateModelDescription(uint256 _modelId, string memory _description) public {
        require(_modelId > 0 && _modelId <= modelCount, "Invalid model ID");
        require(models[_modelId].owner == msg.sender, "Only owner can update");
        
        models[_modelId].description = _description;
        
        emit ModelUpdated(_modelId, _description, block.timestamp);
    }
    
    /**
     * @dev Get all model IDs owned by an address
     * @param _owner Address of the owner
     */
    function getModelsByOwner(address _owner) public view returns (uint256[] memory) {
        return ownerModels[_owner];
    }
    
    /**
     * @dev Verify if a hash matches a registered model
     * @param _modelId ID of the model
     * @param _hash Hash to verify
     */
    function verifyModelHash(uint256 _modelId, bytes32 _hash) public view returns (bool) {
        require(_modelId > 0 && _modelId <= modelCount, "Invalid model ID");
        return models[_modelId].modelHash == _hash;
    }
}
