// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

/**
 * @title ModelAudit
 * @dev Contract for storing and managing AI model audit records
 */
contract ModelAudit {
    
    struct AuditRecord {
        uint256 modelId;
        address auditor;
        uint256 timestamp;
        string auditType;
        string result;
        uint256 score;
        string reportHash;
        bool isPassed;
    }
    
    // Mapping from audit ID to AuditRecord
    mapping(uint256 => AuditRecord) public audits;
    
    // Counter for audit IDs
    uint256 public auditCount;
    
    // Mapping from model ID to audit IDs
    mapping(uint256 => uint256[]) public modelAudits;
    
    // Mapping from auditor address to audit IDs
    mapping(address => uint256[]) public auditorAudits;
    
    // Events
    event AuditRecorded(
        uint256 indexed auditId,
        uint256 indexed modelId,
        address indexed auditor,
        string auditType,
        bool isPassed,
        uint256 timestamp
    );
    
    event AuditUpdated(
        uint256 indexed auditId,
        string result,
        uint256 score,
        uint256 timestamp
    );
    
    /**
     * @dev Record a new audit
     * @param _modelId ID of the model being audited
     * @param _auditType Type of audit (e.g., "bias", "performance", "security")
     * @param _result Audit result summary
     * @param _score Numeric score (0-100)
     * @param _reportHash Hash of the full audit report
     * @param _isPassed Whether the audit passed
     */
    function recordAudit(
        uint256 _modelId,
        string memory _auditType,
        string memory _result,
        uint256 _score,
        string memory _reportHash,
        bool _isPassed
    ) public returns (uint256) {
        require(_modelId > 0, "Invalid model ID");
        require(_score <= 100, "Score must be between 0 and 100");
        require(bytes(_auditType).length > 0, "Audit type cannot be empty");
        
        auditCount++;
        uint256 auditId = auditCount;
        
        audits[auditId] = AuditRecord({
            modelId: _modelId,
            auditor: msg.sender,
            timestamp: block.timestamp,
            auditType: _auditType,
            result: _result,
            score: _score,
            reportHash: _reportHash,
            isPassed: _isPassed
        });
        
        modelAudits[_modelId].push(auditId);
        auditorAudits[msg.sender].push(auditId);
        
        emit AuditRecorded(
            auditId,
            _modelId,
            msg.sender,
            _auditType,
            _isPassed,
            block.timestamp
        );
        
        return auditId;
    }
    
    /**
     * @dev Get audit details by ID
     * @param _auditId ID of the audit
     */
    function getAudit(uint256 _auditId) public view returns (
        uint256 modelId,
        address auditor,
        uint256 timestamp,
        string memory auditType,
        string memory result,
        uint256 score,
        string memory reportHash,
        bool isPassed
    ) {
        require(_auditId > 0 && _auditId <= auditCount, "Invalid audit ID");
        AuditRecord memory audit = audits[_auditId];
        
        return (
            audit.modelId,
            audit.auditor,
            audit.timestamp,
            audit.auditType,
            audit.result,
            audit.score,
            audit.reportHash,
            audit.isPassed
        );
    }
    
    /**
     * @dev Get all audits for a specific model
     * @param _modelId ID of the model
     */
    function getAuditsByModel(uint256 _modelId) public view returns (uint256[] memory) {
        return modelAudits[_modelId];
    }
    
    /**
     * @dev Get all audits performed by a specific auditor
     * @param _auditor Address of the auditor
     */
    function getAuditsByAuditor(address _auditor) public view returns (uint256[] memory) {
        return auditorAudits[_auditor];
    }
    
    /**
     * @dev Update audit result (only auditor can update)
     * @param _auditId ID of the audit
     * @param _result New result
     * @param _score New score
     */
    function updateAudit(
        uint256 _auditId,
        string memory _result,
        uint256 _score
    ) public {
        require(_auditId > 0 && _auditId <= auditCount, "Invalid audit ID");
        require(audits[_auditId].auditor == msg.sender, "Only auditor can update");
        require(_score <= 100, "Score must be between 0 and 100");
        
        audits[_auditId].result = _result;
        audits[_auditId].score = _score;
        
        emit AuditUpdated(_auditId, _result, _score, block.timestamp);
    }
    
    /**
     * @dev Get the average audit score for a model
     * @param _modelId ID of the model
     */
    function getAverageScore(uint256 _modelId) public view returns (uint256) {
        uint256[] memory auditIds = modelAudits[_modelId];
        require(auditIds.length > 0, "No audits found for this model");
        
        uint256 totalScore = 0;
        for (uint256 i = 0; i < auditIds.length; i++) {
            totalScore += audits[auditIds[i]].score;
        }
        
        return totalScore / auditIds.length;
    }
}
