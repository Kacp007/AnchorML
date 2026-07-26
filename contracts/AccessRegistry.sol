// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import {AccessControl} from "@openzeppelin/contracts/access/AccessControl.sol";

/**
 * @title AccessRegistry
 * @dev Single source of truth for application roles.
 *
 * Every authenticated address is a read-only user. AUDITOR_ROLE enables
 * state-changing audit operations. DEFAULT_ADMIN_ROLE manages auditors and is
 * also granted AUDITOR_ROLE so an administrator can exercise all workflows.
 */
contract AccessRegistry is AccessControl {
    bytes32 public constant AUDITOR_ROLE = keccak256("AUDITOR_ROLE");

    constructor(address initialAdmin, address initialAuditor) {
        require(initialAdmin != address(0), "Admin cannot be zero");

        _grantRole(DEFAULT_ADMIN_ROLE, initialAdmin);
        _grantRole(AUDITOR_ROLE, initialAdmin);

        if (initialAuditor != address(0) && initialAuditor != initialAdmin) {
            _grantRole(AUDITOR_ROLE, initialAuditor);
        }
    }
}
