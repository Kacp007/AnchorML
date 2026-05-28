"""
provenance -- structured, versioned metadata describing exactly how a model
was trained, plus helpers to persist it off-chain and derive the on-chain
``provenanceHash`` / ``metadataURI``.
"""

from provenance.schema import (
    SCHEMA_VERSION,
    EnvironmentInfo,
    ModelProvenance,
    capture_environment,
)
from provenance.manifest import (
    build_model_provenance,
    write_manifest,
    provenance_hash,
)

__all__ = [
    "SCHEMA_VERSION",
    "EnvironmentInfo",
    "ModelProvenance",
    "capture_environment",
    "build_model_provenance",
    "write_manifest",
    "provenance_hash",
]
