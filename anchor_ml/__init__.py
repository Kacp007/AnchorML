"""anchor-ml: blockchain-anchored audit trail for machine-learning models.

Subpackages:

* ``core``: network context, configuration, canonical hashing, statistics, CSV;
* ``chain``: the blockchain service (every contract read and write) and wallets;
* ``anchoring``: Merkle trees and batched anchoring of inference records;
* ``integrity``: artifact re-hashing and tampering demonstrations;
* ``provenance``: provenance manifests;
* ``training`` and ``inference``: pluggable trainers and inference backends;
* ``measurement``: the measurement harness and its scenarios;
* ``cli``: the ``anchor-ml`` command.

Importing the package imports no subpackage.
"""

__version__ = "2.0.0"
