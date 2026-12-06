"""
Measurement scenarios on one shared harness.

* ``chain``: transaction probe, finality tracking, network description, preflight;
* ``runner``: cells, repetitions, seeded interleaving, summary and CSV output;
* ``registry``: scenarios runnable by key from ``scripts/run_scenarios.py``;
* ``console``: the command-line flow both measurement scripts share;
* one module per scenario (``tx_matrix``: XII).
"""
