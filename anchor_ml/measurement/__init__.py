"""
The measurement harness and its scenarios.

* ``chain``: transaction probe, finality tracking, network description, preflight;
* ``runner``: cells, repetitions, seeded interleaving, summary and CSV output;
* ``registry``: scenarios runnable by key (``anchor-ml measure``);
* ``console``: the command-line flow of a measurement run;
* ``scenarios``: one module per scenario (XI ``sequential``, XII ``tx_matrix``,
  XIII ``batched``, XIV ``overhead``).
"""
