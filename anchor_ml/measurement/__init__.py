"""
The measurement harness and its scenarios.

* ``probe`` and ``transactions``: send one transaction and measure it;
* ``finality``: background tracking of ``safe`` and ``finalized``;
* ``environment``: the network description, written to each run file;
* ``preflight``: chain, role and balance checks, cost estimate;
* ``synthetic``: random record hashes and the setup model;
* ``runner``: cells, repetitions, seeded interleaving, summary and CSV output;
* ``registry``: scenarios runnable by key (``anchor-ml measure``);
* ``console``: the command-line flow of a measurement run;
* ``scenarios``: one module per scenario (XI ``sequential``, XII ``tx_matrix``,
  XIII ``batched``, XIV ``overhead``);
* ``benchmark``: the synthetic benchmark (``anchor-ml benchmark``), outside the
  harness and kept as it was, for comparison with earlier results.
"""
