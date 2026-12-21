Hybrid choice models
********************

Examples of discrete choice models with latent variables.

Technical report
----------------
The examples are described in the technical report
`Estimating hybrid choice models with Biogeme <https://transp-or.epfl.ch/documents/technicalReports/BierBenAWalk26.pdf>`_,
by Michel Bierlaire, Moshe Ben-Akiva, and Joan Walker (Report TRANSP-OR
260814).

Shared specification and estimator selection
--------------------------------------------
The supporting module ``hybrid_model_spec.py`` constructs the latent model,
measurement configuration, normalization, and choice probability with
availability. H02 uses the same latent model for its standalone MIMIC example.
H08 uses ``HybridEstimator.SEQ_X`` and writes separate ``_mimic`` and
``_seqx`` results, including full Murphy--Topel inference. H03--H05 use the
shared FIML expression with finite-difference Hessians and robust-aware
checkpoints. H09 uses ``HybridEstimator.SEQ_POSTERIOR`` and writes separate
``_mimic`` and ``_seqp`` results, including full Murphy--Topel inference and
the posterior-integrated conditional-choice objective. H08 and H09 are
self-contained. H10 instead loads H02's MIMIC YAML, adds a waiting-time
coefficient only to the choice utility, and writes only new ``_seqx`` results.
Run H02 before H10 so the saved first-stage estimates use the shared seed and
draw count required to reproduce the first-stage simulation.

H06 is intentionally retained as a generated, low-level FIML implementation for
inspecting the complete expression tree. H07 is build-only and demonstrates
parameter overrides without estimation.

See :doc:`/hybrid_estimation` for the complete workflow, mathematical formulas,
reporting instructions, and current limitations. The high-level coordinator
supports explicit first-stage reuse through ``first_stage_results``; it does not
provide automatic ``estimate_or_load`` checkpointing for the two-stage workflow.
