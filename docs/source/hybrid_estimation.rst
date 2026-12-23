Hybrid choice estimation
========================

This page describes the high-level API for estimating a hybrid choice model
with full-information maximum likelihood (FIML), prior-integrated sequential
estimation (SEQ-Prior), or posterior-integrated sequential estimation
(SEQ-Post). These estimators use
the same behavioral specification; they differ in how the likelihood is
decomposed and optimized.

The main objects are
:func:`~biogeme.latent_variables.hybrid_choice.build_hybrid_choice_model` and
:class:`~biogeme.latent_variables.hybrid_estimation.HybridChoiceEstimator`.
The latent-variable specification, normalization, and expression-building steps
are the same as in the other hybrid-choice examples.

A complete workflow
-------------------

The following example is schematic. The functions ``resolve_model``,
``generate_utility_functions``, ``generate_availability``, and ``read_data`` are
the same functions used in the Optima hybrid-choice examples. Replace them with
the corresponding functions for your application.

.. code-block:: python

   from biogeme.latent_variables import (
       HybridChoiceEstimator,
       HybridEstimator,
       build_biogeme_model,
       build_hybrid_choice_model,
       resolve_model,
   )
   from biogeme.models import logit
   from biogeme.results_processing import get_pandas_estimated_parameters

   # Resolve and build the latent-variable and measurement model as usual.
   resolved_model = resolve_model(
       latent_variables=latent_variables,
       likert_indicators=likert_indicators,
       likert_types=likert_types,
       measurement_configuration=measurement_configuration,
       context=context,
       normalization_plan=normalization_plan,
   )
   built_model = build_biogeme_model(resolved_model)

   # Construct the choice probability conditional on the latent expressions.
   utilities = generate_utility_functions(built_model.latent_expressions)
   availability = generate_availability()
   conditional_choice_likelihood = logit(utilities, availability, Choice)

   # Associate the two components once.
   hybrid_model = build_hybrid_choice_model(
       built_model,
       conditional_choice_likelihood,
   )

   # Reuse the database and Biogeme configuration for either estimator.
   estimator = HybridChoiceEstimator(
       hybrid_model,
       database,
       model_name='my_hybrid_model',
       number_of_draws=50_000,
       seed=123,
       numerically_safe=True,
       calculating_second_derivatives='analytical',
   )

   fiml_results = estimator.estimate(HybridEstimator.FIML)
   seqx_results = estimator.estimate(HybridEstimator.SEQ_X)

   # Murphy--Topel is the default for the SEQ-Prior second stage when available.
   seqx_parameter_tables = get_pandas_estimated_parameters(
       seqx_results.second_stage
   )

The FIML call returns an ordinary
:class:`~biogeme.results_processing.estimation_results.EstimationResults`
object. The SEQ-Prior call returns a
:class:`~biogeme.results_processing.two_stage_results.TwoStageEstimationResults`
object with ``first_stage`` and ``second_stage`` attributes.

The executable Optima example
:doc:`/auto_examples/hybrid_choice_models/plot_h08_mode_lv_gauss_seq` uses this workflow and passes
``output_directory='saved_results'`` so that the MIMIC and SEQ-Prior outputs are
written in that directory.

Reusing first-stage results
---------------------------

Sequential estimation allows the choice specification to be modified without
repeating first-stage optimization. Pass either an
:class:`~biogeme.results_processing.estimation_results.EstimationResults` object
or a YAML filename through ``first_stage_results``:

.. code-block:: python

   from biogeme.results_processing import EstimationResults

   first_stage = EstimationResults.from_yaml_file(
       filename='saved_results/plot_h02_lv_mimic_gauss.yaml'
   )
   seqx_results = estimator.estimate(
       HybridEstimator.SEQ_X,
       first_stage_results=first_stage,
   )

   # Equivalently, pass the filename directly.
   seqx_results = estimator.estimate(
       HybridEstimator.SEQ_X,
       first_stage_results='saved_results/plot_h02_lv_mimic_gauss.yaml',
   )

The same option is available with ``HybridEstimator.SEQ_POSTERIOR``. It is
rejected for FIML. A relative filename is resolved before the coordinator enters
its ``output_directory``.

The returned ``first_stage`` is the loaded object, and only the choice stage is
optimized. No new MIMIC output is written. SEQ-Prior fixes the saved values of
``choice_first_stage_parameters``; SEQ-Post fixes all
``first_stage_parameters``. The two-stage metadata records whether the first
stage was ``'estimated'`` or ``'loaded'``, its originating model name, and the
source filename when applicable. This provenance is also stored in the
second-stage YAML as ``sequential_metadata``.

Loaded results must describe the **unchanged** first-stage specification and a
compatible sample. The coordinator checks convergence, optimization
completeness, database name, sample dimensions, required parameter values, and
the Monte Carlo configuration. A different model name is allowed. These checks
cannot prove that two different symbolic specifications are behaviorally
identical, so reusing results after changing the structural or measurement model
remains a user error even when the parameter names happen to match.

Only first-stage optimization is skipped. Murphy--Topel still evaluates
first-stage scores and Hessians and all required cross-Hessians. Consequently,
the complete first-stage parameter block must be present when covariance
calculation is requested. Stored gradients, Hessians, and BHHH matrices are not
required from the YAML file.

Newly generated estimation YAML files record the random seed. A seed mismatch
produces a warning because derivative evaluation uses newly reconstructed draws;
the original live draw manager is not serialized. Older YAML files without seed
provenance remain accepted, but exact draw compatibility cannot be checked for
them.

The executable example
:doc:`/auto_examples/hybrid_choice_models/plot_h10_mode_lv_gauss_seq_reuse`
loads H02's results, adds a waiting-time coefficient only to the choice utility,
and writes only second-stage outputs. This explicit reuse is distinct from
automatic ``estimate_or_load`` checkpointing, which is not provided for the
two-stage coordinator.

Likelihoods used by the estimators
----------------------------------

Let :math:`\Lambda_n^I` be the conditional measurement likelihood and
:math:`P_n` the conditional choice probability. FIML maximizes the logarithm of
the integrated joint likelihood:

.. math::

   \ell_n^{\mathrm{FIML}}
   = \log \int \Lambda_n^I P_n f(x_n^*\mid x_n;\alpha)\,dx_n^*.

SEQ-Prior uses the same components in two stages. The first stage estimates the
structural and measurement parameters :math:`\theta_1` using the MIMIC
likelihood:

.. math::

   \ell_{1n}(\theta_1)
   = \log \int \Lambda_n^I f(x_n^*\mid x_n;\alpha)\,dx_n^*.

The second stage fixes :math:`\theta_1` at its first-stage estimate and
maximizes the prior-integrated marginal-choice likelihood:

.. math::

   \ell_{2n}(\hat\theta_1,\theta_2)
   = \log \int P_n f(x_n^*\mid x_n;\hat\alpha)\,dx_n^*.

SEQ-Post uses the same first stage, but its second stage fixes
**all** first-stage parameters and maximizes the conditional-choice likelihood
integrated over the posterior density :math:`f(x_n^*\mid x_n,I_n;\theta_1)`:

.. math::

   \ell_{2n}^{\mathrm{post}}(\hat\theta_1,\theta_2)
   = \ell_n^{\mathrm{FIML}} - \ell_{1n}
   = \log \operatorname{MC}(\Lambda_n^I P_n)
   - \log \operatorname{MC}(\Lambda_n^I).

During second-stage optimization, the coordinator evaluates the fixed
per-observation MIMIC contributions once using the second-stage draws and
caches them in a private database. The joint numerator is evaluated at each
iteration. The original symbolic expression remains available for
Murphy--Topel differentiation with respect to the first-stage parameters.

The posterior is obtained by Bayes' theorem and combines the structural density
with the measurement likelihood. This is different from SEQ-Prior,
which discards the indicators in the second stage. The executable example
:doc:`/auto_examples/hybrid_choice_models/plot_h09_mode_lv_gauss_seq_posterior`
uses this workflow and writes separate ``_mimic`` and ``_seqp`` outputs.

Parameter blocks and frozen draws
---------------------------------

The hybrid builder infers the parameter blocks from the expressions:

* ``first_stage_parameters`` contains the free parameters in the integrated
  measurement likelihood;
* ``second_stage_parameters`` contains the additional free parameters in the
  choice expression;
* ``choice_first_stage_parameters`` contains the first-stage parameters that
  actually occur in the choice expression.

For SEQ-Prior, only the last group is fixed during second-stage optimization. For
SEQ-Post, **all** ``first_stage_parameters`` are fixed because
the measurement likelihood appears in both the numerator and denominator of the
conditional-choice objective. In both cases, the original symbolic expression is
retained for differentiation. Fixed normalization parameters and fixed choice
parameters remain fixed.

When both stages are estimated in one call, the differentiation evaluators reuse
the populated draw managers from the completed estimation stages. Thus scores
and Hessians are evaluated with the same simulated likelihood as the
corresponding optimization, including when multiple draw variables are present
or the seed is zero. When first-stage results are loaded, its evaluator and draw
manager are reconstructed under the current estimator configuration instead;
the second stage still reuses its own populated manager.

Murphy--Topel inference
-----------------------

For SEQ-Prior, the default is to calculate the full Hessian-based Murphy--Topel
covariance. Both ``calculating_second_derivatives='analytical'`` and
``'finite_differences'`` are supported, and the differentiation evaluators use
the same mode as the estimation stages. The ``'never'`` mode is compatible only
with point estimation: requesting Murphy--Topel with that mode raises an error
before either stage is estimated. If only point estimates are needed, the
covariance calculation can be disabled explicitly:

.. code-block:: python

   seqx_results = estimator.estimate(
       HybridEstimator.SEQ_X,
       calculate_murphy_topel=False,
   )

Let :math:`s_{1n}` and :math:`s_{2n}` be the individual scores, and let
:math:`A_{11}`, :math:`A_{22}`, and :math:`A_{21}` be average negative Hessian
blocks. Define

.. math::

   \Omega_1 = N^{-1}\sum_n s_{1n}s_{1n}',\qquad
   \Omega_2 = N^{-1}\sum_n s_{2n}s_{2n}',\qquad
   \Gamma = N^{-1}\sum_n s_{2n}s_{1n}'.

With :math:`C=A_{22}^{-1}A_{21}A_{11}^{-1}`, the reported covariance is

.. math::

   \widehat{\operatorname{Var}}(\hat\theta_2)=\frac1N\left[
   A_{22}^{-1}\Omega_2A_{22}^{-1}
   +C\Omega_1C'
   -A_{22}^{-1}\Gamma C'
   -C\Gamma'A_{22}^{-1}
   \right].

The last two terms are required for SEQ-Prior because its first- and second-stage
scores are generally correlated. For SEQ-Post, the conditional
and first-stage scores are orthogonal in population, so the cross-term
correction is expected to be small relative to the full covariance, although
finite-sample estimates need not be exactly zero. The result is available as
``seqx_results.murphy_topel`` and is also attached to
``seqx_results.second_stage``. Standard reporting functions therefore use it
automatically. To select it explicitly, use
:class:`~biogeme.results_processing.variance_covariance.EstimateVarianceCovariance.MURPHY_TOPEL`.

The two stages' maximized log-likelihoods, AICs, and BICs are kept separate.
They are not summed or presented as comparable FIML statistics.

Current limitations
-------------------

* Panel data and sampling weights are not supported for Murphy--Topel.
* A production two-stage bootstrap is not implemented. Sequential estimators
  reject ``run_bootstrap=True`` rather than bootstrapping only the second stage.
* The high-level coordinator supports explicit ``first_stage_results`` reuse,
  but does not provide automatic ``estimate_or_load`` checkpointing for the
  complete two-stage workflow.
* SEQ-Prior requires the usual identification and regularity conditions. Its
  consistency is particularly transparent in the standard ICLV case, where
  indicators do not enter the utility directly. A warning is issued when an
  observed indicator occurs directly in the choice expression.

API reference
-------------

* :class:`~biogeme.latent_variables.hybrid_choice.BuiltHybridChoiceModel`
* :func:`~biogeme.latent_variables.hybrid_choice.build_hybrid_choice_model`
* :class:`~biogeme.latent_variables.hybrid_estimation.HybridChoiceEstimator`
* :class:`~biogeme.latent_variables.hybrid_estimation.HybridEstimator`
* :class:`~biogeme.results_processing.murphy_topel.MurphyTopelResults`
* :class:`~biogeme.results_processing.two_stage_results.TwoStageEstimationResults`
