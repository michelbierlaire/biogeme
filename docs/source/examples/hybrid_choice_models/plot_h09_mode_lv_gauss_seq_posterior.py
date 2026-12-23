"""
Posterior-integrated sequential estimation (SEQ-Post) with a latent variable
============================================================================

This example estimates the Gaussian hybrid mode choice model using the
posterior-integrated sequential estimator (SEQ-Post). The latent-variable structure,
measurement configuration, normalization, and choice specification are provided
by the shared ``hybrid_model_spec`` module, so they are identical to those used
by the FIML and SEQ-Prior examples.

The high-level estimator performs both stages automatically:

- the MIMIC stage estimates the structural and measurement parameters;
- the choice stage integrates the choice probability over the posterior of the
  latent variable, with **all** first-stage estimates held fixed;
- the full Murphy--Topel covariance, including cross terms, is calculated and
  attached to the second-stage results.

The posterior-integrated objective is the FIML objective minus the first-stage
objective. During second-stage optimization, the fixed per-observation MIMIC
contributions are computed once using the second-stage draws and cached. The
joint numerator is evaluated at each iteration, while the original symbolic
expression is retained for Murphy--Topel differentiation. The objective
conditions on the indicators instead of discarding them, as in
SEQ-Prior. With a correctly specified conditional choice
likelihood, the conditional and first-stage scores are orthogonal in
population. The cross-term correction can still be nonzero in a finite sample.
The two stages' maximized log-likelihoods, AICs, and BICs are kept separate and
are not compared with FIML or SEQ-Prior.

The script uses a fixed seed for reproducibility and writes both stage outputs
under ``saved_results``. Compatible saved results are reused on subsequent runs.

Michel Bierlaire
Tue Dec 22 2026, 18:31:53
"""

from __future__ import annotations

from pathlib import Path

from hybrid_model_spec import MIMIC_SEED, build_hybrid_model, load_sequential_results
from number_of_draws import NUMBER_OF_DRAWS
from optima import read_data

import biogeme.biogeme_logging as blog
from biogeme.latent_variables import HybridChoiceEstimator, HybridEstimator
from biogeme.results_processing import (
    get_latex_estimated_parameters,
    get_latex_general_statistics,
    get_pandas_estimated_parameters,
)

logger = blog.get_screen_logger(level=blog.INFO)

# %%
# Load the Optima data and build the shared hybrid specification.
# ---------------------------------------------------------------
database = read_data()
hybrid_model = build_hybrid_model()

# %%
# Load both stages if available, or estimate them with the high-level posterior-integrated coordinator.
# -----------------------------------------------------------------------------------------------------
try:
    results = load_sequential_results(
        Path('saved_results/plot_h09_model_lv_gauss_seq_posterior_mimic.yaml'),
        Path('saved_results/plot_h09_model_lv_gauss_seq_posterior_seqp.yaml'),
        HybridEstimator.SEQ_POSTERIOR,
        seed=MIMIC_SEED,
        number_of_draws=NUMBER_OF_DRAWS,
    )
except (FileNotFoundError, ValueError):
    estimator = HybridChoiceEstimator(
        hybrid_model,
        database,
        model_name='plot_h09_model_lv_gauss_seq_posterior',
        output_directory='saved_results',
        number_of_draws=NUMBER_OF_DRAWS,
        seed=MIMIC_SEED,
        numerically_safe=True,
        calculating_second_derivatives='finite_differences',
        max_iterations=5_000,
    )
    results = estimator.estimate(HybridEstimator.SEQ_POSTERIOR)

# %%
# Display the two stage summaries and the corrected second-stage parameters.
print(results.short_summary())
print(results.first_stage.short_summary())
print(results.second_stage.short_summary())

pandas_results = get_pandas_estimated_parameters(
    estimation_results=results.second_stage,
    group_of_parameters=hybrid_model.second_stage_parameter_groups,
)
for group_name, pandas_table in pandas_results.items():
    print(group_name if group_name else 'Estimated parameters')
    print(pandas_table)

general_statistics = get_latex_general_statistics(
    estimation_results=results.second_stage
)
print(general_statistics)

estimated_parameters = get_latex_estimated_parameters(
    estimation_results=results.second_stage,
    group_of_parameters=hybrid_model.second_stage_parameter_groups,
)
for group_name, latex_table in estimated_parameters.items():
    print(group_name if group_name else 'Estimated parameters')
    print(latex_table)

# %%
# Inspect the Murphy--Topel decomposition. If the conditional choice likelihood
# is correctly specified, the population cross terms vanish.
covariance_results = results.second_stage.raw_estimation_results
if covariance_results.murphy_topel is not None:
    print('Naive second-stage covariance:')
    print(covariance_results.murphy_topel_naive_covariance)
    print('First-stage correction:')
    print(covariance_results.murphy_topel_first_stage_correction)
    print('Cross-term correction:')
    print(covariance_results.murphy_topel_cross_term_correction)
