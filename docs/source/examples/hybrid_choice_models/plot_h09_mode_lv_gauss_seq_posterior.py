"""
Posterior-integrated sequential estimation (SEQ) with a latent variable
=======================================================================

This example estimates the Gaussian hybrid mode choice model using the
posterior-integrated sequential estimator (SEQ). The latent-variable structure,
measurement configuration, normalization, and choice specification are provided
by the shared ``hybrid_model_spec`` module, so they are identical to those used
by the FIML and prior-integrated SEQ-x examples.

The high-level estimator performs both stages automatically:

- the MIMIC stage estimates the structural and measurement parameters;
- the choice stage integrates the choice probability over the posterior of the
  latent variable, with **all** first-stage estimates held fixed;
- the full Murphy--Topel covariance, including cross terms, is calculated and
  attached to the second-stage results.

The posterior-integrated objective is the FIML objective minus the first-stage
objective. It conditions on the indicators instead of discarding them, as in
prior-integrated SEQ-x. The conditional and first-stage scores are orthogonal in
population, so the cross-term correction is expected to be small relative to
the full covariance, although finite-sample estimates need not be exactly zero.
The two stages' maximized log-likelihoods, AICs, and BICs are kept separate and
are not compared with FIML or SEQ-x.

The script uses a fixed seed for reproducibility and writes both stage outputs
under ``saved_results``. It does not read a first-stage YAML file.

Michel Bierlaire
Fri Dec 18 2026
"""

from __future__ import annotations

from hybrid_model_spec import build_hybrid_model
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
# Estimate both stages with the high-level posterior-integrated coordinator.
# --------------------------------------------------------------------------
estimator = HybridChoiceEstimator(
    hybrid_model,
    database,
    model_name='plot_h09_model_lv_gauss_seq_posterior',
    output_directory='saved_results',
    number_of_draws=NUMBER_OF_DRAWS,
    seed=123,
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
# Inspect the Murphy--Topel decomposition. Posterior-integrated SEQ has
# orthogonal conditional and first-stage scores, so the cross-term correction
# should be small relative to the other covariance components.
if results.murphy_topel is not None:
    print('Naive second-stage covariance:')
    print(results.murphy_topel.naive_covariance)
    print('First-stage correction:')
    print(results.murphy_topel.first_stage_correction)
    print('Cross-term correction (expected to be approximately zero):')
    print(results.murphy_topel.cross_term_correction)
