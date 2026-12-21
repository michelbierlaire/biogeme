"""
Prior-integrated sequential estimation (SEQ-x) with a latent variable
=====================================================================

This example estimates the Gaussian hybrid mode choice model using the
prior-integrated sequential estimator (SEQ-x). The latent-variable structure,
measurement configuration, normalization, and choice specification are provided
by the shared ``hybrid_model_spec`` module, so they are identical to those used
by the FIML example.

The high-level estimator performs both stages automatically:

- the MIMIC stage estimates the structural and measurement parameters;
- the choice stage integrates the choice probability over the structural
  density, with the first-stage estimates held fixed;
- the full Murphy--Topel covariance, including cross terms, is calculated and
  attached to the second-stage results using finite-difference Hessians.

The script uses a fixed seed for reproducibility and writes both stage outputs
under ``saved_results``. It does not read a first-stage YAML file.

Michel Bierlaire
Mon Jun 15 2026, 09:54:37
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
# Estimate both stages with the high-level SEQ-x coordinator.
# -----------------------------------------------------------
estimator = HybridChoiceEstimator(
    hybrid_model,
    database,
    model_name='plot_h08_model_lv_gauss_seq',
    output_directory='saved_results',
    number_of_draws=NUMBER_OF_DRAWS,
    seed=123,
    numerically_safe=True,
    calculating_second_derivatives='finite_differences',
    max_iterations=5_000,
)
results = estimator.estimate(HybridEstimator.SEQ_X)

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
