"""
Gaussian MIMIC model: maximum likelihood estimation
===================================================

This example estimates a Gaussian MIMIC model with one latent variable and no
choice component. The observed Likert indicators are treated as continuous
responses and modeled with Gaussian measurement equations. Responses using the
type's neutral or missing labels (6 and -1 in this case) contribute a neutral
factor to the measurement likelihood and are therefore excluded from the
corresponding Gaussian measurement equation.

The latent-variable structure, measurement configuration, and normalization are
provided by the shared ``hybrid_model_spec`` module. This is the same latent
model used by the hybrid-choice examples, which makes this script a useful
standalone first-stage reference.

Finite-difference Hessians are used to report robust sandwich standard errors
without evaluating an analytical Hessian. Older checkpoints that provide only
BHHH inference are re-estimated with this configuration.

The script performs the following steps:

- build the shared latent-variable and measurement model,
- integrate over the latent variable using Monte Carlo draws,
- construct the corresponding log-likelihood,
- estimate the MIMIC model, or reload previously saved estimation results,
- display the estimated parameters as grouped pandas and LaTeX tables.

Michel Bierlaire
Mon Jun 15 2026, 09:54:37
"""

from __future__ import annotations

from hybrid_model_spec import MIMIC_NUMERICALLY_SAFE, MIMIC_SEED, build_latent_model
from number_of_draws import NUMBER_OF_DRAWS
from optima import read_data

import biogeme.biogeme_logging as blog
from biogeme.biogeme import BIOGEME
from biogeme.expressions import log
from biogeme.results_processing import (
    EstimateVarianceCovariance,
    EstimationResults,
    get_latex_estimated_parameters,
    get_latex_general_statistics,
    get_pandas_estimated_parameters,
)

logger = blog.get_screen_logger(level=blog.INFO)

# %%
# Load the Optima data and build the shared latent model.
# -------------------------------------------------------
database = read_data()
built_model = build_latent_model()

# %%
# Log-likelihood
# --------------
# The builder provides the Monte-Carlo integrated measurement likelihood.
# Taking its logarithm yields the log-likelihood used for maximum-likelihood
# estimation.
integrated_likelihood = built_model.integrated_likelihood
log_likelihood = log(integrated_likelihood)

# %%
# Estimate the model with Biogeme.
# --------------------------------
# Reuse a checkpoint only when it supports robust covariance and matches the
# draw count and seed used by H10 for Murphy--Topel differentiation.
biogeme = BIOGEME(
    database,
    log_likelihood,
    number_of_draws=NUMBER_OF_DRAWS,
    seed=MIMIC_SEED,
    calculating_second_derivatives='finite_differences',
    numerically_safe=MIMIC_NUMERICALLY_SAFE,
    max_iterations=5_000,
    group_of_parameters=built_model.parameter_groups,
)
biogeme.model_name = 'plot_h02_lv_mimic_gauss'

yaml_file_name = f'saved_results/{biogeme.model_name}.yaml'
try:
    results = EstimationResults.from_yaml_file(filename=yaml_file_name)
except FileNotFoundError:
    results = biogeme.estimate(yaml_file_name=yaml_file_name)
else:
    if (
        results.seed != MIMIC_SEED
        or results.number_of_draws != NUMBER_OF_DRAWS
        or not results.is_variance_covariance_available(EstimateVarianceCovariance.ROBUST)
    ):
        results = biogeme.estimate(yaml_file_name=yaml_file_name)

# %%
# Display a compact summary and the estimated parameters.
print(results.short_summary())
pandas_results = get_pandas_estimated_parameters(
    estimation_results=results,
    group_of_parameters=built_model.parameter_groups,
)
for group_name, pandas_table in pandas_results.items():
    print(group_name if group_name else 'Estimated parameters')
    print(pandas_table)

general_statistics = get_latex_general_statistics(estimation_results=results)
print(general_statistics)

estimated_parameters = get_latex_estimated_parameters(
    estimation_results=results,
    group_of_parameters=built_model.parameter_groups,
)
for group_name, latex_table in estimated_parameters.items():
    print(group_name if group_name else 'Estimated parameters')
    print(latex_table)
