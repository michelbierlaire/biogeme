"""
Ordered-probit hybrid mode choice model: full-information maximum likelihood
============================================================================

This example estimates a hybrid mode choice model with one latent variable and
ordered-probit measurement equations. The observed Likert indicators are treated
as ordinal responses. Their thresholds, the latent-variable model, and the
choice-model parameters are estimated jointly.

The model is the ordered-probit counterpart of
``plot_h04_mode_lv_ordlogit_simult``. The hybrid structure, the latent variable,
the choice utilities, and the FIML estimation strategy are the same. Only the
ordinal measurement distribution changes: the indicator probabilities are based
on normal cumulative distributions instead of logistic cumulative distributions.

The shared ``hybrid_model_spec`` module supplies the semantic specification,
ordered-probit measurement configuration, normalization, and choice probability
with availability.

Finite-difference Hessians are used to report robust sandwich standard errors
without evaluating an analytical Hessian. Older checkpoints that provide only
BHHH inference are re-estimated with this configuration.

The script performs the following steps:

- build the shared latent-variable and ordered-probit measurement model,
- construct the choice probability with availability,
- build the hybrid model and its FIML objective,
- estimate the hybrid model, or reload previously saved estimation results,
- display the estimated parameters as grouped pandas and LaTeX tables.

Michel Bierlaire
Sat Jun 13 2026, 15:13:40
"""

from __future__ import annotations

from hybrid_model_spec import build_hybrid_model
from number_of_draws import NUMBER_OF_DRAWS
from optima import read_data

import biogeme.biogeme_logging as blog
from biogeme.biogeme import BIOGEME
from biogeme.latent_variables import MeasurementModel
from biogeme.results_processing import (
    EstimateVarianceCovariance,
    EstimationResults,
    get_latex_estimated_parameters,
    get_latex_general_statistics,
    get_pandas_estimated_parameters,
)

logger = blog.get_screen_logger(level=blog.INFO)

# %%
# Load the Optima data and build the shared ordered-probit hybrid specification.
# ------------------------------------------------------------------------------------------
database = read_data()
hybrid_model = build_hybrid_model(MeasurementModel.ORDERED_PROBIT)
log_likelihood = hybrid_model.fiml_log_likelihood

# %%
# Estimate the model with Biogeme.
# --------------------------------
# Existing results are reloaded only when they support robust covariance.
# Older BHHH-only checkpoints are re-estimated with finite-difference Hessians.
biogeme = BIOGEME(
    database,
    log_likelihood,
    number_of_draws=NUMBER_OF_DRAWS,
    calculating_second_derivatives='finite_differences',
    max_iterations=5_000,
    group_of_parameters=hybrid_model.fiml_parameter_groups,
)
biogeme.model_name = 'plot_h05_mode_lv_ordprobit_simult'

yaml_file_name = f'saved_results/{biogeme.model_name}.yaml'
try:
    results = EstimationResults.from_yaml_file(filename=yaml_file_name)
except FileNotFoundError:
    results = biogeme.estimate(yaml_file_name=yaml_file_name)
else:
    if not results.is_variance_covariance_available(EstimateVarianceCovariance.ROBUST):
        results = biogeme.estimate(yaml_file_name=yaml_file_name)

# %%
# Display a compact summary and the estimated parameters.
print(results.short_summary())
pandas_results = get_pandas_estimated_parameters(
    estimation_results=results,
    group_of_parameters=hybrid_model.fiml_parameter_groups,
)
for group_name, pandas_table in pandas_results.items():
    print(group_name if group_name else 'Estimated parameters')
    print(pandas_table)

general_statistics = get_latex_general_statistics(estimation_results=results)
print(general_statistics)

estimated_parameters = get_latex_estimated_parameters(
    estimation_results=results,
    group_of_parameters=hybrid_model.fiml_parameter_groups,
)
for group_name, latex_table in estimated_parameters.items():
    print(group_name if group_name else 'Estimated parameters')
    print(latex_table)
