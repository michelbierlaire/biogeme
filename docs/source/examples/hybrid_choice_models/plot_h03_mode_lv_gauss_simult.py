"""
Gaussian hybrid mode choice model: full-information maximum likelihood
======================================================================

This example estimates a hybrid mode choice model by full-information maximum
likelihood (FIML), using one latent variable and Gaussian measurement equations.
The observed Likert indicators are treated as continuous responses. Responses
using the type's neutral or missing labels (6 and -1 in this case) contribute a
neutral factor to the measurement likelihood and are therefore excluded from the
corresponding Gaussian measurement equation.

The latent-variable structure, measurement configuration, normalization, and
choice specification are provided by the shared ``hybrid_model_spec`` module.

Finite-difference Hessians are used to report robust sandwich standard errors
without evaluating an analytical Hessian. The existing model name and YAML
checkpoint are retained, but older checkpoints that provide only BHHH inference
are re-estimated with this configuration.

The script performs the following steps:

- build the shared latent-variable and measurement model,
- construct the choice probability with availability,
- build the hybrid model and its FIML objective,
- estimate the hybrid model, or reload previously saved estimation results,
- display the estimated parameters as grouped pandas and LaTeX tables.

Michel Bierlaire
Fri Dec 18 2026, 16:51:09
"""

from __future__ import annotations

from hybrid_model_spec import build_hybrid_model
from number_of_draws import NUMBER_OF_DRAWS
from optima import read_data

import biogeme.biogeme_logging as blog
from biogeme.biogeme import BIOGEME
from biogeme.results_processing import (
    EstimateVarianceCovariance,
    EstimationResults,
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

# The alias is retained for compatibility with the Hessian benchmark and with
# readers of the previous version of this example.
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
biogeme.model_name = 'plot_h03_mode_lv_gauss_simult'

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
