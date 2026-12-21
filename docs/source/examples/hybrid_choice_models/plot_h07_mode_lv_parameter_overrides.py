""".. _plot_h07_mode_lv_parameter_overrides:

8. Build-only hybrid-choice example with explicit parameter overrides
======================================================================

This example follows the simultaneous Gaussian hybrid mode-choice model in
``plot_h03_mode_lv_gauss_simult.py``. It deliberately stops before creating a
``BIOGEME`` estimation object and therefore does not estimate anything.

The purpose is to show where overrides belong in a hybrid-choice workflow:
the shared semantic specification is resolved, the latent-variable builder
creates the generated Biogeme parameters, and only then is the final likelihood
rewritten. Here, one generated measurement loading is fixed by replacing it
with a fixed ``Beta`` having the same name.

Michel Bierlaire, EPFL
"""

from __future__ import annotations

from hybrid_model_spec import build_hybrid_model

import biogeme.biogeme_logging as blog
from biogeme.expressions import (
    Beta,
    MonteCarlo,
    ParameterOverrides,
    apply_parameter_overrides,
    list_of_all_betas_in_expression,
    list_of_free_betas_in_expression,
    log,
)

logger = blog.get_screen_logger(level=blog.INFO)
logger.info('Example plot_h07_mode_lv_parameter_overrides.py')

# %%
# Build the shared hybrid specification. At this point the builder has created
# names such as ``measurement_coefficient_car_centric_attitude_Envir02``.
hybrid_model = build_hybrid_model()
combined_conditional_likelihood = hybrid_model.conditional_joint_likelihood

# %%
# Fix one automatically generated measurement loading. The replacement uses the
# exact generated Beta name, so the parameter remains visible as a fixed
# coefficient while no estimation is performed in this example.
loading_name = 'measurement_coefficient_car_centric_attitude_Envir02'
overrides = ParameterOverrides()
overrides.set(loading_name, Beta(loading_name, 0.5, None, None, 1))

before = {
    beta.name
    for beta in list_of_all_betas_in_expression(combined_conditional_likelihood)
}
overridden_conditional_likelihood = apply_parameter_overrides(
    combined_conditional_likelihood, overrides
)
after = {
    beta.name
    for beta in list_of_all_betas_in_expression(overridden_conditional_likelihood)
}
overridden_loading = next(
    beta
    for beta in list_of_all_betas_in_expression(overridden_conditional_likelihood)
    if beta.name == loading_name
)
free_after = {
    beta.name
    for beta in list_of_free_betas_in_expression(overridden_conditional_likelihood)
}

# Construct the final integrated likelihood only to demonstrate that the
# rewritten expression is ready for estimation. No database, BIOGEME object,
# compilation, or estimation is performed.
log_likelihood = log(MonteCarlo(overridden_conditional_likelihood))

print(f'Overridden parameter: {loading_name}')
print(f'Parameter present before override: {loading_name in before}')
print(f'Parameter present after override: {loading_name in after}')
print(f'Overridden parameter status: {overridden_loading.status}')
print(f'Number of Betas before override: {len(before)}')
print(f'Number of Betas after override: {len(after)}')
print(f'Loading remains free after override: {loading_name in free_after}')
print(f'Final expression type: {type(log_likelihood).__name__}')
