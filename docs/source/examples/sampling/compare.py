"""

Compare parameters
==================

Function to compare estimated parameters with true parameters.

Michel Bierlaire
Fri Jul 25 2025, 17:43:55
"""

import pandas as pd

from biogeme.results_processing import EstimationResults
from true_parameters import true_parameters


# %%
def compare(results: EstimationResults) -> tuple[pd.DataFrame, str]:
    """Compare estimated and true parameters

    :param results: estimation results
    """
    non_estimated = []
    data = []
    estimated_values = results.get_beta_values()
    covariance = results.get_default_variance_covariance_matrix()
    for name, value in true_parameters.items():
        if name not in estimated_values:
            non_estimated.append(name)
            continue
        data.append(
            {
                'Name': name,
                'True Value': value,
                'Estimated Value': estimated_values[name],
                'T-Test': results.get_parameter_t_test(
                    name, estimate_var_covar=covariance, target=value
                ),
            }
        )

    msg = f'Parameters not estimated: {non_estimated}' if non_estimated else ''
    df = pd.DataFrame(data)
    return df, msg
