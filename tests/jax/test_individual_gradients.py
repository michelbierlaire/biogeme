from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biogeme.database import Database
from biogeme.expressions import Beta, Draws, MonteCarlo, Variable, exp, log
from biogeme.jax_calculator import CompiledFormulaEvaluator
from biogeme.model_elements import ModelElements, RegularAdapter
from biogeme.second_derivatives import SecondDerivativesMode


def _evaluator(expression, database, *, weight=None, use_jit=False):
    model_elements = ModelElements.from_expression_and_weight(
        log_like=expression,
        weight=weight,
        adapter=RegularAdapter(database=database),
        number_of_draws=16,
        use_jit=use_jit,
    )
    return CompiledFormulaEvaluator(
        model_elements=model_elements,
        second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
        numerically_safe=False,
    )


@pytest.mark.parametrize('use_jit', [False, True])
def test_individual_gradients_match_manual_rows_and_parameter_order(use_jit):
    database = Database(
        'individual_gradients',
        pd.DataFrame(
            {
                'x': [1.0, 2.0, -1.0],
                'z': [0.5, -1.0, 3.0],
                'weight': [1.0, 0.5, 2.0],
            }
        ),
        use_jit=use_jit,
    )
    beta_x = Beta('beta_x', 0.0, None, None, 0)
    beta_z = Beta('beta_z', 0.0, None, None, 0)
    fixed = Beta('fixed', 2.0, None, None, 1)
    expression = (beta_x * Variable('x') + beta_z * Variable('z') + fixed) ** 2
    evaluator = _evaluator(
        expression,
        database,
        weight=Variable('weight'),
        use_jit=use_jit,
    )
    betas = {'beta_x': 0.3, 'beta_z': -0.7}

    gradients = evaluator.evaluate_individual_gradients(betas)

    assert evaluator.free_betas_names == ['beta_x', 'beta_z']
    assert gradients.shape == (3, 2)
    linear = (
        0.3 * database.dataframe['x'].to_numpy()
        - 0.7 * database.dataframe['z'].to_numpy()
        + 2.0
    )
    expected = np.column_stack(
        (
            2 * linear * database.dataframe['x'].to_numpy(),
            2 * linear * database.dataframe['z'].to_numpy(),
        )
    )
    np.testing.assert_allclose(gradients, expected, rtol=1e-6, atol=1e-6)

    # The row scores are deliberately unweighted, as required for BHHH and
    # two-stage score covariances. Weights are applied only during aggregation.
    weights = database.dataframe['weight'].to_numpy()
    aggregate = evaluator.evaluate(betas, gradient=True, hessian=False, bhhh=True)
    np.testing.assert_allclose(
        aggregate.gradient,
        np.sum(gradients * weights[:, None], axis=0),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        aggregate.bhhh,
        gradients.T @ (weights[:, None] * gradients),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    'mode', [SecondDerivativesMode.ANALYTICAL, SecondDerivativesMode.FINITE_DIFFERENCES]
)
def test_evaluate_hessian_does_not_zero_hessian_at_stationary_point(mode):
    database = Database(
        'stationary_hessian',
        pd.DataFrame({'y': [1.0, -1.0, 1.0, -1.0]}),
        use_jit=False,
    )
    beta = Beta('beta', 0.0, None, None, 0)
    expression = -0.5 * (Variable('y') - beta) ** 2
    model_elements = ModelElements.from_expression_and_weight(
        log_like=expression,
        weight=None,
        adapter=RegularAdapter(database=database),
        use_jit=False,
    )
    evaluator = CompiledFormulaEvaluator(
        model_elements=model_elements,
        second_derivatives_mode=mode,
        numerically_safe=False,
    )

    output = evaluator.evaluate_hessian({'beta': 0.0})

    np.testing.assert_allclose(output.gradient, [0.0], atol=1e-12)
    np.testing.assert_allclose(output.hessian, [[-4.0]], rtol=1e-6, atol=1e-6)


def test_individual_gradients_monte_carlo_are_reproducible_and_aggregate():
    database = Database(
        'individual_gradients_draws',
        pd.DataFrame({'x': [1.0, 2.0, 3.0]}),
        use_jit=False,
    )
    beta = Beta('beta', 0.2, None, None, 0)
    expression = log(MonteCarlo(exp(beta * Draws('omega', 'NORMAL'))))
    evaluator = _evaluator(expression, database, use_jit=False)

    first = evaluator.evaluate_individual_gradients({'beta': 0.2})
    second = evaluator.evaluate_individual_gradients({'beta': 0.2})

    np.testing.assert_array_equal(first, second)
    assert first.shape == (3, 1)
    aggregate = evaluator.evaluate(
        {'beta': 0.2}, gradient=True, hessian=False, bhhh=False
    )
    np.testing.assert_allclose(
        np.sum(first, axis=0), aggregate.gradient, rtol=1e-6, atol=1e-6
    )
