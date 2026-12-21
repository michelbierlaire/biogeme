from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biogeme.database import Database
from biogeme.exceptions import BiogemeError
from biogeme.expressions import Beta, Variable
from biogeme.jax_calculator import CompiledFormulaEvaluator
from biogeme.model_elements import FlatPanelAdapter, ModelElements, RegularAdapter
from biogeme.results_processing.murphy_topel import (
    calculate_murphy_topel,
    calculate_murphy_topel_from_scores,
)
from biogeme.second_derivatives import SecondDerivativesMode


def test_murphy_topel_objects_are_publicly_exported():
    from biogeme.results_processing import (
        MurphyTopelResults,
        TwoStageEstimationResults,
    )
    from biogeme.results_processing import (
        calculate_murphy_topel as public_calculate,
    )
    from biogeme.results_processing import (
        calculate_murphy_topel_from_scores as public_from_scores,
    )
    from biogeme.results_processing.murphy_topel import (
        MurphyTopelResults as DirectResults,
    )

    assert DirectResults is MurphyTopelResults
    assert public_calculate is calculate_murphy_topel
    assert public_from_scores is calculate_murphy_topel_from_scores
    assert TwoStageEstimationResults is not None


def _independent_gaussian_data(number_of_observations: int = 1000):
    """Construct errors with exact zero sample means and identity covariance."""
    rng = np.random.default_rng(20260814)
    raw = rng.normal(size=(number_of_observations, 4))
    raw -= raw.mean(axis=0)
    covariance = raw.T @ raw / number_of_observations
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    whitening = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    whitened = raw @ whitening
    np.testing.assert_allclose(
        whitened.T @ whitened / number_of_observations,
        np.eye(4),
        atol=1e-10,
    )
    return whitened


def test_murphy_topel_matches_influence_function_covariance():
    rng = np.random.default_rng(1234)
    n = 20
    first_scores = rng.normal(size=(n, 2))
    second_scores = rng.normal(size=(n, 2))
    a11 = np.array([[2.0, 0.3], [0.3, 1.5]])
    a22 = np.array([[1.5, 0.2], [0.2, 1.0]])
    a21 = np.array([[0.4, 0.1], [0.2, -0.2]])

    result = calculate_murphy_topel_from_scores(
        first_stage_scores=first_scores,
        second_stage_scores=second_scores,
        first_stage_hessian=-n * a11,
        second_stage_hessian_22=-n * a22,
        second_stage_hessian_21=-n * a21,
        parameter_names=('theta_2a', 'theta_2b'),
    )

    transmission = np.linalg.solve(a22, a21) @ np.linalg.inv(a11)
    influence = np.linalg.solve(a22, second_scores.T).T - first_scores @ transmission.T
    expected = (influence.T @ influence / n) / n

    np.testing.assert_allclose(result.covariance, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(result.transmission, transmission, rtol=1e-10)
    np.testing.assert_allclose(
        result.naive_covariance
        + result.first_stage_correction
        + result.cross_term_correction,
        result.covariance,
        rtol=1e-10,
        atol=1e-10,
    )
    assert result.is_valid
    assert result.number_of_observations == n


def test_scalar_gaussian_seqx_has_exact_cross_terms_and_total_variance():
    n = 1000
    errors = _independent_gaussian_data(n)
    x_star, upsilon, epsilon, _ = errors.T
    indicator = x_star + upsilon
    outcome = x_star + epsilon
    first_scores = (indicator / 2)[:, None]
    second_scores = (outcome / 2)[:, None]

    result = calculate_murphy_topel_from_scores(
        first_stage_scores=first_scores,
        second_stage_scores=second_scores,
        first_stage_hessian=np.array([[-n / 2]]),
        second_stage_hessian_22=np.array([[-n / 2]]),
        second_stage_hessian_21=np.array([[-n / 2]]),
        parameter_names=('beta_0',),
    )

    np.testing.assert_allclose(result.matrices['omega1'], [[0.5]], atol=1e-10)
    np.testing.assert_allclose(result.matrices['omega2'], [[0.5]], atol=1e-10)
    np.testing.assert_allclose(result.matrices['gamma'], [[0.25]], atol=1e-10)
    np.testing.assert_allclose(result.naive_covariance, [[2 / n]], atol=1e-10)
    np.testing.assert_allclose(result.first_stage_correction, [[2 / n]], atol=1e-10)
    np.testing.assert_allclose(result.cross_term_correction, [[-2 / n]], atol=1e-10)
    np.testing.assert_allclose(result.covariance, [[2 / n]], atol=1e-10)


def test_zero_cross_covariance_removes_only_cross_terms():
    first_scores = np.array([[1.0], [-1.0], [1.0], [-1.0]])
    second_scores = np.array([[1.0], [1.0], [-1.0], [-1.0]])
    n = len(first_scores)
    a11 = np.array([[1.0]])
    a22 = np.array([[1.0]])
    a21 = np.array([[0.5]])

    result = calculate_murphy_topel_from_scores(
        first_stage_scores=first_scores,
        second_stage_scores=second_scores,
        first_stage_hessian=-n * a11,
        second_stage_hessian_22=-n * a22,
        second_stage_hessian_21=-n * a21,
        parameter_names=('theta_2',),
    )

    np.testing.assert_allclose(result.matrices['gamma'], [[0.0]], atol=1e-12)
    np.testing.assert_allclose(result.cross_term_correction, [[0.0]], atol=1e-12)
    np.testing.assert_allclose(
        result.covariance,
        result.naive_covariance + result.first_stage_correction,
    )


def test_zero_cross_hessian_removes_all_first_stage_transmission():
    first_scores = np.array([[1.0], [-1.0], [1.0], [-1.0]])
    second_scores = np.array([[1.0], [2.0], [-1.0], [-2.0]])
    n = len(first_scores)

    result = calculate_murphy_topel_from_scores(
        first_stage_scores=first_scores,
        second_stage_scores=second_scores,
        first_stage_hessian=np.array([[-float(n)]]),
        second_stage_hessian_22=np.array([[-float(n)]]),
        second_stage_hessian_21=np.array([[0.0]]),
        parameter_names=('theta_2',),
    )

    np.testing.assert_allclose(result.transmission, [[0.0]], atol=1e-12)
    np.testing.assert_allclose(result.first_stage_correction, [[0.0]], atol=1e-12)
    np.testing.assert_allclose(result.cross_term_correction, [[0.0]], atol=1e-12)
    np.testing.assert_allclose(result.covariance, result.naive_covariance)


def test_murphy_topel_rejects_misaligned_samples():
    with pytest.raises(BiogemeError, match='same observations'):
        calculate_murphy_topel_from_scores(
            first_stage_scores=np.ones((3, 1)),
            second_stage_scores=np.ones((2, 1)),
            first_stage_hessian=np.array([[-3.0]]),
            second_stage_hessian_22=np.array([[-2.0]]),
            second_stage_hessian_21=np.array([[-2.0]]),
            parameter_names=('theta_2',),
        )


def test_murphy_topel_rejects_singular_bread_matrix():
    with pytest.raises(BiogemeError, match='singular|ill-conditioned'):
        calculate_murphy_topel_from_scores(
            first_stage_scores=np.ones((2, 1)),
            second_stage_scores=np.ones((2, 1)),
            first_stage_hessian=np.array([[0.0]]),
            second_stage_hessian_22=np.array([[-2.0]]),
            second_stage_hessian_21=np.array([[-2.0]]),
            parameter_names=('theta_2',),
        )


def _evaluator(expression, database):
    model_elements = ModelElements.from_expression_and_weight(
        log_like=expression,
        weight=None,
        adapter=RegularAdapter(database=database),
        use_jit=False,
    )
    return CompiledFormulaEvaluator(
        model_elements=model_elements,
        second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
        numerically_safe=False,
    )


def test_evaluator_based_calculation_maps_parameter_subset_by_name():
    errors = _independent_gaussian_data(100)
    x_star, upsilon, epsilon, extra = errors.T
    indicator = x_star + upsilon
    outcome = x_star + epsilon
    database = Database(
        'murphy_topel_evaluator',
        pd.DataFrame({'I': indicator, 'y': outcome, 'w': extra}),
        use_jit=False,
    )
    mu = Beta('mu', 0.0, None, None, 0)
    kappa = Beta('kappa', 0.0, None, None, 0)
    beta_0 = Beta('beta_0', 0.0, None, None, 0)
    first_expression = (
        -0.25 * (Variable('I') - mu) ** 2 - 0.5 * (Variable('w') - kappa) ** 2
    )
    second_expression = -0.25 * (Variable('y') - beta_0 - mu) ** 2
    first_evaluator = _evaluator(first_expression, database)
    second_evaluator = _evaluator(second_expression, database)

    result = calculate_murphy_topel(
        first_stage_evaluator=first_evaluator,
        second_stage_evaluator=second_evaluator,
        first_stage_values={'mu': 0.0, 'kappa': 0.0},
        second_stage_values={'beta_0': 0.0},
        first_stage_parameters=('mu', 'kappa'),
        second_stage_parameters=('beta_0',),
        choice_first_stage_parameters=('mu',),
    )

    np.testing.assert_allclose(result.matrices['a21'], [[0.5, 0.0]], atol=1e-10)
    assert result.parameter_names == ('beta_0',)
    assert result.covariance.shape == (1, 1)
    assert np.isfinite(result.covariance[0, 0])
    assert result.is_valid


def test_evaluator_based_calculation_rejects_weights():
    database = Database(
        'murphy_topel_weighted',
        pd.DataFrame({'I': [0.0, 1.0], 'weight': [1.0, 2.0]}),
        use_jit=False,
    )
    mu = Beta('mu', 0.0, None, None, 0)
    expression = -0.25 * (Variable('I') - mu) ** 2
    model_elements = ModelElements.from_expression_and_weight(
        log_like=expression,
        weight=Variable('weight'),
        adapter=RegularAdapter(database=database),
        use_jit=False,
    )
    evaluator = CompiledFormulaEvaluator(
        model_elements=model_elements,
        second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
        numerically_safe=False,
    )

    with pytest.raises(BiogemeError, match='weights'):
        calculate_murphy_topel(
            first_stage_evaluator=evaluator,
            second_stage_evaluator=evaluator,
            first_stage_values={'mu': 0.0},
            second_stage_values={},
            first_stage_parameters=('mu',),
            second_stage_parameters=('mu',),
            choice_first_stage_parameters=('mu',),
        )


def test_evaluator_based_calculation_rejects_flattened_panel():
    database = Database(
        'murphy_topel_flat_panel',
        pd.DataFrame(
            {
                'individual': [1, 1, 2, 2],
                'I': [0.0, 1.0, 2.0, 3.0],
            }
        ),
        use_jit=False,
    )
    database.panel('individual')
    mu = Beta('mu', 0.0, None, None, 0)
    expression = -0.25 * (Variable('I') - mu) ** 2
    model_elements = ModelElements.from_expression_and_weight(
        log_like=expression,
        weight=None,
        adapter=FlatPanelAdapter(database=database),
        use_jit=False,
    )
    evaluator = CompiledFormulaEvaluator(
        model_elements=model_elements,
        second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
        numerically_safe=False,
    )

    with pytest.raises(BiogemeError, match='Panel data'):
        calculate_murphy_topel(
            first_stage_evaluator=evaluator,
            second_stage_evaluator=evaluator,
            first_stage_values={'mu': 0.0},
            second_stage_values={},
            first_stage_parameters=('mu',),
            second_stage_parameters=('mu',),
            choice_first_stage_parameters=('mu',),
        )
