from __future__ import annotations

import logging
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from test_hybrid_choice import _choice_likelihood, _database, _latent_model

from biogeme.exceptions import BiogemeError
from biogeme.expressions import (
    ParameterOverrides,
    Variable,
    apply_parameter_overrides,
    list_of_free_betas_in_expression,
)
from biogeme.jax_calculator import CompiledFormulaEvaluator
from biogeme.latent_variables.hybrid_choice import build_hybrid_choice_model
from biogeme.latent_variables.hybrid_estimation import (
    _MIMIC_CACHE_COLUMN,
    HybridChoiceEstimator,
    HybridEstimator,
)
from biogeme.model_elements import ModelElements, RegularAdapter
from biogeme.results_processing import (
    EstimateVarianceCovariance,
    EstimationResults,
    RawEstimationResults,
)
from biogeme.results_processing.two_stage_results import TwoStageEstimationResults
from biogeme.second_derivatives import SecondDerivativesMode


class FakeBiogeme:
    instances = []
    results_queue = []

    @classmethod
    def reset(cls, results):
        cls.instances = []
        cls.results_queue = list(results)

    def __init__(self, database, formulas, group_of_parameters=None, **kwargs):
        self.database = database
        self.formulas = formulas
        self.group_of_parameters = group_of_parameters
        self.kwargs = kwargs
        self.model_name = None
        self.estimate_kwargs = None
        self.number_of_draws = kwargs.get('number_of_draws', 10_000)
        self.seed = kwargs.get('seed', 0)
        self.random_number_generators = kwargs.get('random_number_generators')
        self.numerically_safe = kwargs.get('numerically_safe', False)
        self.second_derivatives_mode = SecondDerivativesMode(
            kwargs.get('calculating_second_derivatives', 'analytical')
        )
        self.analytical_hessian_mode = kwargs.get('analytical_hessian_mode', 'full')
        self.hessian_parameter_block_size = kwargs.get(
            'hessian_parameter_block_size', 4
        )
        self.hessian_observation_batch_size = kwargs.get(
            'hessian_observation_batch_size', 100
        )
        self.generate_yaml = kwargs.get('generate_yaml', False)
        self.generate_html = kwargs.get('generate_html', False)
        self.yaml_filename = None
        self.html_filename = None
        if self.seed != 0:
            np.random.seed(self.seed)
        self.model_elements = ModelElements.from_expression_and_weight(
            log_like=formulas,
            weight=None,
            adapter=RegularAdapter(database=database),
            number_of_draws=self.number_of_draws,
            user_defined_draws=self.random_number_generators,
            use_jit=database.use_jit,
        )
        type(self).instances.append(self)

    def estimate(self, **kwargs):
        self.estimate_kwargs = kwargs
        _ = self.model_elements.draws_management
        if self.generate_yaml:
            self.yaml_filename = f'{self.model_name}.yaml'
        if self.generate_html:
            self.html_filename = f'{self.model_name}.html'
        return type(self).results_queue.pop(0)


def _result(*, converged=True, beta_values=None, beta_names=None):
    result = MagicMock()
    result.algorithm_has_converged = converged
    values = {} if beta_values is None else beta_values
    result.get_beta_values.return_value = values
    result.beta_names = list(values) if beta_names is None else beta_names
    return result


def _hybrid():
    return build_hybrid_choice_model(_latent_model(), _choice_likelihood())


def _loaded_first_stage(
    *, beta_values: dict[str, float] | None = None, **raw_overrides
) -> EstimationResults:
    values = (
        {
            'struct_alpha': 0.21,
            'struct_sigma_log': -0.11,
            'measurement_intercept': 0.31,
        }
        if beta_values is None
        else beta_values
    )
    raw = RawEstimationResults(
        model_name='saved_mimic',
        user_notes='',
        beta_names=list(values),
        beta_values=list(values.values()),
        lower_bounds=[None] * len(values),
        upper_bounds=[None] * len(values),
        gradient=None,
        hessian=None,
        bhhh=None,
        null_log_likelihood=0.0,
        initial_log_likelihood=0.0,
        final_log_likelihood=-1.0,
        data_name='hybrid_test',
        sample_size=6,
        number_of_observations=6,
        monte_carlo=True,
        number_of_draws=32,
        types_of_draws={'struct_draw': 'NORMAL'},
        number_of_excluded_data=0,
        draws_processing_time=timedelta(0),
        optimization_messages={},
        convergence=True,
        bootstrap=[],
        bootstrap_time=None,
        optimization_complete=True,
        gradient_bhhh_complete=False,
        hessian_complete=False,
    )
    if raw_overrides:
        raw = replace(raw, **raw_overrides)
    return EstimationResults(raw_estimation_results=raw)


def _murphy_topel_sentinel():
    sentinel = MagicMock()
    sentinel.is_valid = True
    sentinel.covariance = np.array([[4.0, 1.0], [1.0, 9.0]])
    sentinel.naive_covariance = np.array([[2.0, 0.5], [0.5, 6.0]])
    sentinel.first_stage_correction = np.array([[1.0, 0.25], [0.25, 2.0]])
    sentinel.cross_term_correction = np.array([[1.0, 0.25], [0.25, 1.0]])
    sentinel.parameter_names = ('choice_beta', 'choice_latent')
    sentinel.estimator = 'SEQ-posterior'
    sentinel.number_of_observations = 6
    sentinel.condition_numbers = {'a11': 2.0, 'a22': 3.0}
    sentinel.warnings = ()
    return sentinel


def test_fiml_uses_one_joint_estimation(monkeypatch):
    expected_result = _result()
    FakeBiogeme.reset([expected_result])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )
    hybrid = _hybrid()
    database = _database()

    result = HybridChoiceEstimator(
        hybrid,
        database,
        model_name='example',
        number_of_draws=32,
        seed=123,
    ).estimate(HybridEstimator.FIML, run_bootstrap=True)

    assert result is expected_result
    assert len(FakeBiogeme.instances) == 1
    biogeme = FakeBiogeme.instances[0]
    assert biogeme.database is database
    assert str(biogeme.formulas) == str(hybrid.fiml_log_likelihood)
    assert biogeme.group_of_parameters == hybrid.fiml_parameter_groups
    assert biogeme.kwargs == {'number_of_draws': 32, 'seed': 123}
    assert biogeme.model_name == 'example_fiml'
    assert biogeme.estimate_kwargs == {'run_bootstrap': True}


def test_seqx_runs_two_stages_and_fixes_only_choice_first_stage_parameters(
    monkeypatch,
):
    first_stage = _result(
        beta_values={
            'struct_alpha': 0.21,
            'struct_sigma_log': -0.11,
            'measurement_intercept': 0.31,
        }
    )
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([first_stage, second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )
    hybrid = _hybrid()
    database = _database()
    symbolic_before = str(hybrid.seqx_second_stage_log_likelihood)

    result = HybridChoiceEstimator(
        hybrid,
        database,
        model_name='example',
        number_of_draws=32,
        seed=123,
    ).estimate(HybridEstimator.SEQ_X, calculate_murphy_topel=False)

    assert isinstance(result, TwoStageEstimationResults)
    assert result.first_stage is first_stage
    assert result.second_stage is second_stage
    assert result.estimator is HybridEstimator.SEQ_X
    assert result.murphy_topel is None
    assert result.metadata['first_stage_source'] == 'estimated'
    assert len(FakeBiogeme.instances) == 2

    stage_one, stage_two = FakeBiogeme.instances
    assert stage_one.database is database
    assert stage_two.database is database
    assert str(stage_one.formulas) == str(hybrid.first_stage_log_likelihood)
    assert stage_one.group_of_parameters == hybrid.first_stage_parameter_groups
    assert stage_one.model_name == 'example_mimic'
    assert stage_two.group_of_parameters == hybrid.second_stage_parameter_groups
    assert stage_two.model_name == 'example_seqx'
    assert (
        stage_one.kwargs
        == stage_two.kwargs
        == {
            'number_of_draws': 32,
            'seed': 123,
        }
    )

    free_second_stage_names = {
        beta.name for beta in list_of_free_betas_in_expression(stage_two.formulas)
    }
    assert free_second_stage_names == {'choice_beta', 'choice_latent'}
    assert str(hybrid.seqx_second_stage_log_likelihood) == symbolic_before


def test_seqx_stops_when_first_stage_does_not_converge(monkeypatch):
    first_stage = _result(converged=False)
    FakeBiogeme.reset([first_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match='first stage'):
        HybridChoiceEstimator(_hybrid(), _database(), model_name='example').estimate(
            HybridEstimator.SEQ_X, calculate_murphy_topel=False
        )

    assert len(FakeBiogeme.instances) == 1


def test_seqx_rejects_second_stage_only_bootstrap(monkeypatch):
    FakeBiogeme.reset([])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match='both stages'):
        HybridChoiceEstimator(_hybrid(), _database(), model_name='example').estimate(
            HybridEstimator.SEQ_X, run_bootstrap=True
        )

    assert FakeBiogeme.instances == []


@pytest.mark.parametrize(
    'second_derivatives_mode',
    [SecondDerivativesMode.ANALYTICAL, SecondDerivativesMode.FINITE_DIFFERENCES],
    ids=lambda mode: mode.value,
)
def test_seqx_calculates_murphy_topel_from_symbolic_expressions(
    monkeypatch, second_derivatives_mode
):
    first_stage = _result(
        beta_values={
            'struct_alpha': 0.21,
            'struct_sigma_log': -0.11,
            'measurement_intercept': 0.31,
        }
    )
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([first_stage, second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )
    sentinel = MagicMock()
    sentinel.is_valid = True
    sentinel.covariance = np.array([[4.0, 1.0], [1.0, 9.0]])
    sentinel.naive_covariance = np.array([[2.0, 0.5], [0.5, 6.0]])
    sentinel.first_stage_correction = np.array([[1.0, 0.25], [0.25, 2.0]])
    sentinel.cross_term_correction = np.array([[1.0, 0.25], [0.25, 1.0]])
    sentinel.parameter_names = ('choice_beta', 'choice_latent')
    sentinel.estimator = 'SEQ-x'
    sentinel.number_of_observations = 6
    sentinel.condition_numbers = {'a11': 2.0, 'a22': 3.0}
    sentinel.warnings = ()
    captured = {}

    def fake_murphy_topel(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.calculate_murphy_topel',
        fake_murphy_topel,
    )
    hybrid = _hybrid()

    result = HybridChoiceEstimator(
        hybrid,
        _database(),
        model_name='example',
        number_of_draws=32,
        seed=123,
        calculating_second_derivatives=second_derivatives_mode.value,
    ).estimate(HybridEstimator.SEQ_X)

    assert result.murphy_topel is sentinel
    np.testing.assert_array_equal(
        result.second_stage.raw_estimation_results.murphy_topel,
        sentinel.covariance,
    )
    np.testing.assert_array_equal(
        result.second_stage.raw_estimation_results.murphy_topel_naive_covariance,
        sentinel.naive_covariance,
    )
    np.testing.assert_array_equal(
        result.second_stage.raw_estimation_results.murphy_topel_first_stage_correction,
        sentinel.first_stage_correction,
    )
    np.testing.assert_array_equal(
        result.second_stage.raw_estimation_results.murphy_topel_cross_term_correction,
        sentinel.cross_term_correction,
    )
    assert (
        result.second_stage.raw_estimation_results.murphy_topel_metadata['estimator']
        == 'SEQ-x'
    )
    assert (
        result.second_stage.raw_estimation_results.murphy_topel_metadata['cross_terms']
        is True
    )
    assert captured['first_stage_values'] == first_stage.get_beta_values()
    assert captured['second_stage_values'] == second_stage.get_beta_values()
    assert captured['first_stage_parameters'] == hybrid.first_stage_parameters
    assert captured['second_stage_parameters'] == hybrid.second_stage_parameters
    assert (
        captured['choice_first_stage_parameters']
        == hybrid.choice_first_stage_parameters
    )
    first_evaluator = captured['first_stage_evaluator']
    second_evaluator = captured['second_stage_evaluator']
    assert str(first_evaluator.model_elements.loglikelihood) == str(
        hybrid.first_stage_log_likelihood
    )
    assert str(second_evaluator.model_elements.loglikelihood) == str(
        hybrid.seqx_second_stage_log_likelihood
    )
    assert set(second_evaluator.free_betas_names) == {
        'struct_alpha',
        'struct_sigma_log',
        'choice_beta',
        'choice_latent',
    }
    assert first_evaluator.second_derivatives_mode is second_derivatives_mode
    assert second_evaluator.second_derivatives_mode is second_derivatives_mode
    stage_one, stage_two = FakeBiogeme.instances
    np.testing.assert_array_equal(
        first_evaluator.draws_jax,
        stage_one.model_elements.draws_management.draws_jax,
    )
    np.testing.assert_array_equal(
        second_evaluator.draws_jax,
        stage_two.model_elements.draws_management.draws_jax,
    )
    assert first_evaluator.draws_jax.shape[1] == 32
    assert np.any(first_evaluator.draws_jax != 0)


def test_seqx_rewrites_yaml_and_html_after_murphy_topel(monkeypatch):
    first_stage = _result(
        beta_values={
            'struct_alpha': 0.21,
            'struct_sigma_log': -0.11,
            'measurement_intercept': 0.31,
        }
    )
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([first_stage, second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )
    sentinel = MagicMock()
    sentinel.is_valid = True
    sentinel.covariance = np.array([[4.0, 1.0], [1.0, 9.0]])
    sentinel.naive_covariance = np.array([[2.0, 0.5], [0.5, 6.0]])
    sentinel.first_stage_correction = np.array([[1.0, 0.25], [0.25, 2.0]])
    sentinel.cross_term_correction = np.array([[1.0, 0.25], [0.25, 1.0]])
    sentinel.parameter_names = ('choice_beta', 'choice_latent')
    sentinel.estimator = 'SEQ-x'
    sentinel.number_of_observations = 6
    sentinel.condition_numbers = {}
    sentinel.warnings = ()
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.calculate_murphy_topel',
        lambda **kwargs: sentinel,
    )
    generate_html = MagicMock()
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.generate_html_file',
        generate_html,
    )

    HybridChoiceEstimator(
        _hybrid(),
        _database(),
        model_name='example',
        number_of_draws=32,
        generate_yaml=True,
        generate_html=True,
    ).estimate(HybridEstimator.SEQ_X)

    second_stage.select_variance_covariance_type.assert_called_once_with(
        EstimateVarianceCovariance.MURPHY_TOPEL
    )
    second_stage.dump_yaml_file.assert_called_once_with(filename='example_seqx.yaml')
    generate_html.assert_called_once_with(
        estimation_results=second_stage,
        filename='example_seqx.html',
        overwrite=True,
        variance_covariance_type=EstimateVarianceCovariance.MURPHY_TOPEL,
        group_of_parameters=FakeBiogeme.instances[1].group_of_parameters,
    )


@pytest.mark.parametrize(
    'second_derivatives_mode',
    [SecondDerivativesMode.ANALYTICAL, SecondDerivativesMode.FINITE_DIFFERENCES],
    ids=lambda mode: mode.value,
)
def test_seq_posterior_runs_two_stages_and_fixes_all_first_stage_parameters(
    monkeypatch, second_derivatives_mode
):
    first_stage = _result(
        beta_values={
            'struct_alpha': 0.21,
            'struct_sigma_log': -0.11,
            'measurement_intercept': 0.31,
        }
    )
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([first_stage, second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )
    sentinel = _murphy_topel_sentinel()
    captured = {}

    def fake_murphy_topel(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.calculate_murphy_topel',
        fake_murphy_topel,
    )
    hybrid = _hybrid()

    result = HybridChoiceEstimator(
        hybrid,
        _database(),
        model_name='example',
        number_of_draws=32,
        seed=123,
        calculating_second_derivatives=second_derivatives_mode.value,
    ).estimate(HybridEstimator.SEQ_POSTERIOR)

    assert result.estimator is HybridEstimator.SEQ_POSTERIOR
    assert result.murphy_topel is sentinel
    stage_one, stage_two = FakeBiogeme.instances
    assert stage_one.model_name == 'example_mimic'
    assert stage_two.model_name == 'example_seqp'
    assert stage_one.estimate_kwargs == {}
    assert stage_two.estimate_kwargs == {}

    overrides = ParameterOverrides()
    for name in hybrid.first_stage_parameters:
        overrides.set(name, first_stage.get_beta_values()[name])
    expected_formula = apply_parameter_overrides(
        hybrid.fiml_log_likelihood - Variable(_MIMIC_CACHE_COLUMN), overrides
    )
    assert str(stage_two.formulas) == str(expected_formula)
    assert captured['first_stage_values'] == first_stage.get_beta_values()
    assert captured['second_stage_values'] == second_stage.get_beta_values()
    assert captured['first_stage_parameters'] == hybrid.first_stage_parameters
    assert captured['second_stage_parameters'] == tuple(second_stage.beta_names)
    assert captured['choice_first_stage_parameters'] == hybrid.first_stage_parameters
    assert captured['estimator'] == 'SEQ-posterior'
    assert str(captured['second_stage_evaluator'].model_elements.loglikelihood) == str(
        hybrid.posterior_second_stage_log_likelihood
    )
    assert (
        captured['first_stage_evaluator'].second_derivatives_mode
        is second_derivatives_mode
    )
    assert (
        captured['second_stage_evaluator'].second_derivatives_mode
        is second_derivatives_mode
    )
    np.testing.assert_array_equal(
        result.second_stage.raw_estimation_results.murphy_topel,
        sentinel.covariance,
    )
    np.testing.assert_array_equal(
        result.second_stage.raw_estimation_results.murphy_topel_naive_covariance,
        sentinel.naive_covariance,
    )
    np.testing.assert_array_equal(
        result.second_stage.raw_estimation_results.murphy_topel_first_stage_correction,
        sentinel.first_stage_correction,
    )
    np.testing.assert_array_equal(
        result.second_stage.raw_estimation_results.murphy_topel_cross_term_correction,
        sentinel.cross_term_correction,
    )
    metadata = result.second_stage.raw_estimation_results.murphy_topel_metadata
    assert metadata['estimator'] == 'SEQ-posterior'
    assert metadata['cross_terms'] is True
    assert metadata['number_of_observations'] == 6
    assert metadata['condition_numbers'] == {'a11': 2.0, 'a22': 3.0}
    second_stage.select_variance_covariance_type.assert_called_once_with(
        EstimateVarianceCovariance.MURPHY_TOPEL
    )


def test_seq_posterior_caches_mimic_once_and_preserves_objective(monkeypatch):
    first_stage = _result(
        beta_values={
            'struct_alpha': 0.21,
            'struct_sigma_log': -0.11,
            'measurement_intercept': 0.31,
        }
    )
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([first_stage, second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    cache_calls = []
    evaluate_individual = CompiledFormulaEvaluator.evaluate_individual

    def counted_evaluate_individual(self, beta_values):
        cache_calls.append(self)
        return evaluate_individual(self, beta_values)

    monkeypatch.setattr(
        CompiledFormulaEvaluator,
        'evaluate_individual',
        counted_evaluate_individual,
    )

    hybrid = _hybrid()
    database = _database()
    HybridChoiceEstimator(
        hybrid,
        database,
        model_name='example',
        number_of_draws=32,
        seed=123,
        calculating_second_derivatives='never',
    ).estimate(
        HybridEstimator.SEQ_POSTERIOR,
        calculate_murphy_topel=False,
    )

    assert len(cache_calls) == 1
    stage_two = FakeBiogeme.instances[1]
    assert stage_two.database is not database
    assert _MIMIC_CACHE_COLUMN not in database.dataframe
    cached_values = stage_two.database.dataframe[_MIMIC_CACHE_COLUMN].to_numpy()
    assert np.all(np.isfinite(cached_values))

    overrides = ParameterOverrides()
    for name in hybrid.first_stage_parameters:
        overrides.set(name, first_stage.get_beta_values()[name])
    symbolic_formula = apply_parameter_overrides(
        hybrid.posterior_second_stage_log_likelihood, overrides
    )
    draws_management = stage_two.model_elements.draws_management

    def make_evaluator(formula, evaluator_database):
        model_elements = ModelElements.from_expression_and_weight(
            log_like=formula,
            weight=None,
            adapter=RegularAdapter(database=evaluator_database),
            draws_management=draws_management,
            use_jit=evaluator_database.use_jit,
        )
        return CompiledFormulaEvaluator(
            model_elements=model_elements,
            second_derivatives_mode=SecondDerivativesMode.NEVER,
            numerically_safe=False,
        )

    symbolic_evaluator = make_evaluator(symbolic_formula, database)
    cached_evaluator = make_evaluator(stage_two.formulas, stage_two.database)
    choice_values = {'choice_beta': 0.41, 'choice_latent': -0.21}

    np.testing.assert_allclose(
        cached_evaluator.evaluate_individual(choice_values),
        symbolic_evaluator.evaluate_individual(choice_values),
        rtol=1e-8,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        cached_evaluator.evaluate_individual_gradients(choice_values),
        symbolic_evaluator.evaluate_individual_gradients(choice_values),
        rtol=1e-8,
        atol=1e-8,
    )


def test_seq_posterior_reports_all_missing_first_stage_values(monkeypatch):
    first_stage = _result(beta_values={'struct_alpha': 0.21, 'struct_sigma_log': -0.11})
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([first_stage, second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match='measurement_intercept'):
        HybridChoiceEstimator(
            _hybrid(),
            _database(),
            model_name='example',
        ).estimate(HybridEstimator.SEQ_POSTERIOR)

    assert len(FakeBiogeme.instances) == 1
    assert FakeBiogeme.instances[0].estimate_kwargs == {}


def test_seq_posterior_rejects_disabled_second_derivatives_for_murphy_topel(
    monkeypatch,
):
    first_stage = _result(
        beta_values={
            'struct_alpha': 0.21,
            'struct_sigma_log': -0.11,
            'measurement_intercept': 0.31,
        }
    )
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([first_stage, second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match='requires second derivatives'):
        HybridChoiceEstimator(
            _hybrid(),
            _database(),
            model_name='example',
            calculating_second_derivatives='never',
        ).estimate(HybridEstimator.SEQ_POSTERIOR)

    assert len(FakeBiogeme.instances) == 1
    assert FakeBiogeme.instances[0].estimate_kwargs is None
    assert FakeBiogeme.results_queue == [first_stage, second_stage]


def test_seq_posterior_allows_disabled_second_derivatives_without_murphy_topel(
    monkeypatch,
):
    first_stage = _result(
        beta_values={
            'struct_alpha': 0.21,
            'struct_sigma_log': -0.11,
            'measurement_intercept': 0.31,
        }
    )
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([first_stage, second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    result = HybridChoiceEstimator(
        _hybrid(),
        _database(),
        model_name='example',
        calculating_second_derivatives='never',
    ).estimate(HybridEstimator.SEQ_POSTERIOR, calculate_murphy_topel=False)

    assert result.murphy_topel is None
    assert FakeBiogeme.instances[0].estimate_kwargs == {}
    assert FakeBiogeme.instances[1].estimate_kwargs == {}


def test_seq_posterior_rejects_panel_data_and_bootstrap(monkeypatch):
    FakeBiogeme.reset([])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )
    database = _database()
    monkeypatch.setattr(database, 'is_panel', lambda: True)

    with pytest.raises(BiogemeError, match='Panel data'):
        HybridChoiceEstimator(_hybrid(), database, model_name='example').estimate(
            HybridEstimator.SEQ_POSTERIOR, calculate_murphy_topel=False
        )

    monkeypatch.setattr(database, 'is_panel', lambda: False)
    with pytest.raises(BiogemeError, match='bootstrap'):
        HybridChoiceEstimator(_hybrid(), database, model_name='example').estimate(
            HybridEstimator.SEQ_POSTERIOR, run_bootstrap=True
        )

    assert FakeBiogeme.instances == []


def test_seqx_rejects_disabled_second_derivatives_for_murphy_topel(monkeypatch):
    first_stage = _result(
        beta_values={
            'struct_alpha': 0.21,
            'struct_sigma_log': -0.11,
            'measurement_intercept': 0.31,
        }
    )
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([first_stage, second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match='requires second derivatives'):
        HybridChoiceEstimator(
            _hybrid(),
            _database(),
            model_name='example',
            calculating_second_derivatives='never',
        ).estimate(HybridEstimator.SEQ_X)

    assert len(FakeBiogeme.instances) == 1
    assert FakeBiogeme.instances[0].estimate_kwargs is None
    assert FakeBiogeme.results_queue == [first_stage, second_stage]


def test_seqx_allows_disabled_second_derivatives_without_murphy_topel(monkeypatch):
    first_stage = _result(
        beta_values={
            'struct_alpha': 0.21,
            'struct_sigma_log': -0.11,
            'measurement_intercept': 0.31,
        }
    )
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([first_stage, second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    result = HybridChoiceEstimator(
        _hybrid(),
        _database(),
        model_name='example',
        calculating_second_derivatives='never',
    ).estimate(HybridEstimator.SEQ_X, calculate_murphy_topel=False)

    assert result.murphy_topel is None
    assert FakeBiogeme.instances[0].estimate_kwargs == {}
    assert FakeBiogeme.instances[1].estimate_kwargs == {}


def test_seqx_rejects_panel_data_before_estimation(monkeypatch):
    FakeBiogeme.reset([])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )
    database = _database()
    monkeypatch.setattr(database, 'is_panel', lambda: True)

    with pytest.raises(BiogemeError, match='Panel data'):
        HybridChoiceEstimator(_hybrid(), database, model_name='example').estimate(
            HybridEstimator.SEQ_X, calculate_murphy_topel=False
        )

    assert FakeBiogeme.instances == []


def test_seqx_reuses_estimation_results_without_first_stage_optimization(monkeypatch):
    first_stage = _loaded_first_stage()
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )
    hybrid = _hybrid()

    result = HybridChoiceEstimator(
        hybrid,
        _database(),
        model_name='example',
        number_of_draws=32,
        seed=123,
    ).estimate(
        HybridEstimator.SEQ_X,
        first_stage_results=first_stage,
        calculate_murphy_topel=False,
    )

    assert result.first_stage is first_stage
    assert result.second_stage is second_stage
    assert result.metadata['first_stage_source'] == 'loaded'
    stage_one, stage_two = FakeBiogeme.instances
    assert stage_one.estimate_kwargs is None
    assert stage_two.estimate_kwargs == {}
    free_second_stage_names = {
        beta.name for beta in list_of_free_betas_in_expression(stage_two.formulas)
    }
    assert free_second_stage_names == {'choice_beta', 'choice_latent'}


def test_seqx_loads_relative_first_stage_yaml_before_changing_directory(
    monkeypatch, tmp_path
):
    first_stage = _loaded_first_stage()
    yaml_path = tmp_path / 'saved' / 'mimic.yaml'
    first_stage.dump_yaml_file(filename=str(yaml_path))
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )
    monkeypatch.chdir(tmp_path)

    result = HybridChoiceEstimator(
        _hybrid(),
        _database(),
        model_name='example',
        output_directory='results',
        number_of_draws=32,
        seed=123,
    ).estimate(
        HybridEstimator.SEQ_X,
        first_stage_results=Path('saved') / 'mimic.yaml',
        calculate_murphy_topel=False,
    )

    assert result.first_stage.model_name == 'saved_mimic'
    assert result.metadata['first_stage_results_file'] == str(yaml_path)
    assert FakeBiogeme.instances[0].estimate_kwargs is None
    assert FakeBiogeme.instances[1].estimate_kwargs == {}
    assert Path.cwd() == tmp_path


def test_seq_posterior_loaded_results_fix_all_parameters_and_calculate_murphy_topel(
    monkeypatch,
):
    first_stage = _loaded_first_stage()
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )
    sentinel = _murphy_topel_sentinel()
    captured = {}

    def fake_murphy_topel(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.calculate_murphy_topel',
        fake_murphy_topel,
    )
    hybrid = _hybrid()

    result = HybridChoiceEstimator(
        hybrid,
        _database(),
        model_name='example',
        number_of_draws=32,
        seed=123,
        calculating_second_derivatives='finite_differences',
    ).estimate(
        HybridEstimator.SEQ_POSTERIOR,
        first_stage_results=first_stage,
    )

    stage_one, stage_two = FakeBiogeme.instances
    assert stage_one.estimate_kwargs is None
    assert stage_two.estimate_kwargs == {}
    overrides = ParameterOverrides()
    for name in hybrid.first_stage_parameters:
        overrides.set(name, first_stage.get_beta_values()[name])
    expected_formula = apply_parameter_overrides(
        hybrid.fiml_log_likelihood - Variable(_MIMIC_CACHE_COLUMN), overrides
    )
    assert str(stage_two.formulas) == str(expected_formula)
    assert captured['first_stage_values'] == first_stage.get_beta_values()
    assert captured['choice_first_stage_parameters'] == hybrid.first_stage_parameters
    assert result.murphy_topel is sentinel
    np.testing.assert_array_equal(
        sentinel.covariance,
        sentinel.naive_covariance
        + sentinel.first_stage_correction
        + sentinel.cross_term_correction,
    )
    np.testing.assert_array_equal(
        captured['first_stage_evaluator'].draws_jax,
        stage_one.model_elements.draws_management.draws_jax,
    )


def test_loaded_and_fresh_first_stage_use_identical_murphy_topel_draws(monkeypatch):
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    def run(first_stage_results):
        estimated_first_stage = _result(
            beta_values={
                'struct_alpha': 0.21,
                'struct_sigma_log': -0.11,
                'measurement_intercept': 0.31,
            }
        )
        second_stage = _result(
            beta_values={'choice_beta': 0.41, 'choice_latent': -0.21}
        )
        results = (
            [second_stage]
            if first_stage_results is not None
            else [estimated_first_stage, second_stage]
        )
        FakeBiogeme.reset(results)
        captured = {}

        def fake_murphy_topel(**kwargs):
            captured.update(kwargs)
            return _murphy_topel_sentinel()

        monkeypatch.setattr(
            'biogeme.latent_variables.hybrid_estimation.calculate_murphy_topel',
            fake_murphy_topel,
        )
        HybridChoiceEstimator(
            _hybrid(),
            _database(),
            model_name='example',
            number_of_draws=32,
            seed=123,
        ).estimate(
            HybridEstimator.SEQ_X,
            first_stage_results=first_stage_results,
        )
        return {
            'first': np.asarray(captured['first_stage_evaluator'].draws_jax),
            'second': np.asarray(captured['second_stage_evaluator'].draws_jax),
        }

    fresh = run(None)
    loaded = run(_loaded_first_stage(seed=123))

    np.testing.assert_array_equal(loaded['first'], fresh['first'])
    np.testing.assert_array_equal(loaded['second'], fresh['second'])


def test_fiml_rejects_first_stage_results(monkeypatch):
    FakeBiogeme.reset([])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match='only.*sequential'):
        HybridChoiceEstimator(_hybrid(), _database(), model_name='example').estimate(
            HybridEstimator.FIML,
            first_stage_results=_loaded_first_stage(),
        )

    assert FakeBiogeme.instances == []


@pytest.mark.parametrize(
    ('raw_overrides', 'message'),
    [
        ({'convergence': False}, 'did not converge'),
        ({'optimization_complete': False}, 'optimization is incomplete'),
        ({'data_name': 'another_database'}, 'Data name mismatch'),
        ({'sample_size': 5}, 'Sample size mismatch'),
        ({'number_of_observations': 5}, 'Number of observations mismatch'),
        ({'number_of_draws': 64}, 'Number of draws mismatch'),
        (
            {'types_of_draws': {'struct_draw': 'UNIFORM'}},
            'Draw types mismatch',
        ),
        ({'monte_carlo': False}, 'Monte Carlo status mismatch'),
    ],
)
def test_sequential_rejects_incompatible_loaded_first_stage_results(
    monkeypatch, raw_overrides, message
):
    first_stage = _loaded_first_stage(**raw_overrides)
    second_stage = _result()
    FakeBiogeme.reset([second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match=message):
        HybridChoiceEstimator(
            _hybrid(),
            _database(),
            model_name='example',
            number_of_draws=32,
            seed=123,
        ).estimate(
            HybridEstimator.SEQ_X,
            first_stage_results=first_stage,
            calculate_murphy_topel=False,
        )

    assert FakeBiogeme.instances[0].estimate_kwargs is None
    assert FakeBiogeme.results_queue == [second_stage]


def test_seqx_loaded_results_require_choice_parameters_without_murphy_topel(
    monkeypatch,
):
    first_stage = _loaded_first_stage(beta_values={'struct_alpha': 0.21})
    second_stage = _result()
    FakeBiogeme.reset([second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match='struct_sigma_log'):
        HybridChoiceEstimator(
            _hybrid(),
            _database(),
            model_name='example',
            number_of_draws=32,
        ).estimate(
            HybridEstimator.SEQ_X,
            first_stage_results=first_stage,
            calculate_murphy_topel=False,
        )

    assert FakeBiogeme.results_queue == [second_stage]


def test_sequential_rejects_non_finite_loaded_first_stage_values(monkeypatch):
    first_stage = _loaded_first_stage(
        beta_values={
            'struct_alpha': 0.21,
            'struct_sigma_log': np.nan,
            'measurement_intercept': 0.31,
        }
    )
    second_stage = _result()
    FakeBiogeme.reset([second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match='non-finite.*struct_sigma_log'):
        HybridChoiceEstimator(
            _hybrid(),
            _database(),
            model_name='example',
            number_of_draws=32,
        ).estimate(
            HybridEstimator.SEQ_X,
            first_stage_results=first_stage,
            calculate_murphy_topel=False,
        )

    assert FakeBiogeme.results_queue == [second_stage]


def test_seqx_loaded_results_allow_unused_missing_parameter_without_murphy_topel(
    monkeypatch,
):
    first_stage = _loaded_first_stage(
        beta_values={'struct_alpha': 0.21, 'struct_sigma_log': -0.11}
    )
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    result = HybridChoiceEstimator(
        _hybrid(),
        _database(),
        model_name='example',
        number_of_draws=32,
    ).estimate(
        HybridEstimator.SEQ_X,
        first_stage_results=first_stage,
        calculate_murphy_topel=False,
    )

    assert result.second_stage is second_stage
    assert FakeBiogeme.instances[0].estimate_kwargs is None


def test_seqx_loaded_results_require_complete_parameters_for_murphy_topel(
    monkeypatch,
):
    first_stage = _loaded_first_stage(
        beta_values={'struct_alpha': 0.21, 'struct_sigma_log': -0.11}
    )
    second_stage = _result()
    FakeBiogeme.reset([second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match='measurement_intercept'):
        HybridChoiceEstimator(
            _hybrid(),
            _database(),
            model_name='example',
            number_of_draws=32,
        ).estimate(
            HybridEstimator.SEQ_X,
            first_stage_results=first_stage,
        )

    assert FakeBiogeme.results_queue == [second_stage]


def test_sequential_rejects_invalid_first_stage_results_type(monkeypatch):
    FakeBiogeme.reset([])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with pytest.raises(BiogemeError, match='EstimationResults.*YAML'):
        HybridChoiceEstimator(_hybrid(), _database(), model_name='example').estimate(
            HybridEstimator.SEQ_X,
            first_stage_results=object(),
            calculate_murphy_topel=False,
        )


def test_loaded_first_stage_provenance_is_attached_and_yaml_is_rewritten(
    monkeypatch,
):
    first_stage = _loaded_first_stage()
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    result = HybridChoiceEstimator(
        _hybrid(),
        _database(),
        model_name='example',
        number_of_draws=32,
        generate_yaml=True,
    ).estimate(
        HybridEstimator.SEQ_X,
        first_stage_results=first_stage,
        calculate_murphy_topel=False,
    )

    expected_metadata = {
        'estimator': 'SEQ-x',
        'first_stage_source': 'loaded',
        'first_stage_model_name': 'saved_mimic',
    }
    assert second_stage.raw_estimation_results.sequential_metadata == expected_metadata
    assert result.metadata == {'model_name': 'example', **expected_metadata}
    second_stage.dump_yaml_file.assert_called_once_with(filename='example_seqx.yaml')


def test_loaded_first_stage_warns_when_seed_differs(monkeypatch, caplog):
    first_stage = _loaded_first_stage(seed=123)
    second_stage = _result(beta_values={'choice_beta': 0.41, 'choice_latent': -0.21})
    FakeBiogeme.reset([second_stage])
    monkeypatch.setattr(
        'biogeme.latent_variables.hybrid_estimation.BIOGEME', FakeBiogeme
    )

    with caplog.at_level(
        logging.WARNING, logger='biogeme.latent_variables.hybrid_estimation'
    ):
        HybridChoiceEstimator(
            _hybrid(),
            _database(),
            model_name='example',
            number_of_draws=32,
            seed=456,
        ).estimate(
            HybridEstimator.SEQ_X,
            first_stage_results=first_stage,
            calculate_murphy_topel=False,
        )

    assert 'seed' in caplog.text.lower()
    assert '123' in caplog.text
    assert '456' in caplog.text


def test_differentiation_evaluator_reuses_multiple_unseeded_draws():
    hybrid = build_hybrid_choice_model(
        _latent_model(with_second_draw=True), _choice_likelihood()
    )
    database = _database()
    estimator = HybridChoiceEstimator(
        hybrid, database, model_name='example', number_of_draws=32, seed=0
    )
    biogeme = FakeBiogeme(
        database,
        hybrid.first_stage_log_likelihood,
        number_of_draws=32,
        seed=0,
    )

    evaluator = estimator._differentiation_evaluator(
        hybrid.first_stage_log_likelihood, biogeme
    )

    assert evaluator.draws_jax.shape == (6, 32, 2)
    assert np.any(evaluator.draws_jax != 0)
    np.testing.assert_array_equal(
        evaluator.draws_jax, biogeme.model_elements.draws_management.draws_jax
    )


def test_hybrid_estimation_objects_are_publicly_exported():
    from biogeme.latent_variables import (
        HybridChoiceEstimator as PublicHybridChoiceEstimator,
    )
    from biogeme.latent_variables import HybridEstimator as PublicHybridEstimator

    assert PublicHybridChoiceEstimator is HybridChoiceEstimator
    assert PublicHybridEstimator is HybridEstimator
