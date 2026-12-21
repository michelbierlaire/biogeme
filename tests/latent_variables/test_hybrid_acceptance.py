from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biogeme.database import Database
from biogeme.distributions import normalpdf
from biogeme.expressions import (
    Beta,
    Draws,
    MonteCarlo,
    MultipleProduct,
    MultipleSum,
    Variable,
    exp,
    log,
)
from biogeme.latent_variables import (
    HybridChoiceEstimator,
    HybridEstimator,
    build_hybrid_choice_model,
)
from biogeme.latent_variables.biogeme_builder import BuiltBiogemeModel
from biogeme.models import logit
from biogeme.results_processing import (
    EstimateVarianceCovariance,
    EstimationResults,
    get_pandas_estimated_parameters,
)


def _acceptance_hybrid():
    mu = Beta('mu', 0.0, None, None, 0)
    kappa = Beta('kappa', 0.0, None, None, 0)
    beta_0 = Beta('beta_0', 0.0, None, None, 0)
    beta_x = Beta('beta_x', 0.0, None, None, 0)
    beta_latent = Beta('beta_latent', 0.0, None, None, 0)

    measurement_1 = normalpdf(Variable('I1') - mu)
    measurement_2 = normalpdf(Variable('I2') - kappa)
    conditional_measurement = MultipleProduct([measurement_1, measurement_2])
    latent_model = BuiltBiogemeModel(
        parameters={'mu': mu, 'kappa': kappa},
        estimated_parameter_names={'mu': 'mu', 'kappa': 'kappa'},
        parameter_groups={'Latent model': ['mu', 'kappa']},
        latent_expressions={'LV': mu * Variable('z')},
        threshold_expressions={},
        measurement_terms={'I1': measurement_1, 'I2': measurement_2},
        conditional_likelihood=conditional_measurement,
        conditional_log_likelihood=MultipleSum(
            [log(measurement_1), log(measurement_2)]
        ),
        integrated_likelihood=MonteCarlo(conditional_measurement),
    )
    utility = (
        beta_0
        + beta_x * Variable('x')
        + beta_latent * latent_model.latent_expressions['LV']
    )
    choice = logit({0: 0.0, 1: utility}, None, Variable('choice'))
    return build_hybrid_choice_model(latent_model, choice)


def _stochastic_hybrid():
    mu = Beta('mu', 0.0, None, None, 0)
    log_sigma = Beta('log_sigma', 0.0, None, None, 0)
    kappa = Beta('kappa', 0.0, None, None, 0)
    beta_0 = Beta('beta_0', 0.0, None, None, 0)
    beta_x = Beta('beta_x', 0.0, None, None, 0)
    beta_latent = Beta('beta_latent', 0.0, None, None, 0)
    latent = mu + exp(log_sigma) * Draws('omega', 'NORMAL')

    measurement_1 = normalpdf(Variable('I1') - latent)
    measurement_2 = normalpdf(Variable('I2') - kappa)
    conditional_measurement = MultipleProduct([measurement_1, measurement_2])
    latent_model = BuiltBiogemeModel(
        parameters={'mu': mu, 'sigma': exp(log_sigma), 'kappa': kappa},
        estimated_parameter_names={
            'mu': 'mu',
            'sigma': 'log_sigma',
            'kappa': 'kappa',
        },
        parameter_groups={'Latent model': ['mu', 'log_sigma', 'kappa']},
        latent_expressions={'LV': latent},
        threshold_expressions={},
        measurement_terms={'I1': measurement_1, 'I2': measurement_2},
        conditional_likelihood=conditional_measurement,
        conditional_log_likelihood=MultipleSum(
            [log(measurement_1), log(measurement_2)]
        ),
        integrated_likelihood=MonteCarlo(conditional_measurement),
    )
    utility = beta_0 + beta_x * Variable('x') + beta_latent * latent * Variable('z')
    choice = logit({0: 0.0, 1: utility}, None, Variable('choice'))
    return build_hybrid_choice_model(latent_model, choice)


def _acceptance_database(number_of_observations: int = 300) -> Database:
    rng = np.random.default_rng(20261216)
    mu = 0.3
    kappa = -0.4
    x = rng.normal(size=number_of_observations)
    z = rng.normal(size=number_of_observations)
    eta = -0.2 + 0.8 * x + 0.5 * mu * z
    probability = 1 / (1 + np.exp(-eta))
    return Database(
        'hybrid_acceptance',
        pd.DataFrame(
            {
                'I1': mu + rng.normal(size=number_of_observations),
                'I2': kappa + rng.normal(size=number_of_observations),
                'x': x,
                'z': z,
                'choice': rng.binomial(1, probability),
            }
        ),
        use_jit=False,
    )


def _stochastic_database(number_of_observations: int = 300) -> Database:
    rng = np.random.default_rng(20261217)
    mu = 0.3
    sigma = 0.5
    kappa = -0.4
    x = rng.normal(size=number_of_observations)
    z = rng.normal(size=number_of_observations)
    latent = mu + sigma * rng.normal(size=number_of_observations)
    eta = -0.2 + 0.8 * x + 0.5 * latent * z
    probability = 1 / (1 + np.exp(-eta))
    return Database(
        'hybrid_stochastic_acceptance',
        pd.DataFrame(
            {
                'I1': latent + rng.normal(size=number_of_observations),
                'I2': kappa + rng.normal(size=number_of_observations),
                'x': x,
                'z': z,
                'choice': rng.binomial(1, probability),
            }
        ),
        use_jit=False,
    )


def _estimator(hybrid, database, *, output: bool = False):
    return HybridChoiceEstimator(
        hybrid,
        database,
        model_name='acceptance',
        number_of_draws=16,
        seed=123,
        calculating_second_derivatives='analytical',
        generate_yaml=output,
        generate_html=output,
        numerically_safe=True,
        max_iterations=200,
    )


def test_real_seqx_estimation_and_murphy_topel_reporting():
    database = _acceptance_database()

    results = _estimator(_acceptance_hybrid(), database).estimate(HybridEstimator.SEQ_X)

    assert results.first_stage.algorithm_has_converged
    assert results.second_stage.algorithm_has_converged
    first_values = results.first_stage.get_beta_values()
    assert first_values['mu'] == pytest.approx(
        database.dataframe['I1'].mean(), abs=1e-5
    )
    assert first_values['kappa'] == pytest.approx(
        database.dataframe['I2'].mean(), abs=1e-5
    )

    murphy_topel = results.murphy_topel
    assert murphy_topel is not None
    assert murphy_topel.is_valid
    assert murphy_topel.covariance.shape == (3, 3)
    assert np.all(np.isfinite(murphy_topel.covariance))
    assert np.all(np.diag(murphy_topel.covariance) > 0)
    np.testing.assert_allclose(
        murphy_topel.naive_covariance
        + murphy_topel.first_stage_correction
        + murphy_topel.cross_term_correction,
        murphy_topel.covariance,
        rtol=1e-8,
        atol=1e-8,
    )

    tables = get_pandas_estimated_parameters(
        results.second_stage,
        variance_covariance_type=EstimateVarianceCovariance.MURPHY_TOPEL,
    )
    frame = tables['Estimated parameters']
    assert len(frame) == 3
    assert np.all(np.isfinite(frame['Murphy-Topel std err.']))
    assert np.all(frame['Murphy-Topel std err.'] > 0)

    default_tables = get_pandas_estimated_parameters(results.second_stage)
    assert 'Murphy-Topel std err.' in default_tables['Estimated parameters'].columns


def test_real_seq_posterior_estimation_and_murphy_topel_orthogonality():
    results = HybridChoiceEstimator(
        _acceptance_hybrid(),
        _acceptance_database(),
        model_name='posterior_acceptance',
        number_of_draws=16,
        seed=123,
        calculating_second_derivatives='finite_differences',
        generate_yaml=False,
        generate_html=False,
        numerically_safe=True,
        max_iterations=200,
    ).estimate(HybridEstimator.SEQ_POSTERIOR)

    assert results.first_stage.algorithm_has_converged
    assert results.second_stage.algorithm_has_converged
    murphy_topel = results.murphy_topel
    assert murphy_topel is not None
    assert murphy_topel.is_valid
    assert murphy_topel.covariance.shape == (3, 3)
    assert np.all(np.isfinite(murphy_topel.covariance))
    assert np.all(np.diag(murphy_topel.covariance) > 0)
    np.testing.assert_allclose(
        murphy_topel.naive_covariance
        + murphy_topel.first_stage_correction
        + murphy_topel.cross_term_correction,
        murphy_topel.covariance,
        rtol=1e-8,
        atol=1e-8,
    )
    # Posterior-integrated SEQ has orthogonal conditional and first-stage
    # scores, so the cross-term correction vanishes in population.
    np.testing.assert_allclose(
        murphy_topel.cross_term_correction,
        np.zeros((3, 3)),
        atol=2e-3,
    )


def test_real_fiml_estimation_uses_same_hybrid_specification():
    results = _estimator(_acceptance_hybrid(), _acceptance_database()).estimate(
        HybridEstimator.FIML
    )

    assert results.algorithm_has_converged
    assert len(results.beta_names) == 5
    assert results.raw_estimation_results.murphy_topel is None


def test_real_seqx_rewrites_yaml_and_html_with_murphy_topel(tmp_path):
    results = HybridChoiceEstimator(
        _acceptance_hybrid(),
        _acceptance_database(),
        model_name='acceptance',
        output_directory=tmp_path,
        number_of_draws=16,
        seed=123,
        calculating_second_derivatives='finite_differences',
        generate_yaml=True,
        generate_html=True,
        numerically_safe=True,
        max_iterations=200,
    ).estimate(HybridEstimator.SEQ_X)

    yaml_path = tmp_path / 'acceptance_seqx.yaml'
    html_path = tmp_path / 'acceptance_seqx.html'
    assert yaml_path.exists()
    assert html_path.exists()
    loaded = EstimationResults.from_yaml_file(str(yaml_path))
    assert loaded.raw_estimation_results.murphy_topel is not None
    np.testing.assert_allclose(
        loaded.raw_estimation_results.murphy_topel,
        results.murphy_topel.covariance,
    )
    np.testing.assert_allclose(
        loaded.raw_estimation_results.murphy_topel_naive_covariance,
        results.murphy_topel.naive_covariance,
    )
    np.testing.assert_allclose(
        loaded.raw_estimation_results.murphy_topel_first_stage_correction,
        results.murphy_topel.first_stage_correction,
    )
    np.testing.assert_allclose(
        loaded.raw_estimation_results.murphy_topel_cross_term_correction,
        results.murphy_topel.cross_term_correction,
    )
    assert loaded.raw_estimation_results.second_derivatives_mode == 'finite_differences'
    assert loaded.raw_estimation_results.variance_covariance_type == 'Murphy-Topel'
    assert 'Murphy-Topel' in html_path.read_text()


def test_real_seqx_with_monte_carlo_latent_draws():
    results = HybridChoiceEstimator(
        _stochastic_hybrid(),
        _stochastic_database(),
        model_name='stochastic_acceptance',
        number_of_draws=64,
        seed=123,
        calculating_second_derivatives='finite_differences',
        generate_yaml=False,
        generate_html=False,
        numerically_safe=True,
        max_iterations=300,
    ).estimate(HybridEstimator.SEQ_X)

    assert results.first_stage.algorithm_has_converged
    assert results.second_stage.algorithm_has_converged
    assert results.murphy_topel is not None
    assert results.murphy_topel.is_valid
    assert results.murphy_topel.covariance.shape == (3, 3)
    assert np.all(np.isfinite(results.murphy_topel.covariance))
    assert np.all(np.diag(results.murphy_topel.covariance) > 0)
