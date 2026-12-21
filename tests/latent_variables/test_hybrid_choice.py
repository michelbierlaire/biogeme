from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from biogeme.database import Database
from biogeme.exceptions import BiogemeError
from biogeme.expressions import (
    Beta,
    Draws,
    MonteCarlo,
    Numeric,
    ParameterOverrides,
    Variable,
    apply_parameter_overrides,
    exp,
    list_of_free_betas_in_expression,
    log,
)
from biogeme.jax_calculator import evaluate_expression
from biogeme.latent_variables.biogeme_builder import BuiltBiogemeModel
from biogeme.latent_variables.hybrid_choice import (
    BuiltHybridChoiceModel,
    build_hybrid_choice_model,
)
from biogeme.models import logit


def _latent_model(
    *, bayesian: bool = False, with_second_draw: bool = False
) -> BuiltBiogemeModel:
    struct_alpha = Beta('struct_alpha', 0.2, None, None, 0)
    struct_sigma_log = Beta('struct_sigma_log', -0.1, None, None, 0)
    measurement_intercept = Beta('measurement_intercept', 0.3, None, None, 0)
    struct_sigma = exp(struct_sigma_log)
    latent = struct_alpha + struct_sigma * Draws('struct_draw', 'NORMAL')
    if with_second_draw:
        latent = latent + 0.5 * Draws('second_draw', 'NORMAL')
    measurement_mean = measurement_intercept + latent
    measurement_term = exp(-0.5 * (Variable('I') - measurement_mean) ** 2)
    return BuiltBiogemeModel(
        parameters={
            'struct_alpha': struct_alpha,
            'struct_sigma': struct_sigma,
            'measurement_intercept': measurement_intercept,
        },
        estimated_parameter_names={
            'struct_alpha': 'struct_alpha',
            'struct_sigma': 'struct_sigma_log',
            'measurement_intercept': 'measurement_intercept',
        },
        parameter_groups={
            'Structural equation': ['struct_alpha', 'struct_sigma_log'],
            'Measurement equation: I': ['measurement_intercept'],
        },
        latent_expressions={'LV': latent},
        threshold_expressions={},
        measurement_terms={'I': measurement_term},
        conditional_likelihood=None if bayesian else measurement_term,
        conditional_log_likelihood=log(measurement_term),
        integrated_likelihood=None if bayesian else MonteCarlo(measurement_term),
    )


def _choice_likelihood(*, include_indicator: bool = False):
    beta_choice = Beta('choice_beta', 0.4, None, None, 0)
    beta_latent = Beta('choice_latent', -0.2, None, None, 0)
    fixed_choice = Beta('choice_fixed', 0.7, None, None, 1)
    latent_model = _latent_model()
    utility = (
        beta_choice * Variable('x')
        + beta_latent * latent_model.latent_expressions['LV']
        + fixed_choice
    )
    if include_indicator:
        utility = utility + Beta('choice_indicator', 0.1, None, None, 0) * Variable('I')
    return logit({0: 0.0, 1: utility}, None, Variable('choice'))


def _database() -> Database:
    return Database(
        'hybrid_test',
        pd.DataFrame(
            {
                'I': [0.1, -0.2, 0.4, 0.3, -0.1, 0.2],
                'x': [0.0, 1.0, 0.5, -0.4, 0.8, -0.7],
                'choice': [0, 1, 1, 0, 1, 0],
            }
        ),
        use_jit=False,
    )


def _beta_values() -> dict[str, float]:
    return {
        'struct_alpha': 0.2,
        'struct_sigma_log': -0.1,
        'measurement_intercept': 0.3,
        'choice_beta': 0.4,
        'choice_latent': -0.2,
    }


def _evaluate(expression, database: Database) -> np.ndarray:
    np.random.seed(12345)
    return evaluate_expression(
        expression=expression,
        numerically_safe=False,
        use_jit=False,
        database=database,
        betas=_beta_values(),
        number_of_draws=32,
        aggregation=False,
    )


def test_hybrid_choice_objects_are_publicly_exported():
    from biogeme.latent_variables import (
        BuiltHybridChoiceModel as PublicBuiltHybridChoiceModel,
    )
    from biogeme.latent_variables import (
        build_hybrid_choice_model as public_build_hybrid_choice_model,
    )

    assert PublicBuiltHybridChoiceModel is BuiltHybridChoiceModel
    assert public_build_hybrid_choice_model is build_hybrid_choice_model


def test_build_hybrid_choice_model_infers_parameter_blocks():
    latent_model = _latent_model()
    choice = _choice_likelihood()

    hybrid = build_hybrid_choice_model(latent_model, choice)

    assert isinstance(hybrid, BuiltHybridChoiceModel)
    assert hybrid.latent_model is latent_model
    assert hybrid.conditional_choice_likelihood is choice
    assert hybrid.first_stage_parameters == (
        'struct_alpha',
        'struct_sigma_log',
        'measurement_intercept',
    )
    assert hybrid.second_stage_parameters == ('choice_beta', 'choice_latent')
    assert hybrid.choice_first_stage_parameters == (
        'struct_alpha',
        'struct_sigma_log',
    )


def test_build_hybrid_choice_model_accepts_explicit_parameter_order():
    hybrid = build_hybrid_choice_model(
        _latent_model(),
        _choice_likelihood(),
        second_stage_parameters=('choice_latent', 'choice_beta'),
    )

    assert hybrid.second_stage_parameters == ('choice_latent', 'choice_beta')


def test_build_hybrid_choice_model_rejects_incomplete_explicit_partition():
    with pytest.raises(BiogemeError, match='second-stage parameters'):
        build_hybrid_choice_model(
            _latent_model(),
            _choice_likelihood(),
            second_stage_parameters=('choice_beta',),
        )


def test_build_hybrid_choice_model_rejects_bayesian_latent_model():
    with pytest.raises(BiogemeError, match='maximum-likelihood'):
        build_hybrid_choice_model(_latent_model(bayesian=True), _choice_likelihood())


def test_build_hybrid_choice_model_requires_a_choice_parameter():
    latent_model = _latent_model()
    choice = logit(
        {0: 0.0, 1: latent_model.latent_expressions['LV']},
        None,
        Variable('choice'),
    )

    with pytest.raises(BiogemeError, match='second-stage'):
        build_hybrid_choice_model(latent_model, choice)


def test_build_hybrid_choice_model_warns_when_indicators_enter_choice():
    with pytest.warns(UserWarning, match='SEQ-x'):
        build_hybrid_choice_model(
            _latent_model(), _choice_likelihood(include_indicator=True)
        )


def test_hybrid_objectives_match_manual_construction():
    latent_model = _latent_model()
    choice = _choice_likelihood()
    hybrid = build_hybrid_choice_model(latent_model, choice)
    database = _database()

    manual_fiml = log(MonteCarlo(latent_model.conditional_likelihood * choice))
    manual_first_stage = log(latent_model.integrated_likelihood)
    manual_second_stage = log(MonteCarlo(choice))

    np.testing.assert_allclose(
        _evaluate(hybrid.fiml_log_likelihood, database),
        _evaluate(manual_fiml, database),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _evaluate(hybrid.first_stage_log_likelihood, database),
        _evaluate(manual_first_stage, database),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _evaluate(hybrid.seqx_second_stage_log_likelihood, database),
        _evaluate(manual_second_stage, database),
        rtol=1e-6,
        atol=1e-6,
    )


def test_hybrid_construction_does_not_mutate_latent_model():
    latent_model = _latent_model()
    conditional_before = str(latent_model.conditional_likelihood)
    integrated_before = str(latent_model.integrated_likelihood)
    latent_before = str(latent_model.latent_expressions['LV'])

    build_hybrid_choice_model(latent_model, _choice_likelihood())

    assert str(latent_model.conditional_likelihood) == conditional_before
    assert str(latent_model.integrated_likelihood) == integrated_before
    assert str(latent_model.latent_expressions['LV']) == latent_before


def test_symbolic_second_stage_expression_retains_first_stage_parameters():
    hybrid = build_hybrid_choice_model(_latent_model(), _choice_likelihood())

    free_names = {
        beta.name
        for beta in list_of_free_betas_in_expression(
            hybrid.seqx_second_stage_log_likelihood
        )
    }

    assert free_names == {
        'struct_alpha',
        'struct_sigma_log',
        'choice_beta',
        'choice_latent',
    }


def test_posterior_objective_is_fiml_minus_first_stage():
    hybrid = build_hybrid_choice_model(_latent_model(), _choice_likelihood())
    database = _database()
    manual = hybrid.fiml_log_likelihood - hybrid.first_stage_log_likelihood

    np.testing.assert_allclose(
        _evaluate(hybrid.posterior_second_stage_log_likelihood, database),
        _evaluate(manual, database),
        rtol=1e-6,
        atol=1e-6,
    )


def test_posterior_reduces_to_prior_when_measurement_is_noninformative():
    latent_model = replace(
        _latent_model(),
        conditional_likelihood=1.0,
        integrated_likelihood=MonteCarlo(1.0),
    )
    hybrid = build_hybrid_choice_model(latent_model, _choice_likelihood())
    database = _database()

    np.testing.assert_allclose(
        _evaluate(hybrid.posterior_second_stage_log_likelihood, database),
        _evaluate(hybrid.seqx_second_stage_log_likelihood, database),
        rtol=1e-6,
        atol=1e-6,
    )


def test_posterior_is_zero_for_degenerate_choice():
    hybrid = replace(
        build_hybrid_choice_model(_latent_model(), _choice_likelihood()),
        conditional_choice_likelihood=Numeric(1.0),
    )

    np.testing.assert_allclose(
        _evaluate(hybrid.posterior_second_stage_log_likelihood, _database()),
        np.zeros(6),
        rtol=1e-6,
        atol=1e-6,
    )


def test_posterior_expression_retains_all_parameters_for_differentiation():
    hybrid = build_hybrid_choice_model(_latent_model(), _choice_likelihood())

    free_names = {
        beta.name
        for beta in list_of_free_betas_in_expression(
            hybrid.posterior_second_stage_log_likelihood
        )
    }

    assert free_names == set(hybrid.first_stage_parameters) | set(
        hybrid.second_stage_parameters
    )


def test_posterior_override_fixes_all_first_stage_parameters():
    hybrid = build_hybrid_choice_model(_latent_model(), _choice_likelihood())
    overrides = ParameterOverrides()
    for name in hybrid.first_stage_parameters:
        overrides.set(name, 0.123)

    transformed = apply_parameter_overrides(
        hybrid.posterior_second_stage_log_likelihood, overrides
    )
    free_names = {beta.name for beta in list_of_free_betas_in_expression(transformed)}

    assert free_names == set(hybrid.second_stage_parameters)
    assert 'measurement_intercept' not in free_names


def test_indicator_warning_distinguishes_sequential_estimators():
    with pytest.warns(UserWarning) as warning:
        build_hybrid_choice_model(
            _latent_model(), _choice_likelihood(include_indicator=True)
        )

    message = str(warning[0].message).lower()
    assert 'seq-x' in message
    assert 'posterior-integrated' in message
