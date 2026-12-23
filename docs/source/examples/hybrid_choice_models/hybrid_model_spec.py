"""Shared construction of the Optima hybrid-choice examples.

This module keeps the semantic specification, measurement configuration,
normalization, and choice construction in one place. It is intentionally not a
``plot_`` script: Sphinx-Gallery treats it as a supporting module rather than an
example to execute independently.

Michel Bierlaire
Tue Dec 22 2026, 11:25:39
"""

from __future__ import annotations

from pathlib import Path

from choice_latent_variables import generate_availability, generate_utility_functions
from likert_spec import likert_indicators, likert_types
from one_latent_variable_spec import latent_variables
from optima import Choice

from biogeme.expressions import Expression
from biogeme.latent_variables import (
    BuildContext,
    BuiltBiogemeModel,
    BuiltHybridChoiceModel,
    EstimationMode,
    Fixing,
    IndicatorMeasurementSpec,
    MeasurementConfiguration,
    MeasurementIntercept,
    MeasurementLoading,
    MeasurementModel,
    MeasurementSigma,
    NormalizationPlan,
    PositiveParameterSpec,
    PositivityMode,
    build_biogeme_model,
    build_hybrid_choice_model,
    resolve_model,
)
from biogeme.models import logit
from biogeme.results_processing import EstimationResults, TwoStageEstimationResults

DEFAULT_MEASUREMENT_SIGMA_START = 10.0
MIMIC_SEED = 123
MIMIC_NUMERICALLY_SAFE = True


def load_sequential_results(
    first_stage_file: Path,
    second_stage_file: Path,
    estimator,
    *,
    seed: int,
    number_of_draws: int,
) -> TwoStageEstimationResults:
    """Read the completed stage results without evaluating the likelihoods."""
    first_stage = EstimationResults.from_yaml_file(filename=str(first_stage_file))
    second_stage = EstimationResults.from_yaml_file(filename=str(second_stage_file))
    metadata = second_stage.raw_estimation_results.sequential_metadata or {}
    if not (
        first_stage.algorithm_has_converged
        and second_stage.algorithm_has_converged
        and first_stage.model_name == first_stage_file.stem
        and second_stage.model_name == second_stage_file.stem
        and first_stage.seed == second_stage.seed == seed
        and first_stage.number_of_draws == second_stage.number_of_draws == number_of_draws
        and second_stage.raw_estimation_results.murphy_topel is not None
        and metadata.get('estimator') == str(estimator)
        and metadata.get('first_stage_model_name') == first_stage.model_name
    ):
        raise ValueError(
            f'Incomplete or mismatched sequential results: {second_stage_file}'
        )
    return TwoStageEstimationResults(
        first_stage=first_stage,
        second_stage=second_stage,
        estimator=estimator,
        metadata=metadata,
    )


def make_build_context() -> BuildContext:
    """Create the maximum-likelihood context shared by the examples.

    :return: Context using the default ML draw type and log-exp positivity.
    :rtype: BuildContext
    """
    default_context = BuildContext.default(EstimationMode.MAXIMUM_LIKELIHOOD)
    return BuildContext(
        estimation_mode=default_context.estimation_mode,
        draw_type=default_context.draw_type,
        positivity_mode=PositivityMode.LOG_EXP,
        naming=default_context.naming,
        ordinal_eps=default_context.ordinal_eps,
        ordinal_enforce_order=default_context.ordinal_enforce_order,
    )


def make_measurement_configuration(
    measurement_model: MeasurementModel,
) -> MeasurementConfiguration:
    """Create the measurement configuration for all declared indicators.

    :param measurement_model: Gaussian, ordered-logit, or ordered-probit model.
    :type measurement_model: MeasurementModel
    :return: Configuration with one specification per declared indicator.
    :rtype: MeasurementConfiguration
    """
    return MeasurementConfiguration(
        specifications=[
            IndicatorMeasurementSpec(
                indicator_name=indicator.name,
                measurement_model=measurement_model,
                measurement_sigma=PositiveParameterSpec(
                    start=DEFAULT_MEASUREMENT_SIGMA_START
                ),
            )
            for indicator in likert_indicators
        ]
    )


def make_normalization_plan(
    measurement_model: MeasurementModel,
) -> NormalizationPlan:
    """Create the identification constraints shared by the examples.

    ``Envir01`` anchors the latent-variable location and orientation for every
    measurement model. Ordinal models additionally fix its measurement sigma to
    one to anchor the ordinal threshold scale.

    :param measurement_model: Measurement distribution used by the indicators.
    :type measurement_model: MeasurementModel
    :return: Reference-indicator and, for ordinal models, threshold-scale
        normalization.
    :rtype: NormalizationPlan
    """
    normalization_plan = NormalizationPlan()
    if measurement_model in {
        MeasurementModel.ORDERED_LOGIT,
        MeasurementModel.ORDERED_PROBIT,
    }:
        normalization_plan.add(
            Fixing(
                MeasurementSigma('Envir01'),
                1.0,
                note=f'{measurement_model.value} measurement model: scale normalization',
            )
        )
    normalization_plan.add(
        Fixing(
            MeasurementIntercept('Envir01'),
            0.0,
            note='car_centric_attitude reference indicator: location',
        )
    )
    normalization_plan.add(
        Fixing(
            MeasurementLoading('car_centric_attitude', 'Envir01'),
            -1.0,
            note='car_centric_attitude reference indicator: scale and orientation',
        )
    )
    return normalization_plan


def build_latent_model(
    measurement_model: MeasurementModel = MeasurementModel.GAUSSIAN,
) -> BuiltBiogemeModel:
    """Resolve and build the shared latent-variable and measurement model.

    :param measurement_model: Measurement distribution used by the indicators.
    :type measurement_model: MeasurementModel
    :return: Live latent-variable and measurement expressions.
    :rtype: BuiltBiogemeModel
    """
    resolved_model = resolve_model(
        latent_variables=latent_variables,
        likert_indicators=likert_indicators,
        likert_types=likert_types,
        measurement_configuration=make_measurement_configuration(measurement_model),
        context=make_build_context(),
        normalization_plan=make_normalization_plan(measurement_model),
    )
    return build_biogeme_model(resolved_model)


def build_conditional_choice_likelihood(
    built_model: BuiltBiogemeModel,
) -> Expression:
    """Construct the mode-choice probability with availability.

    :param built_model: Live latent model supplying the latent expressions.
    :type built_model: BuiltBiogemeModel
    :return: Logit probability of the observed mode choice, conditional on the
        latent expressions and car availability.
    :rtype: Expression
    """
    utilities = generate_utility_functions(built_model.latent_expressions)
    availability = generate_availability()
    return logit(utilities, availability, Choice)


def build_hybrid_model(
    measurement_model: MeasurementModel = MeasurementModel.GAUSSIAN,
) -> BuiltHybridChoiceModel:
    """Build the complete shared hybrid-choice specification.

    :param measurement_model: Measurement distribution used by the indicators.
    :type measurement_model: MeasurementModel
    :return: Hybrid model containing the latent, measurement, and choice
        components, including availability.
    :rtype: BuiltHybridChoiceModel
    """
    built_model = build_latent_model(measurement_model)
    conditional_choice_likelihood = build_conditional_choice_likelihood(built_model)
    return build_hybrid_choice_model(built_model, conditional_choice_likelihood)
