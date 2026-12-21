from __future__ import annotations

import sys
from pathlib import Path

import pytest

from biogeme.expressions import MonteCarlo, list_of_free_betas_in_expression, log
from biogeme.latent_variables import MeasurementModel

EXAMPLE_DIRECTORY = (
    Path(__file__).resolve().parents[2] / 'docs/source/examples/hybrid_choice_models'
)
sys.path.insert(0, str(EXAMPLE_DIRECTORY))

from hybrid_model_spec import (  # noqa: E402
    build_conditional_choice_likelihood,
    build_hybrid_model,
    build_latent_model,
)
from optima import read_data  # noqa: E402


def test_shared_gaussian_hybrid_matches_manual_objectives():
    built = build_latent_model(MeasurementModel.GAUSSIAN)
    choice = build_conditional_choice_likelihood(built)
    hybrid = build_hybrid_model(MeasurementModel.GAUSSIAN)

    assert str(hybrid.fiml_log_likelihood) == str(
        log(MonteCarlo(built.conditional_likelihood * choice))
    )
    assert str(hybrid.first_stage_log_likelihood) == str(
        log(built.integrated_likelihood)
    )
    assert str(hybrid.seqx_second_stage_log_likelihood) == str(log(MonteCarlo(choice)))


def test_shared_builder_preserves_intercept_and_availability():
    hybrid = build_hybrid_model(MeasurementModel.GAUSSIAN)
    free_names = {
        beta.name
        for beta in list_of_free_betas_in_expression(hybrid.fiml_log_likelihood)
    }

    assert 'struct_car_centric_attitude_intercept' in free_names
    assert 'car_is_available' in str(hybrid.conditional_choice_likelihood)


def test_gaussian_and_ordinal_normalization_are_shared():
    gaussian = build_latent_model(MeasurementModel.GAUSSIAN)
    ordinal = build_latent_model(MeasurementModel.ORDERED_PROBIT)

    assert (
        str(gaussian.parameters['measurement_intercept_Envir01']).replace('`', '')
        == '0.0'
    )
    assert (
        str(
            gaussian.parameters['measurement_coefficient_car_centric_attitude_Envir01']
        ).replace('`', '')
        == '-1.0'
    )
    assert (
        str(ordinal.parameters['measurement_Envir01_sigma']).replace('`', '') == '1.0'
    )


def test_read_data_works_outside_example_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    database = read_data()

    assert database.name == 'optima.dat'
    assert database.num_rows() == 889


def _assert_finite_difference_robust_checkpoint(source: str) -> None:
    assert "calculating_second_derivatives='finite_differences'" in source
    assert 'is_variance_covariance_available' in source
    assert 'EstimateVarianceCovariance.ROBUST' in source
    assert 'filename=yaml_file_name' in source
    assert 'yaml_file_name=yaml_file_name' in source
    assert 'estimate_or_load' not in source
    assert 'finite-difference' in source.lower()


@pytest.mark.parametrize(
    'filename',
    [
        'plot_h03_mode_lv_gauss_simult.py',
        'plot_h04_mode_lv_ordlogit_simult.py',
        'plot_h05_mode_lv_ordprobit_simult.py',
    ],
)
def test_fiml_examples_use_shared_builder_and_robust_checkpoints(filename):
    source = (EXAMPLE_DIRECTORY / filename).read_text()

    assert 'build_hybrid_model' in source
    assert 'hybrid_model.fiml_log_likelihood' in source
    assert 'hybrid_model.fiml_parameter_groups' in source
    assert 'combined_conditional_likelihood' not in source
    _assert_finite_difference_robust_checkpoint(source)


def test_seqx_example_is_self_contained_and_reports_second_stage():
    source = (EXAMPLE_DIRECTORY / 'plot_h08_mode_lv_gauss_seq.py').read_text()

    assert 'build_hybrid_model' in source
    assert 'HybridChoiceEstimator' in source
    assert 'HybridEstimator.SEQ_X' in source
    assert 'results.second_stage' in source
    assert 'calculate_murphy_topel=False' not in source
    assert 'from_yaml_file' not in source
    assert 'logit(v, None, Choice)' not in source


def test_seq_posterior_example_is_self_contained_and_reports_second_stage():
    source = (EXAMPLE_DIRECTORY / 'plot_h09_mode_lv_gauss_seq_posterior.py').read_text()

    assert 'build_hybrid_model' in source
    assert 'HybridEstimator.SEQ_POSTERIOR' in source
    assert 'results.second_stage' in source
    assert "calculating_second_derivatives='finite_differences'" in source
    assert 'calculate_murphy_topel=False' not in source
    assert 'estimate_or_load' not in source
    assert 'from_yaml_file' not in source


def test_seqx_reuse_example_loads_h02_and_changes_only_choice_specification():
    source = (EXAMPLE_DIRECTORY / 'plot_h10_mode_lv_gauss_seq_reuse.py').read_text()

    assert '.. _plot_h10_mode_lv_gauss_seq_reuse:' in source
    assert 'build_latent_model' in source
    assert 'build_hybrid_choice_model' in source
    assert 'generate_utility_functions' in source
    assert 'WaitingTimePT' in source
    assert 'choice_beta_waiting_time_pt' in source
    assert 'saved_results/plot_h02_lv_mimic_gauss.yaml' in source
    assert 'first_stage_results=' in source
    assert 'HybridEstimator.SEQ_X' in source
    assert 'results.second_stage' in source
    assert "calculating_second_derivatives='finite_differences'" in source
    assert 'calculate_murphy_topel=False' not in source
    assert '.. math::' in source
    assert 'choice_first_stage_parameters' in source
    assert 'first_stage_source' in source
    assert 'sequential_metadata' in source
    assert 'naive_covariance' in source
    assert 'first_stage_correction' in source
    assert 'cross_term_correction' in source
    assert 'seed' in source.lower()


def test_examples_respect_second_derivative_policy():
    for path in EXAMPLE_DIRECTORY.parent.rglob('*.py'):
        source = path.read_text()
        disabled_hessians = (
            "calculating_second_derivatives='never'" in source
            or 'calculating_second_derivatives="never"' in source
        )
        sequential_estimators = (
            'HybridEstimator.SEQ_X',
            'HybridEstimator.SEQ_POSTERIOR',
        )
        if (
            any(estimator in source for estimator in sequential_estimators)
            and 'calculate_murphy_topel=False' not in source
        ):
            assert not disabled_hessians, (
                f'{path} disables Hessians while requesting Murphy-Topel inference.'
            )
        for algorithm in ('simple_bounds_newton', 'TR-newton', 'LS-newton'):
            if (
                f"optimization_algorithm='{algorithm}'" in source
                or f'optimization_algorithm="{algorithm}"' in source
            ):
                assert not disabled_hessians, (
                    f'{path} combines {algorithm} with disabled Hessians.'
                )


def test_mimic_example_uses_shared_latent_builder_and_robust_checkpoint():
    source = (EXAMPLE_DIRECTORY / 'plot_h02_lv_mimic_gauss.py').read_text()

    assert 'build_latent_model' in source
    assert 'built_model.integrated_likelihood' in source
    _assert_finite_difference_robust_checkpoint(source)


def test_choice_module_uses_raw_mathematical_docstring():
    source = (EXAMPLE_DIRECTORY / 'choice_latent_variables.py').read_text()

    assert source.startswith('r"""')


def test_jed_generator_has_a_valid_shebang():
    source = (EXAMPLE_DIRECTORY / 'generate_jed_run.py').read_text()

    assert source.startswith('#!/usr/bin/env python3')


def test_hessian_benchmark_uses_hybrid_fiml_property():
    source = (
        Path(__file__).resolve().parents[2] / 'tests/jax/benchmark_chunked_hessian.py'
    ).read_text()

    assert "namespace['hybrid_model'].fiml_log_likelihood" in source


def test_override_example_uses_shared_joint_expression_without_estimating():
    source = (EXAMPLE_DIRECTORY / 'plot_h07_mode_lv_parameter_overrides.py').read_text()

    assert 'build_hybrid_model' in source
    assert 'hybrid_model.conditional_joint_likelihood' in source
    assert 'apply_parameter_overrides' in source
    assert 'BIOGEME(' not in source
