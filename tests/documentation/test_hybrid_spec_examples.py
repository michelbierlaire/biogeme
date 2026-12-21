from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SPEC_DIRECTORY = (
    Path(__file__).resolve().parents[2]
    / 'docs/source/examples/hybrid_choice_specs'
)
sys.path.insert(0, str(SPEC_DIRECTORY))

from two_latent_variables_spec import car_centric_attitude  # noqa: E402


def test_two_latent_spec_has_no_duplicate_explanatory_variables():
    variables = list(car_centric_attitude.structural_equation.explanatory_variables)

    assert len(variables) == len(set(variables))
    assert 'high_education' in variables


def test_generated_b01_modules_do_not_duplicate_high_education(tmp_path):
    completed = subprocess.run(
        [sys.executable, str(SPEC_DIRECTORY / 'plot_b01_model_specification.py')],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    paths = list((tmp_path / 'b01_generated_files').glob('case_*.py'))
    assert paths
    for path in paths:
        source = path.read_text()
        assert source.count(
            'struct_car_centric_attitude_high_education * high_education'
        ) <= 1, path


def test_two_latent_spec_documents_difference_from_choice_example():
    source = (SPEC_DIRECTORY / 'two_latent_variables_spec.py').read_text()

    assert 'environmental_attitude' in source
    assert 'choice' in source.lower()


def test_b01_does_not_claim_automatic_normalization():
    source = (SPEC_DIRECTORY / 'plot_b01_model_specification.py').read_text()

    assert 'automatic normalization and an explicit normalization plan' not in source
    assert 'automatic vs explicit' not in source
    assert 'does not perform automatic normalization' in source
    assert 'empty plan' in source
    assert 'not an estimation-ready identification scheme' in source


def test_b00_warning_cases_describe_actual_resolver_behavior():
    source = (SPEC_DIRECTORY / 'plot_b00_normalization.py').read_text()

    assert 'Case 6a: latent variable with no indicator' in source
    assert 'Case 6b: unused threshold type is omitted' in source
    assert 'Case 6c: threshold system used by one indicator' in source
    assert 'Case 6d: shared indicators and reference-indicator warnings' in source
    assert 'warning - latent variable with no indicator' not in source
    assert 'warning - threshold system used by no indicator' not in source
    assert 'warning - threshold system with only one indicator' not in source
    assert 'warning - no unique indicator for either latent variable' not in source


def test_b00_expected_validation_errors_catch_value_error():
    source = (SPEC_DIRECTORY / 'plot_b00_normalization.py').read_text()

    assert 'except Exception' not in source
    assert 'except ValueError' in source


def test_spec_readme_distinguishes_specification_from_estimation():
    source = (SPEC_DIRECTORY / 'README.rst').read_text()

    assert 'No estimation is performed' in source
    assert 'hybrid_estimation' in source
    assert 'ML-only' in source
