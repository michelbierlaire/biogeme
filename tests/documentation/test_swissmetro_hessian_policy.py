from pathlib import Path

import pytest

EXAMPLE_DIRECTORY = (
    Path(__file__).resolve().parents[2] / 'docs' / 'source' / 'examples' / 'swissmetro'
)

MIGRATED_EXAMPLES = [
    'plot_b12_panel.py',
    'plot_b12_panel_bis.py',
    'plot_b15a_panel_discrete.py',
    'plot_b15b_panel_discrete.py',
    'plot_b16_panel_discrete_socio_eco.py',
    'plot_b26_triangular_panel_mixture.py',
]

INTENTIONAL_NEVER_EXAMPLES = [
    'plot_b01b_logit.py',
    'plot_b27_monte_carlo_diagnostic.py',
]


def _contains_mode(source: str, mode: str) -> bool:
    return (
        f"calculating_second_derivatives='{mode}'" in source
        or f'calculating_second_derivatives="{mode}"' in source
    )


@pytest.mark.parametrize('filename', MIGRATED_EXAMPLES)
def test_estimation_examples_use_finite_differences_and_robust_reload(filename):
    source = (EXAMPLE_DIRECTORY / filename).read_text()

    assert _contains_mode(source, 'finite_differences')
    assert not _contains_mode(source, 'never')
    assert 'is_variance_covariance_available' in source
    assert 'EstimateVarianceCovariance.ROBUST' in source
    assert 'filename=yaml_file_name' in source
    assert 'yaml_file_name=yaml_file_name' in source
    assert 'finite-difference' in source.lower()


@pytest.mark.parametrize('filename', INTENTIONAL_NEVER_EXAMPLES)
def test_intentional_examples_keep_disabled_hessians(filename):
    source = (EXAMPLE_DIRECTORY / filename).read_text()

    assert _contains_mode(source, 'never')
