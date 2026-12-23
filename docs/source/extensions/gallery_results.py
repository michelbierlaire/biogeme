"""Read JED fixtures while Sphinx-Gallery executes an example."""

import re
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

# These examples refit models or run searches whose full results are not in the
# JED archives. Sphinx still publishes their source. The JED runner is independent
# of this list and continues to execute them.
SOURCE_ONLY = (
    'assisted/plot_b00logit.py',
    'assisted/plot_b01model.py',
    'assisted/plot_b02nonlinear.py',
    'assisted/plot_b03alt_spec.py',
    'assisted/plot_b04segmentation.py',
    'assisted/plot_b05alt_spec_segmentation.py',
    'assisted/plot_b07everything_assisted.py',
    'assisted/plot_b09post_processing.py',
    'bayesian_swissmetro/plot_b04_validation.py',
    'programmers/plot_optimization.py',
    'swissmetro/plot_b01e_logit_all_algos.py',
    'swissmetro/plot_b02_weight.py',
    'swissmetro/plot_b04_validation.py',
    'swissmetro/plot_b21a_multiple_models.py',
    'swissmetro/plot_b21c_process_pareto.py',
    'swissmetro/plot_b22a_multiple_models.py',
    'swissmetro/plot_b22c_process_pareto.py',
)

_gallery_patches = ExitStack()


def _fixture(name: str) -> Path:
    path = Path('saved_results') / Path(name).name
    if not path.is_file():
        raise RuntimeError(
            f'Missing JED gallery fixture: {path.resolve()}. '
            'Import the completed results before building the gallery.'
        )
    return path


def _load_estimate(model, yaml_file_name=None):
    from biogeme.results_processing import EstimationResults

    path = _fixture(yaml_file_name or f'{model.model_name}.yaml')
    results = EstimationResults.from_yaml_file(filename=str(path))
    if model.database.is_panel() and not model.use_flatten_database:
        model.use_flatten_database = True
    raw = results.raw_estimation_results
    local_data = Path(model.database.name)
    archived_data = Path(raw.data_name)
    if (
        raw.model_name == model.model_name
        and local_data.is_absolute()
        and archived_data.is_absolute()
        and local_data.name == archived_data.name
    ):
        # Packaged datasets can have different absolute paths on JED and laptops.
        model._validate_loaded_parameter_names(raw.beta_names, str(path))
    else:
        model._validate_loaded_estimation_results(results)
    model.yaml_filename = str(path)
    html = Path('saved_html') / path.with_suffix('.html').name
    if html.is_file():
        model.html_filename = str(html)
    model.change_init_values(results.get_beta_values())
    return results


def _estimate(model, starting_values=None, run_bootstrap=False, yaml_file_name=None):
    return _load_estimate(model, yaml_file_name)


def _estimate_or_load(
    model, yaml_file_name=None, starting_values=None, run_bootstrap=False
):
    return _load_estimate(model, yaml_file_name)


def _catalog_replay(estimate_catalog):
    def load_catalog(model, *args, **kwargs):
        from biogeme.catalog.configuration import Configuration, SelectionTuple
        from biogeme.results_processing import EstimationResults

        # Numbered catalog filenames depend on the order of iteration. Match
        # the configuration recorded in the report to its archived model name.
        archived_names = {}
        for path in Path('saved_results').glob(f'{model.model_name}_*.yaml'):
            results = EstimationResults.from_yaml_file(filename=str(path))
            raw = results.raw_estimation_results
            selections = re.findall(r'<li>([^:]+): (.*?)</li>', raw.user_notes or '')
            if selections:
                configuration = Configuration(
                    SelectionTuple(*item) for item in selections
                )
                archived_names[configuration.get_string_id()] = raw.model_name

        def archived_name(configuration_id):
            if configuration_id not in archived_names:
                raise RuntimeError(
                    f'Missing JED gallery fixture for {model.model_name} '
                    f'configuration {configuration_id}.'
                )
            return archived_names[configuration_id]

        with patch.object(model, 'short_names', archived_name):
            return estimate_catalog(model, *args, **kwargs)

    return load_catalog


def _load_monte_carlo_diagnostic(
    model, estimation_results, output_directory=None, basename=None, resume=True
):
    from biogeme.monte_carlo_diagnostic import (
        MonteCarloDiagnosticResult,
        generate_markdown_report,
    )
    from yaml import safe_load

    stem = f'{basename or model.model_name}_monte_carlo_diagnostic'
    checkpoint = _fixture(f'{stem}.yaml')
    data = safe_load(checkpoint.read_text())
    markdown = Path(output_directory or '.') / f'{stem}.md'
    markdown.write_text(generate_markdown_report(data))
    return MonteCarloDiagnosticResult(data, checkpoint, markdown)


def _require_fixture(*args, **kwargs):
    raise RuntimeError(
        'This estimation has no replayable result for Sphinx. '
        'Import its JED fixture or run the example directly.'
    )


def use_jed_results(gallery_conf, filename, when):
    """Install read-only estimation adapters for this Sphinx example only."""
    import os

    from biogeme.assisted import AssistedSpecification, ParetoPostProcessing
    from biogeme.biogeme import BIOGEME
    from biogeme.latent_variables import HybridChoiceEstimator

    _gallery_patches.close()
    if when == 'after':
        return
    _gallery_patches.enter_context(patch.dict(os.environ, BIOGEME_GALLERY_REPLAY='1'))
    for cls, name, replacement in (
        (BIOGEME, 'estimate', _estimate),
        (BIOGEME, 'estimate_or_load', _estimate_or_load),
        (BIOGEME, 'estimate_catalog', _catalog_replay(BIOGEME.estimate_catalog)),
        (BIOGEME, 'quick_estimate', _load_estimate),
        (BIOGEME, 'check_monte_carlo_stability', _load_monte_carlo_diagnostic),
        (BIOGEME, 'bayesian_estimation', _require_fixture),
        (BIOGEME, 'validate', _require_fixture),
        (HybridChoiceEstimator, 'estimate', _require_fixture),
        (AssistedSpecification, 'run', _require_fixture),
        (ParetoPostProcessing, 'reestimate', _require_fixture),
    ):
        _gallery_patches.enter_context(patch.object(cls, name, replacement))
