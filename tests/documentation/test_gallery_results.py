"""The Sphinx gallery reads JED results without changing direct estimation."""

import os
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from biogeme.biogeme import BIOGEME
from biogeme.latent_variables import HybridChoiceEstimator
from biogeme.results_processing import EstimationResults

EXTENSION = (
    Path(__file__).resolve().parents[2] / 'docs/source/extensions/gallery_results.py'
)


def test_gallery_estimation_reads_archive_and_restores_the_estimator(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    saved_results = Path('saved_results')
    saved_results.mkdir()
    (saved_results / 'model.yaml').write_text('fixture')
    root = Path(Path.cwd().anchor)
    archived_data = root / 'jed' / 'data' / 'optima.dat'
    local_data = root / 'laptop' / 'data' / 'optima.dat'
    stored = Mock(spec=EstimationResults)
    stored.get_beta_values.return_value = {'beta': 2.0}
    stored.raw_estimation_results = SimpleNamespace(
        model_name='model', data_name=str(archived_data), beta_names=['beta']
    )
    load = Mock(return_value=stored)
    monkeypatch.setattr(EstimationResults, 'from_yaml_file', load)
    model = SimpleNamespace(
        model_name='model',
        database=SimpleNamespace(name=str(local_data), is_panel=lambda: True),
        use_flatten_database=False,
        change_init_values=Mock(),
        _validate_loaded_estimation_results=Mock(),
        _validate_loaded_parameter_names=Mock(),
    )

    original_estimate = BIOGEME.estimate
    original_sequential = HybridChoiceEstimator.estimate
    original_replay = os.environ.get('BIOGEME_GALLERY_REPLAY')
    use_results = run_path(str(EXTENSION))['use_jed_results']
    use_results({}, 'plot_example.py', 'before')
    try:
        assert os.environ['BIOGEME_GALLERY_REPLAY'] == '1'
        assert BIOGEME.estimate(model) is stored
        expected_yaml = str(Path('saved_results') / 'model.yaml')
        load.assert_called_once_with(filename=expected_yaml)
        assert model.use_flatten_database
        model.change_init_values.assert_called_once_with({'beta': 2.0})
        model._validate_loaded_parameter_names.assert_called_once_with(
            ['beta'], expected_yaml
        )
        assert model.yaml_filename == expected_yaml
        with pytest.raises(RuntimeError, match='Missing JED gallery fixture'):
            BIOGEME.estimate_or_load(model, yaml_file_name='missing.yaml')
        with pytest.raises(RuntimeError, match='no replayable result'):
            HybridChoiceEstimator.estimate(None)
    finally:
        use_results({}, 'plot_example.py', 'after')

    assert BIOGEME.estimate is original_estimate
    assert HybridChoiceEstimator.estimate is original_sequential
    assert os.environ.get('BIOGEME_GALLERY_REPLAY') == original_replay
