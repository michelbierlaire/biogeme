from __future__ import annotations

from unittest.mock import MagicMock

from biogeme.latent_variables.hybrid_estimation import HybridEstimator
from biogeme.results_processing.two_stage_results import TwoStageEstimationResults


def test_two_stage_summary_keeps_stage_statistics_separate():
    first = MagicMock()
    first.model_name = 'example_mimic'
    second = MagicMock()
    second.model_name = 'example_seqx'
    results = TwoStageEstimationResults(
        first_stage=first,
        second_stage=second,
        estimator=HybridEstimator.SEQ_X,
    )

    summary = results.short_summary()

    assert 'SEQ-x' in summary
    assert 'example_mimic' in summary
    assert 'example_seqx' in summary
    assert 'not combined' in summary
    assert 'AIC' not in summary
    assert 'BIC' not in summary
