"""Results produced by a two-stage estimation procedure.

The result container deliberately preserves the two estimation stages and their
separate likelihood-based statistics. It does not present their sum as a joint
FIML log-likelihood or manufacture comparable AIC/BIC values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .estimation_results import EstimationResults


@dataclass(frozen=True, slots=True)
class TwoStageEstimationResults:
    """Container keeping the two estimation stages statistically distinct.

    :param first_stage: Results from the first-stage MIMIC/measurement
        likelihood maximization.
    :type first_stage: EstimationResults
    :param second_stage: Results from the second-stage marginal-choice
        likelihood maximization. Its raw results contain the Murphy--Topel
        covariance when that calculation was requested.
    :type second_stage: EstimationResults
    :param estimator: Estimator identifier, normally
        :attr:`~biogeme.latent_variables.hybrid_estimation.HybridEstimator.SEQ_X`.
    :param murphy_topel: Full covariance and diagnostics, or ``None`` when only
        point estimation was requested.
    :type murphy_topel: MurphyTopelResults | None
    :param metadata: Additional model and workflow metadata, such as the model
        name and whether the first stage was estimated or loaded. Stage-specific
        log-likelihoods are intentionally not combined.
    :type metadata: dict[str, Any]
    """

    first_stage: EstimationResults
    second_stage: EstimationResults
    estimator: object
    murphy_topel: object | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def short_summary(self) -> str:
        """Return a compact summary without combining stage likelihoods.

        :return: Human-readable summary identifying the estimator and both
            stages, with an explicit warning that their likelihood-based
            statistics are not combined.
        :rtype: str
        """
        return (
            f'Estimator: {self.estimator}\n'
            f'First stage: {self.first_stage.model_name}\n'
            f'Second stage: {self.second_stage.model_name}\n'
            'The two stages maximize different likelihoods; their '
            'log-likelihood-based statistics are not combined.'
        )
