r"""Murphy--Topel covariance estimation for two-stage estimators.

For first-stage parameters :math:`\theta_1` and second-stage parameters
:math:`\theta_2`, let :math:`s_{1n}` and :math:`s_{2n}` be the individual
scores, and define the average negative Hessian blocks :math:`A_{11}`,
:math:`A_{22}`, and :math:`A_{21}`. The implementation estimates

.. math::

   \Omega_1 = N^{-1}\sum_n s_{1n}s_{1n}',\qquad
   \Omega_2 = N^{-1}\sum_n s_{2n}s_{2n}',\qquad
   \Gamma = N^{-1}\sum_n s_{2n}s_{1n}'.

With :math:`C=A_{22}^{-1}A_{21}A_{11}^{-1}`, the reported covariance is

.. math::

   \widehat{\operatorname{Var}}(\hat\theta_2)=\frac1N\left[
   A_{22}^{-1}\Omega_2A_{22}^{-1}
   +C\Omega_1C'
   -A_{22}^{-1}\Gamma C'
   -C\Gamma'A_{22}^{-1}
   \right].

The last two terms are essential for SEQ-Prior. The implementation
uses Hessian-based bread matrices and does not require the information
equalities to hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from biogeme.exceptions import BiogemeError


@dataclass(frozen=True, slots=True)
class MurphyTopelResults:
    """Covariance and diagnostics for second-stage parameters.

    :param parameter_names: Names of the second-stage parameters, in covariance
        matrix order.
    :type parameter_names: tuple[str, ...]
    :param covariance: Full Murphy--Topel covariance matrix, including the
        factor :math:`1/N` for the estimator itself.
    :type covariance: numpy.ndarray
    :param naive_covariance: Second-stage-only sandwich covariance, without
        first-stage transmission or cross terms.
    :type naive_covariance: numpy.ndarray
    :param first_stage_correction: Covariance contribution transmitted from the
        first-stage estimation error.
    :type first_stage_correction: numpy.ndarray
    :param cross_term_correction: Sum of the two cross-covariance terms. For
        SEQ-Prior, this contribution can be positive or negative.
    :type cross_term_correction: numpy.ndarray
    :param transmission: Matrix :math:`C=A_{22}^{-1}A_{21}A_{11}^{-1}` mapping
        first-stage score fluctuations into second-stage estimation error.
    :type transmission: numpy.ndarray
    :param number_of_observations: Number of aligned individual observations.
    :type number_of_observations: int
    :param estimator: Name of the two-stage estimator, normally ``'SEQ-x'``, the
        legacy metadata label for SEQ-Prior.
    :type estimator: str
    :param matrices: Component matrices ``a11``, ``a22``, ``a21``, ``omega1``,
        ``omega2``, and ``gamma`` used in the calculation.
    :type matrices: dict[str, numpy.ndarray]
    :param condition_numbers: Condition numbers of the two bread matrices.
    :type condition_numbers: dict[str, float]
    :param warnings: Non-fatal numerical or statistical warnings.
    :type warnings: tuple[str, ...]
    :param is_valid: Whether the covariance can be used for standard-error
        reporting. It is ``False`` if a diagonal entry is negative.
    :type is_valid: bool
    """

    parameter_names: tuple[str, ...]
    covariance: np.ndarray
    naive_covariance: np.ndarray
    first_stage_correction: np.ndarray
    cross_term_correction: np.ndarray
    transmission: np.ndarray
    number_of_observations: int
    estimator: str
    matrices: dict[str, np.ndarray] = field(default_factory=dict)
    condition_numbers: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    is_valid: bool = True


def _scores(name: str, values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise BiogemeError(f'{name} must be a two-dimensional array.')
    if not np.all(np.isfinite(array)):
        raise BiogemeError(f'{name} contains non-finite values.')
    return array


def _hessian(name: str, values: Any, shape: tuple[int, int]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != shape:
        raise BiogemeError(f'{name} has shape {array.shape}; expected {shape}.')
    if not np.all(np.isfinite(array)):
        raise BiogemeError(f'{name} contains non-finite values.')
    return array


def _check_bread(name: str, matrix: np.ndarray) -> float:
    if not np.allclose(matrix, matrix.T, rtol=1e-8, atol=1e-10):
        raise BiogemeError(f'{name} must be symmetric.')
    condition_number = float(np.linalg.cond(matrix))
    if not np.isfinite(condition_number) or condition_number > 1e12:
        raise BiogemeError(
            f'{name} is singular or ill-conditioned '
            f'(condition number: {condition_number}).'
        )
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise BiogemeError(f'{name} must be positive definite.') from error
    return condition_number


def _solve(matrix: np.ndarray, right_hand_side: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(matrix, right_hand_side)
    except np.linalg.LinAlgError as error:
        raise BiogemeError(
            'A singular matrix prevented Murphy-Topel calculation.'
        ) from error


def calculate_murphy_topel_from_scores(
    *,
    first_stage_scores: np.ndarray,
    second_stage_scores: np.ndarray,
    first_stage_hessian: np.ndarray,
    second_stage_hessian_22: np.ndarray,
    second_stage_hessian_21: np.ndarray,
    parameter_names: tuple[str, ...],
    estimator: str = 'SEQ-x',
) -> MurphyTopelResults:
    r"""Calculate the full robust Murphy--Topel covariance from scores.

    Hessians are expected to be **sums over observations**, while score second
    moments are averages. The returned covariance includes the additional
    factor ``1 / N`` for the second-stage estimator itself. Score outer products
    are intentionally uncentered, as appropriate for likelihood scores.

    :param first_stage_scores: Array of first-stage scores with shape
        :math:`N\times p_1`, one row per aligned observation.
    :type first_stage_scores: numpy.ndarray
    :param second_stage_scores: Array of second-stage scores with shape
        :math:`N\times p_2`, in the same row order as ``first_stage_scores``.
    :type second_stage_scores: numpy.ndarray
    :param first_stage_hessian: Summed first-stage Hessian with shape
        :math:`p_1\times p_1`.
    :type first_stage_hessian: numpy.ndarray
    :param second_stage_hessian_22: Summed second-stage Hessian block for
        :math:`\theta_2`, with shape :math:`p_2\times p_2`.
    :type second_stage_hessian_22: numpy.ndarray
    :param second_stage_hessian_21: Summed cross-Hessian block with shape
        :math:`p_2\times p_1`, differentiated first by :math:`\theta_2` and then
        by :math:`\theta_1`.
    :type second_stage_hessian_21: numpy.ndarray
    :param parameter_names: Names of the :math:`p_2` second-stage parameters,
        in covariance order.
    :type parameter_names: tuple[str, ...]
    :param estimator: Label stored in the result, normally ``'SEQ-x'``, the
        legacy metadata label for SEQ-Prior.
    :type estimator: str
    :return: Full covariance, its three components, transmission matrix, and
        numerical diagnostics.
    :rtype: MurphyTopelResults
    :raises BiogemeError: If dimensions or row counts are inconsistent, if
        values are non-finite, or if a bread matrix is singular, ill-conditioned,
        asymmetric, or not positive definite.
    """
    first_scores = _scores('first_stage_scores', first_stage_scores)
    second_scores = _scores('second_stage_scores', second_stage_scores)
    n, p1 = first_scores.shape
    if n == 0:
        raise BiogemeError('Murphy-Topel requires at least one observation.')
    if second_scores.shape[0] != n:
        raise BiogemeError(
            'The two stages must contain scores for the same observations '
            'in the same row order.'
        )
    p2 = second_scores.shape[1]
    names = tuple(parameter_names)
    if len(names) != p2:
        raise BiogemeError(
            f'Expected {p2} second-stage parameter names, got {len(names)}.'
        )

    h11 = _hessian('first_stage_hessian', first_stage_hessian, (p1, p1))
    h22 = _hessian('second_stage_hessian_22', second_stage_hessian_22, (p2, p2))
    h21 = _hessian('second_stage_hessian_21', second_stage_hessian_21, (p2, p1))

    a11 = -h11 / n
    a22 = -h22 / n
    a21 = -h21 / n
    condition_numbers = {
        'a11': _check_bread('A11', a11),
        'a22': _check_bread('A22', a22),
    }

    omega1 = first_scores.T @ first_scores / n
    omega2 = second_scores.T @ second_scores / n
    gamma = second_scores.T @ first_scores / n

    # C = A22^{-1} A21 A11^{-1}, evaluated using solves only.
    linkage = _solve(a22, a21)
    transmission = _solve(a11, linkage.T).T

    naive_left = _solve(a22, omega2)
    naive_asymptotic = _solve(a22, naive_left.T).T
    first_stage_asymptotic = transmission @ omega1 @ transmission.T
    one_cross_term = _solve(a22, gamma) @ transmission.T
    cross_asymptotic = -one_cross_term - one_cross_term.T
    covariance_asymptotic = naive_asymptotic + first_stage_asymptotic + cross_asymptotic
    covariance_asymptotic = 0.5 * (covariance_asymptotic + covariance_asymptotic.T)

    covariance = covariance_asymptotic / n
    naive_covariance = naive_asymptotic / n
    first_stage_correction = first_stage_asymptotic / n
    cross_term_correction = cross_asymptotic / n
    if not np.all(np.isfinite(covariance)):
        raise BiogemeError('The Murphy-Topel covariance contains non-finite values.')

    warnings: list[str] = []
    is_valid = True
    if np.any(np.diag(covariance) < 0):
        is_valid = False
        warnings.append(
            'The Murphy-Topel covariance has negative diagonal entries; '
            'standard errors cannot be reported.'
        )

    return MurphyTopelResults(
        parameter_names=names,
        covariance=covariance,
        naive_covariance=naive_covariance,
        first_stage_correction=first_stage_correction,
        cross_term_correction=cross_term_correction,
        transmission=transmission,
        number_of_observations=n,
        estimator=str(estimator),
        matrices={
            'a11': a11,
            'a22': a22,
            'a21': a21,
            'omega1': omega1,
            'omega2': omega2,
            'gamma': gamma,
        },
        condition_numbers=condition_numbers,
        warnings=tuple(warnings),
        is_valid=is_valid,
    )


def calculate_murphy_topel(
    *,
    first_stage_evaluator,
    second_stage_evaluator,
    first_stage_values: dict[str, float],
    second_stage_values: dict[str, float],
    first_stage_parameters: tuple[str, ...],
    second_stage_parameters: tuple[str, ...],
    choice_first_stage_parameters: tuple[str, ...],
    estimator: str = 'SEQ-x',
) -> MurphyTopelResults:
    r"""Calculate Murphy--Topel covariance using two compiled likelihoods.

    The first-stage evaluator must expose the complete first-stage parameter
    block. The second-stage evaluator must expose both the second-stage block
    and the first-stage parameters occurring in its objective. Parameter names,
    rather than registry positions, determine all block extraction. First-stage
    parameters absent from the second-stage objective receive zero columns in
    the cross-Hessian, while their complete first-stage scores are retained in
    the cross-covariance :math:`\Gamma`.

    Both evaluators must represent the same aligned, independent,
    cross-sectional observations. Observation weights and panel data are
    currently rejected. Monte Carlo evaluators should use the frozen draws from
    the corresponding estimation stages; the high-level
    :class:`~biogeme.latent_variables.hybrid_estimation.HybridChoiceEstimator`
    arranges this automatically.

    :param first_stage_evaluator: Compiled evaluator for the first-stage
        log-likelihood.
    :param second_stage_evaluator: Compiled evaluator for the symbolic
        second-stage log-likelihood, with first-stage parameters available for
        differentiation.
    :param first_stage_values: Estimated values for all first-stage parameters.
    :type first_stage_values: dict[str, float]
    :param second_stage_values: Estimated values for the second-stage
        parameters.
    :type second_stage_values: dict[str, float]
    :param first_stage_parameters: Complete ordered first-stage parameter block.
    :type first_stage_parameters: tuple[str, ...]
    :param second_stage_parameters: Ordered second-stage parameter block, used
        as the covariance order.
    :type second_stage_parameters: tuple[str, ...]
    :param choice_first_stage_parameters: First-stage parameters occurring in
        the second-stage objective.
    :type choice_first_stage_parameters: tuple[str, ...]
    :param estimator: Label stored in the result, normally ``'SEQ-x'``, the
        legacy metadata label for SEQ-Prior.
    :type estimator: str
    :return: Full covariance and diagnostics for the second-stage parameters.
    :rtype: MurphyTopelResults
    :raises BiogemeError: If parameter blocks or values are missing, if the
        samples are incompatible, if weights or panel data are supplied, or if
        derivatives cannot be calculated.
    """
    # Imported lazily to avoid a results_processing/database import cycle.
    from biogeme.model_elements import FlatPanelAdapter

    for evaluator, stage in (
        (first_stage_evaluator, 'first'),
        (second_stage_evaluator, 'second'),
    ):
        if evaluator.model_elements.weight is not None:
            raise BiogemeError(
                f'Observation weights are not supported for Murphy-Topel '
                f'({stage}-stage evaluator).'
            )
        if evaluator.model_elements.database.is_panel() or isinstance(
            evaluator.model_elements._adapter, FlatPanelAdapter
        ):
            raise BiogemeError('Panel data are not supported for Murphy-Topel yet.')

    first_names = tuple(first_stage_parameters)
    second_names = tuple(second_stage_parameters)
    choice_first_names = tuple(choice_first_stage_parameters)
    if set(first_names) & set(second_names):
        raise BiogemeError('The first- and second-stage parameter blocks overlap.')

    first_free = list(first_stage_evaluator.free_betas_names)
    second_free = list(second_stage_evaluator.free_betas_names)
    if set(first_free) != set(first_names):
        raise BiogemeError(
            'first_stage_parameters must match the free parameters of the '
            'first-stage evaluator.'
        )
    required_second = set(second_names) | set(choice_first_names)
    if not required_second <= set(second_free):
        missing = sorted(required_second - set(second_free))
        raise BiogemeError(
            f'The second-stage evaluator is missing parameters: {missing}.'
        )

    try:
        first_values = {name: first_stage_values[name] for name in first_free}
    except KeyError as error:
        raise BiogemeError(
            f'Missing first-stage parameter value: {error.args[0]}.'
        ) from error

    second_values: dict[str, float] = {}
    for name in second_free:
        if name in second_stage_values:
            second_values[name] = second_stage_values[name]
        elif name in first_stage_values:
            second_values[name] = first_stage_values[name]
        else:
            raise BiogemeError(f'Missing second-stage parameter value: {name}.')

    # Expression nodes are mutable and may be shared between stages. Refresh
    # registry IDs immediately before each evaluation in case another stage has
    # assigned a different ID to the same Beta, Variable, or Draws object.
    first_stage_evaluator.model_elements.expressions_registry.broadcast()
    first_scores_raw = first_stage_evaluator.evaluate_individual_gradients(first_values)
    second_stage_evaluator.model_elements.expressions_registry.broadcast()
    second_scores_raw = second_stage_evaluator.evaluate_individual_gradients(
        second_values
    )
    first_indices = [first_free.index(name) for name in first_names]
    second_indices = [second_free.index(name) for name in second_names]
    first_scores = first_scores_raw[:, first_indices]
    second_scores = second_scores_raw[:, second_indices]

    first_stage_evaluator.model_elements.expressions_registry.broadcast()
    first_output = first_stage_evaluator.evaluate_hessian(first_values)
    second_stage_evaluator.model_elements.expressions_registry.broadcast()
    second_output = second_stage_evaluator.evaluate_hessian(second_values)
    first_hessian = np.asarray(first_output.hessian)[
        np.ix_(first_indices, first_indices)
    ]
    second_hessian = np.asarray(second_output.hessian)
    hessian_22 = second_hessian[np.ix_(second_indices, second_indices)]

    choice_indices = [second_free.index(name) for name in choice_first_names]
    hessian_21 = np.zeros((len(second_names), len(first_names)))
    if choice_first_names:
        hessian_21_subset = second_hessian[np.ix_(second_indices, choice_indices)]
        for subset_index, name in enumerate(choice_first_names):
            full_index = first_names.index(name)
            hessian_21[:, full_index] = hessian_21_subset[:, subset_index]

    return calculate_murphy_topel_from_scores(
        first_stage_scores=first_scores,
        second_stage_scores=second_scores,
        first_stage_hessian=first_hessian,
        second_stage_hessian_22=hessian_22,
        second_stage_hessian_21=hessian_21,
        parameter_names=second_names,
        estimator=estimator,
    )
