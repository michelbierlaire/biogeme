"""Components shared by FIML and prior-integrated SEQ-x estimation.

The classes in this module associate a
:class:`~biogeme.latent_variables.biogeme_builder.BuiltBiogemeModel` with a
conditional choice likelihood. The resulting object retains the measurement,
choice, and structural components needed to construct either a joint FIML
objective or the two objectives used by prior-integrated SEQ-x.

The module deliberately does not perform estimation. Use
:class:`~biogeme.latent_variables.hybrid_estimation.HybridChoiceEstimator` for
that purpose.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass

from biogeme.exceptions import BiogemeError
from biogeme.expressions import (
    Expression,
    MonteCarlo,
    list_of_free_betas_in_expression,
    list_of_variables_in_expression,
    log,
)

from .biogeme_builder import BuiltBiogemeModel


def _ordered_unique(names: Iterable[str]) -> tuple[str, ...]:
    """Return names in first-occurrence order, without duplicates."""
    return tuple(dict.fromkeys(names))


@dataclass(frozen=True, slots=True)
class BuiltHybridChoiceModel:
    """Live expressions required to estimate a hybrid choice model.

    The latent-variable model remains responsible for the structural and
    measurement components. This object associates that model with the choice
    component and records the parameter blocks used by sequential estimators.
    Instances are normally created with
    :func:`~biogeme.latent_variables.hybrid_choice.build_hybrid_choice_model`.

    :param latent_model: Structural and measurement expressions produced by
        :func:`~biogeme.latent_variables.biogeme_builder.build_biogeme_model`.
    :type latent_model: BuiltBiogemeModel
    :param conditional_choice_likelihood: Probability of the observed choice
        conditional on the latent-variable expressions.
    :type conditional_choice_likelihood: Expression
    :param first_stage_parameters: Names of the free parameters estimated by the
        MIMIC/measurement stage, in deterministic registry order.
    :type first_stage_parameters: tuple[str, ...]
    :param second_stage_parameters: Names of the additional free parameters
        estimated by the choice stage.
    :type second_stage_parameters: tuple[str, ...]
    :param choice_first_stage_parameters: Subset of
        ``first_stage_parameters`` that occurs in the choice expression. These
        parameters are fixed at their first-stage estimates during SEQ-x
        optimization but remain symbolic for Murphy--Topel differentiation.
    :type choice_first_stage_parameters: tuple[str, ...]
    :param choice_parameter_groups: Optional mapping from report section names
        to choice-parameter names. If omitted, all second-stage parameters are
        placed in a ``Choice model`` section.
    :type choice_parameter_groups: dict[str, list[str]] | None
    """

    latent_model: BuiltBiogemeModel
    conditional_choice_likelihood: Expression
    first_stage_parameters: tuple[str, ...]
    second_stage_parameters: tuple[str, ...]
    choice_first_stage_parameters: tuple[str, ...]
    choice_parameter_groups: dict[str, list[str]] | None = None

    @property
    def conditional_joint_likelihood(self) -> Expression:
        """Return the joint likelihood conditional on the latent draws.

        The expression is the product of the conditional measurement likelihood
        and the conditional choice probability. It is integrated over the
        structural latent distribution only when constructing FIML.

        :return: Conditional joint likelihood expression.
        :rtype: Expression
        """
        return (
            self.latent_model.conditional_likelihood
            * self.conditional_choice_likelihood
        )

    @property
    def fiml_log_likelihood(self) -> Expression:
        r"""Return the full-information maximum-likelihood objective.

        For one observation, the objective is

        .. math::

           \log \operatorname{MC}\left(
           \Lambda^I(I\mid x,x^*;\theta_1)
           P(i\mid x,x^*;\theta_2)
           \right),

        where ``MC`` denotes Monte Carlo integration over the structural
        latent-variable draws.

        :return: Logarithm of the integrated joint likelihood.
        :rtype: Expression
        """
        return log(MonteCarlo(self.conditional_joint_likelihood))

    @property
    def first_stage_log_likelihood(self) -> Expression:
        r"""Return the MIMIC objective used by sequential estimators.

        This is the logarithm of the measurement likelihood integrated over the
        structural latent distribution:

        .. math::

           \log \operatorname{MC}\left(
           \Lambda^I(I\mid x,x^*;\theta_1)
           \right).

        :return: Logarithm of the integrated measurement likelihood.
        :rtype: Expression
        """
        return log(self.latent_model.integrated_likelihood)

    @property
    def seqx_second_stage_log_likelihood(self) -> Expression:
        r"""Return the prior-integrated marginal-choice objective used by SEQ-x.

        The expression is

        .. math::

           \log \operatorname{MC}\left(
           P(i\mid x,x^*;\theta_1,\theta_2)
           \right).

        During optimization, the first-stage parameters occurring in this
        expression are fixed at their estimates. This property retains the
        original symbolic expression so that derivatives with respect to those
        parameters remain available for Murphy--Topel inference.

        :return: Logarithm of the prior-integrated choice likelihood.
        :rtype: Expression
        """
        return log(MonteCarlo(self.conditional_choice_likelihood))

    @property
    def posterior_second_stage_log_likelihood(self) -> Expression:
        r"""Return the posterior-integrated conditional-choice objective.

        The expression is the integrated joint likelihood minus the integrated
        measurement likelihood:

        .. math::

           \log \operatorname{MC}\left(
           \Lambda^I(I\mid x,x^*;\theta_1)
           P(i\mid x,x^*;\theta_1,\theta_2)
           \right)
           -
           \log \operatorname{MC}\left(
           \Lambda^I(I\mid x,x^*;\theta_1)
           \right).

        This is the choice probability integrated over the posterior density of
        the latent variables, obtained by Bayes' theorem. During optimization,
        **all** first-stage parameters are fixed at their estimates. The original
        symbolic expression is retained so that derivatives with respect to the
        complete first-stage block remain available for Murphy--Topel inference.

        :return: Logarithm of the posterior-integrated choice likelihood.
        :rtype: Expression
        """
        return self.fiml_log_likelihood - self.first_stage_log_likelihood

    @property
    def first_stage_parameter_groups(self) -> dict[str, list[str]]:
        """Return parameter groups for first-stage reporting.

        :return: A copy of the latent model's report groups.
        :rtype: dict[str, list[str]]
        """
        return {
            group: list(parameters)
            for group, parameters in self.latent_model.parameter_groups.items()
        }

    @property
    def second_stage_parameter_groups(self) -> dict[str, list[str]]:
        """Return parameter groups for second-stage reporting.

        :return: User-supplied choice groups, or a single ``Choice model``
            group containing all second-stage parameters.
        :rtype: dict[str, list[str]]
        """
        if self.choice_parameter_groups is not None:
            return {
                group: list(parameters)
                for group, parameters in self.choice_parameter_groups.items()
            }
        return {'Choice model': list(self.second_stage_parameters)}

    @property
    def fiml_parameter_groups(self) -> dict[str, list[str]]:
        """Return parameter groups for joint FIML reporting.

        :return: Latent-model groups combined with the choice groups.
        :rtype: dict[str, list[str]]
        """
        groups = self.first_stage_parameter_groups
        for group, parameters in self.second_stage_parameter_groups.items():
            groups.setdefault(group, []).extend(parameters)
        return groups


def build_hybrid_choice_model(
    latent_model: BuiltBiogemeModel,
    conditional_choice_likelihood: Expression,
    *,
    second_stage_parameters: Iterable[str] | None = None,
    choice_parameter_groups: dict[str, list[str]] | None = None,
) -> BuiltHybridChoiceModel:
    """Build the expressions shared by FIML and prior-integrated SEQ-x.

    The first-stage block is inferred from the free parameters in the integrated
    measurement likelihood. The second-stage block contains the additional free
    parameters in the choice expression. Fixed normalization parameters and
    fixed choice parameters are excluded from both blocks.

    :param latent_model: Live latent-variable and measurement model.
    :type latent_model: BuiltBiogemeModel
    :param conditional_choice_likelihood: Choice probability conditional on the
        latent-variable expressions.
    :type conditional_choice_likelihood: Expression
    :param second_stage_parameters: Optional explicit ordering of the inferred
        second-stage parameters. When supplied, it must describe exactly the
        inferred set of additional free parameters in the choice expression.
    :type second_stage_parameters: Iterable[str] | None
    :param choice_parameter_groups: Optional groups used for choice-parameter
        reporting.
    :type choice_parameter_groups: dict[str, list[str]] | None
    :return: A hybrid model retaining all components required by FIML and SEQ-x.
    :rtype: BuiltHybridChoiceModel
    :raises BiogemeError: If the model is not a maximum-likelihood latent model,
        if the choice expression is invalid, if no second-stage parameter is
        available, or if an explicit parameter partition is inconsistent.
    :raises UserWarning: If an observed indicator occurs directly in the choice
        expression. In that case, the usual SEQ-x consistency argument does not
        apply without an additional independence condition.

    .. note::
       This function constructs expressions only. It does not estimate a model
       or calculate a covariance matrix. Use
       :class:`~biogeme.latent_variables.hybrid_estimation.HybridChoiceEstimator`
       for estimation and two-stage inference.
    """
    if not isinstance(latent_model, BuiltBiogemeModel):
        raise BiogemeError(
            'latent_model must be a BuiltBiogemeModel, not '
            f'{type(latent_model).__name__}.'
        )
    if not isinstance(conditional_choice_likelihood, Expression):
        raise BiogemeError(
            'conditional_choice_likelihood must be a Biogeme Expression, not '
            f'{type(conditional_choice_likelihood).__name__}.'
        )
    if (
        latent_model.conditional_likelihood is None
        or latent_model.integrated_likelihood is None
    ):
        raise BiogemeError(
            'Hybrid FIML and SEQ-x estimation requires a maximum-likelihood '
            'latent model with integrated measurement likelihood.'
        )

    first_stage_free_names = _ordered_unique(
        beta.name
        for beta in list_of_free_betas_in_expression(latent_model.integrated_likelihood)
    )
    first_stage_free_set = set(first_stage_free_names)

    # Preserve the semantic parameter order supplied by the latent builder.
    first_stage_parameters = tuple(
        name
        for name in latent_model.estimated_parameter_names.values()
        if name in first_stage_free_set
    )
    already_ordered = set(first_stage_parameters)
    first_stage_parameters += tuple(
        name for name in first_stage_free_names if name not in already_ordered
    )

    choice_free_names = _ordered_unique(
        beta.name
        for beta in list_of_free_betas_in_expression(conditional_choice_likelihood)
    )
    first_stage_set = set(first_stage_parameters)
    inferred_second_stage = tuple(
        name for name in choice_free_names if name not in first_stage_set
    )
    if not inferred_second_stage:
        raise BiogemeError(
            'The choice expression contains no free second-stage parameters.'
        )

    if second_stage_parameters is None:
        ordered_second_stage = inferred_second_stage
    else:
        ordered_second_stage = tuple(second_stage_parameters)
        if len(set(ordered_second_stage)) != len(ordered_second_stage) or set(
            ordered_second_stage
        ) != set(inferred_second_stage):
            raise BiogemeError(
                'The explicitly supplied second-stage parameters must contain '
                'each inferred second-stage parameter exactly once. Inferred '
                f'parameters: {inferred_second_stage}.'
            )

    choice_first_stage_parameters = tuple(
        name for name in first_stage_parameters if name in set(choice_free_names)
    )

    indicator_names = set(latent_model.measurement_terms)
    choice_variable_names = {
        variable.name
        for variable in list_of_variables_in_expression(conditional_choice_likelihood)
    }
    indicators_in_choice = sorted(indicator_names & choice_variable_names)
    if indicators_in_choice:
        warnings.warn(
            'Indicators enter the choice probability directly '
            f'({indicators_in_choice}). Prior-integrated SEQ-x is generally '
            'inconsistent in this case unless an additional independence '
            'condition holds. Posterior-integrated SEQ uses a different '
            'conditioning argument and may be appropriate when the full '
            'conditional model is correctly specified.',
            UserWarning,
            stacklevel=2,
        )

    return BuiltHybridChoiceModel(
        latent_model=latent_model,
        conditional_choice_likelihood=conditional_choice_likelihood,
        first_stage_parameters=first_stage_parameters,
        second_stage_parameters=ordered_second_stage,
        choice_first_stage_parameters=choice_first_stage_parameters,
        choice_parameter_groups=choice_parameter_groups,
    )
