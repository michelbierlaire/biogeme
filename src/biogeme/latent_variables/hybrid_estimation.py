"""Estimation workflows for hybrid choice models.

The high-level coordinator in this module uses one
:class:`~biogeme.latent_variables.hybrid_choice.BuiltHybridChoiceModel` to
perform joint FIML, SEQ-Prior, or SEQ-Post
estimation. Sequential estimation can reuse saved first-stage results. It also
calculates the full Murphy--Topel covariance, including cross terms, and
attaches it to the second-stage results.
"""

from __future__ import annotations

import copy
import logging
import math
from contextlib import chdir, contextmanager
from enum import Enum
from pathlib import Path

import numpy as np

from biogeme.biogeme import BIOGEME
from biogeme.database import Database
from biogeme.exceptions import BiogemeError
from biogeme.expressions import (
    ParameterOverrides,
    Variable,
    apply_parameter_overrides,
)
from biogeme.jax_calculator import CompiledFormulaEvaluator
from biogeme.model_elements import ModelElements, RegularAdapter
from biogeme.results_processing import (
    EstimateVarianceCovariance,
    EstimationResults,
    generate_html_file,
)
from biogeme.results_processing.murphy_topel import calculate_murphy_topel
from biogeme.results_processing.two_stage_results import TwoStageEstimationResults
from biogeme.second_derivatives import SecondDerivativesMode

from .hybrid_choice import BuiltHybridChoiceModel

logger = logging.getLogger(__name__)

_MIMIC_CACHE_COLUMN = '__biogeme_cached_mimic_log_likelihood'


class HybridEstimator(str, Enum):
    """Estimation strategies available for a hybrid choice model.

    ``FIML`` estimates all parameters jointly using the full hybrid likelihood.
    ``SEQ_X`` first estimates the MIMIC parameters and then estimates the choice
    parameters using the prior-integrated marginal-choice likelihood.
    ``SEQ_POSTERIOR`` uses the posterior-integrated conditional-choice
    likelihood instead.
    """

    FIML = 'fiml'
    SEQ_X = 'seq_x'
    SEQ_POSTERIOR = 'seq_posterior'

    def __str__(self) -> str:
        # Preserve the legacy labels stored in serialized estimation metadata.
        if self is HybridEstimator.FIML:
            return 'FIML'
        if self is HybridEstimator.SEQ_X:
            return 'SEQ-x'
        return 'SEQ-posterior'


class HybridChoiceEstimator:
    """Coordinate FIML and sequential hybrid-choice estimation.

    The coordinator owns the database and the Biogeme configuration, so both
    stages use aligned observations and compatible settings. Sequential
    second-stage optimization uses fixed first-stage estimates. SEQ-Post
    caches the fixed per-observation MIMIC contributions during optimization,
    while a separate symbolic differentiation view retains the parameters
    required by the full Murphy--Topel formula. Frozen draw managers from
    estimated stages are reused for post-estimation derivatives. When
    first-stage results are loaded, the first-stage evaluator and draws are
    reconstructed without repeating its optimization.

    Use :meth:`estimate` to select the estimator. Panel-data sequential
    estimation and a production two-stage bootstrap are not currently supported.
    """

    def __init__(
        self,
        model: BuiltHybridChoiceModel,
        database: Database,
        *,
        model_name: str = 'hybrid_choice',
        output_directory: str | Path | None = None,
        **biogeme_kwargs,
    ) -> None:
        """Initialize the hybrid estimation coordinator.

        :param model: Hybrid model containing the latent and choice components.
        :type model: BuiltHybridChoiceModel
        :param database: Database used for both estimation stages and for all
            post-estimation derivative calculations.
        :type database: Database
        :param model_name: Prefix used for the generated model names. The
            suffixes ``_fiml``, ``_mimic``, ``_seqx``, and ``_seqp`` are added
            as appropriate.
        :type model_name: str
        :param output_directory: Optional directory in which estimation YAML,
            HTML, and related output files are written. It is created if needed.
            If omitted, outputs are written in the current working directory.
        :type output_directory: str | Path | None
        :param biogeme_kwargs: Configuration forwarded to each
            :class:`~biogeme.biogeme.BIOGEME` instance, such as
            ``number_of_draws``, ``seed``, ``numerically_safe``, or Hessian
            settings. The completed Biogeme configuration is also used for
            differentiation, including configuration supplied through a
            ``Parameters`` object.
        :raises BiogemeError: If ``model`` or ``database`` has an invalid type.
        """
        if not isinstance(model, BuiltHybridChoiceModel):
            raise BiogemeError(
                f'model must be a BuiltHybridChoiceModel, not {type(model).__name__}.'
            )
        if not isinstance(database, Database):
            raise BiogemeError(
                f'database must be a Biogeme Database, not {type(database).__name__}.'
            )
        self.model = model
        self.database = database
        self.model_name = model_name
        self.output_directory = (
            None if output_directory is None else Path(output_directory).resolve()
        )
        self.biogeme_kwargs = dict(biogeme_kwargs)

    @contextmanager
    def _output_context(self):
        """Run estimation in the configured output directory, if any."""
        if self.output_directory is None:
            yield
        else:
            self.output_directory.mkdir(parents=True, exist_ok=True)
            with chdir(self.output_directory):
                yield

    def _make_biogeme(
        self,
        formulas,
        *,
        suffix: str,
        parameter_groups: dict[str, list[str]],
        database: Database | None = None,
    ) -> BIOGEME:
        """Create one configured Biogeme estimation object.

        :param formulas: Log-likelihood expression for the selected stage.
        :param suffix: Suffix appended to the coordinator's model name.
        :param parameter_groups: Groups used in generated reports.
        :param database: Optional private database used for the selected stage.
        :return: Configured Biogeme object.
        :rtype: BIOGEME
        """
        estimation_database = self.database if database is None else database
        biogeme = BIOGEME(
            estimation_database,
            formulas,
            group_of_parameters=parameter_groups,
            **self.biogeme_kwargs,
        )
        biogeme.model_name = f'{self.model_name}_{suffix}'
        return biogeme

    def _posterior_second_stage_database(self) -> Database:
        """Create a private database containing a placeholder MIMIC cache."""
        if self.database.column_exists(_MIMIC_CACHE_COLUMN):
            raise BiogemeError(
                f'The database column {_MIMIC_CACHE_COLUMN!r} is reserved for '
                'posterior sequential estimation.'
            )
        database = Database(
            self.database.name,
            self.database.dataframe.copy(),
            use_jit=self.database.use_jit,
        )
        database.number_of_excluded_data = self.database.number_of_excluded_data
        database.add_column(
            _MIMIC_CACHE_COLUMN,
            np.zeros(database.num_rows()),
        )
        return database

    def _cache_mimic_contributions(
        self,
        *,
        second_biogeme: BIOGEME,
        second_database: Database,
        first_stage_values: dict[str, float],
    ) -> None:
        """Evaluate the fixed MIMIC contributions once using second-stage draws.

        This method must be called before the second-stage function evaluator is
        created, because that evaluator captures the database array on creation.
        """
        cache_evaluator = self._differentiation_evaluator(
            self.model.first_stage_log_likelihood,
            second_biogeme,
        )
        cached_values = cache_evaluator.evaluate_individual(first_stage_values)
        expected_shape = (second_database.num_rows(),)
        if cached_values.shape != expected_shape:
            raise BiogemeError(
                'The cached MIMIC contributions have an incompatible shape: '
                f'{cached_values.shape}, expected {expected_shape}.'
            )
        if not np.all(np.isfinite(cached_values)):
            raise BiogemeError(
                'The cached MIMIC contributions contain non-finite values.'
            )
        second_database.dataframe[_MIMIC_CACHE_COLUMN] = cached_values

    @staticmethod
    def _prepare_first_stage_results(
        first_stage_results: EstimationResults | str | Path | None,
    ) -> EstimationResults | Path | None:
        """Validate the input type and resolve a YAML path before changing directory."""
        if first_stage_results is None or isinstance(
            first_stage_results, EstimationResults
        ):
            return first_stage_results
        if isinstance(first_stage_results, (str, Path)):
            return Path(first_stage_results).expanduser().resolve()
        raise BiogemeError(
            'first_stage_results must be an EstimationResults object or a YAML '
            f'filename, not {type(first_stage_results).__name__}.'
        )

    def estimate(
        self,
        estimator: HybridEstimator | str = HybridEstimator.FIML,
        *,
        run_bootstrap: bool = False,
        calculate_murphy_topel: bool = True,
        first_stage_results: EstimationResults | str | Path | None = None,
    ) -> EstimationResults | TwoStageEstimationResults:
        """Estimate the hybrid model using the selected strategy.

        FIML returns an ordinary one-stage result. SEQ-Prior and SEQ-Post return
        a :class:`~biogeme.results_processing.two_stage_results.TwoStageEstimationResults`
        containing the MIMIC result, the choice result, and, by default, the full
        Murphy--Topel covariance. The covariance is attached to the second-stage
        result and is therefore used automatically by standard reporting
        functions.

        :param estimator: Estimation strategy: :attr:`HybridEstimator.FIML`,
            :attr:`HybridEstimator.SEQ_X`, or
            :attr:`HybridEstimator.SEQ_POSTERIOR`. The string values ``'fiml'``,
            ``'seq_x'``, and ``'seq_posterior'`` are also accepted.
        :type estimator: HybridEstimator | str
        :param run_bootstrap: If ``True``, request bootstrap estimation for
            FIML. Sequential estimation rejects this option because a valid two-stage bootstrap
            must repeat both stages and is not implemented yet.
        :type run_bootstrap: bool
        :param calculate_murphy_topel: If ``True`` for sequential estimation,
            calculate the full Hessian-based Murphy--Topel covariance, including
            cross terms. Both analytical and finite-difference Hessians are
            supported. Set to ``False`` when only point estimates are required or
            when ``calculating_second_derivatives='never'``.
        :type calculate_murphy_topel: bool
        :param first_stage_results: Existing first-stage results to reuse for
            SEQ-Prior or SEQ-Post. This can be an :class:`EstimationResults`
            object or the name of a YAML file. First-stage optimization is
            skipped, while derivatives required by Murphy--Topel are recalculated.
            A relative filename is resolved before entering ``output_directory``.
        :type first_stage_results: EstimationResults | str | Path | None
        :return: FIML estimation results, or a two-stage result container for
            sequential estimation.
        :rtype: EstimationResults | TwoStageEstimationResults
        :raises BiogemeError: If a stage fails to converge, if a two-stage bootstrap
            is requested, if panel data are supplied for sequential estimation, if Murphy--Topel
            inference is requested with second derivatives disabled, or if the
            covariance calculation or output persistence fails.
        :raises ValueError: If ``estimator`` is not a recognized strategy.
        """
        selected = HybridEstimator(estimator)
        if selected is HybridEstimator.FIML and first_stage_results is not None:
            raise BiogemeError(
                'first_stage_results can only be used with sequential estimators.'
            )
        prepared_first_stage = self._prepare_first_stage_results(first_stage_results)

        with self._output_context():
            if selected is HybridEstimator.FIML:
                biogeme = self._make_biogeme(
                    self.model.fiml_log_likelihood,
                    suffix='fiml',
                    parameter_groups=self.model.fiml_parameter_groups,
                )
                return biogeme.estimate(run_bootstrap=run_bootstrap)

            if self.database.is_panel():
                raise BiogemeError(
                    'Panel data are not supported for sequential estimation yet.'
                )
            if run_bootstrap:
                raise BiogemeError(
                    'A valid two-stage bootstrap must repeat both stages on each '
                    'resample. Second-stage-only bootstrap is not supported.'
                )
            if selected is HybridEstimator.SEQ_X:
                return self._estimate_seqx(
                    with_murphy_topel=calculate_murphy_topel,
                    first_stage_results=prepared_first_stage,
                )
            return self._estimate_seq_posterior(
                with_murphy_topel=calculate_murphy_topel,
                first_stage_results=prepared_first_stage,
            )

    def _estimate_seqx(
        self,
        *,
        with_murphy_topel: bool,
        first_stage_results: EstimationResults | Path | None,
    ) -> TwoStageEstimationResults:
        """Run the MIMIC and prior-integrated choice stages."""
        return self._estimate_two_stage(
            second_stage_log_likelihood=self.model.seqx_second_stage_log_likelihood,
            suffix='seqx',
            estimator=HybridEstimator.SEQ_X,
            first_stage_parameters_to_fix=self.model.choice_first_stage_parameters,
            with_murphy_topel=with_murphy_topel,
            first_stage_results=first_stage_results,
        )

    def _estimate_seq_posterior(
        self,
        *,
        with_murphy_topel: bool,
        first_stage_results: EstimationResults | Path | None,
    ) -> TwoStageEstimationResults:
        """Run the MIMIC and posterior-integrated choice stages."""
        return self._estimate_two_stage(
            second_stage_log_likelihood=(
                self.model.posterior_second_stage_log_likelihood
            ),
            suffix='seqp',
            estimator=HybridEstimator.SEQ_POSTERIOR,
            first_stage_parameters_to_fix=self.model.first_stage_parameters,
            with_murphy_topel=with_murphy_topel,
            first_stage_results=first_stage_results,
        )

    def _validate_loaded_first_stage(
        self,
        first_stage: EstimationResults,
        first_biogeme: BIOGEME,
    ) -> None:
        """Check metadata needed to reuse a first-stage result safely."""
        raw = first_stage.raw_estimation_results
        if not first_stage.algorithm_has_converged:
            raise BiogemeError('The loaded first-stage results did not converge.')
        if not raw.optimization_complete:
            raise BiogemeError('The loaded first-stage optimization is incomplete.')

        model_elements = first_biogeme.model_elements
        if raw.data_name != model_elements.database.name:
            raise BiogemeError(
                'Data name mismatch: the current database is '
                f'"{model_elements.database.name}", but the loaded first-stage '
                f'results correspond to "{raw.data_name}".'
            )
        if raw.sample_size != model_elements.sample_size:
            raise BiogemeError(
                'Sample size mismatch: the current first stage uses '
                f'{model_elements.sample_size}, but the loaded results use '
                f'{raw.sample_size}.'
            )
        if raw.number_of_observations != model_elements.number_of_observations:
            raise BiogemeError(
                'Number of observations mismatch: the current first stage uses '
                f'{model_elements.number_of_observations}, but the loaded results '
                f'use {raw.number_of_observations}.'
            )

        registry = model_elements.expressions_registry
        current_monte_carlo = registry.requires_draws
        if bool(raw.monte_carlo) != current_monte_carlo:
            raise BiogemeError(
                'Monte Carlo status mismatch between the current first stage and '
                'the loaded results.'
            )
        if current_monte_carlo:
            current_number_of_draws = int(model_elements.number_of_draws or 0)
            if raw.number_of_draws != current_number_of_draws:
                raise BiogemeError(
                    'Number of draws mismatch: the current first stage uses '
                    f'{current_number_of_draws}, but the loaded results use '
                    f'{raw.number_of_draws}.'
                )
            current_draw_types = registry.draw_types()
            if dict(raw.types_of_draws or {}) != dict(current_draw_types):
                raise BiogemeError(
                    'Draw types mismatch: the current first stage uses '
                    f'{current_draw_types}, but the loaded results use '
                    f'{raw.types_of_draws}.'
                )
            current_seed = int(first_biogeme.seed)
            if raw.seed is not None and raw.seed != current_seed:
                logger.warning(
                    'The loaded first-stage results used seed %s, while the '
                    'current configuration uses seed %s. First-stage derivatives '
                    'will use newly generated draws, so exact reproduction of '
                    'the original simulated likelihood is not guaranteed.',
                    raw.seed,
                    current_seed,
                )

    def _estimate_two_stage(
        self,
        *,
        second_stage_log_likelihood,
        suffix: str,
        estimator: HybridEstimator,
        first_stage_parameters_to_fix: tuple[str, ...],
        with_murphy_topel: bool,
        first_stage_results: EstimationResults | Path | None,
    ) -> TwoStageEstimationResults:
        """Run the MIMIC stage and one sequential choice stage.

        :param second_stage_log_likelihood: Symbolic objective for the choice
            stage, before first-stage parameters are fixed.
        :param suffix: Suffix appended to the second-stage model name.
        :type suffix: str
        :param estimator: Sequential estimator identifier used in results and
            Murphy--Topel metadata.
        :type estimator: HybridEstimator
        :param first_stage_parameters_to_fix: Complete parameter block fixed in
            the second-stage formula and retained for differentiation.
        :type first_stage_parameters_to_fix: tuple[str, ...]
        :param with_murphy_topel: Whether to calculate and attach the full
            two-stage covariance after both optimizations have converged.
        :type with_murphy_topel: bool
        :return: Results from both stages and optional covariance diagnostics.
        :rtype: TwoStageEstimationResults
        :raises BiogemeError: If a stage fails to converge, if required
            first-stage values are unavailable, or if Murphy--Topel inference
            cannot be calculated.
        """
        first_biogeme = self._make_biogeme(
            self.model.first_stage_log_likelihood,
            suffix='mimic',
            parameter_groups=self.model.first_stage_parameter_groups,
        )
        if (
            with_murphy_topel
            and first_biogeme.second_derivatives_mode == SecondDerivativesMode.NEVER
        ):
            raise BiogemeError(
                'Murphy-Topel covariance for sequential estimation requires '
                'second derivatives. '
                'Set calculating_second_derivatives to "analytical" or '
                '"finite_differences", or use calculate_murphy_topel=False.'
            )
        first_stage_results_file = None
        if first_stage_results is None:
            first_stage_source = 'estimated'
            first_stage = first_biogeme.estimate()
            if not first_stage.algorithm_has_converged:
                raise BiogemeError(
                    'The first stage of sequential estimation did not converge.'
                )
        else:
            first_stage_source = 'loaded'
            if isinstance(first_stage_results, Path):
                first_stage_results_file = str(first_stage_results)
                first_stage = EstimationResults.from_yaml_file(
                    filename=first_stage_results_file
                )
            else:
                first_stage = first_stage_results
            self._validate_loaded_first_stage(first_stage, first_biogeme)

        first_stage_values = first_stage.get_beta_values()
        required_parameters = (
            self.model.first_stage_parameters
            if with_murphy_topel
            else first_stage_parameters_to_fix
        )
        missing_values = [
            name for name in required_parameters if name not in first_stage_values
        ]
        if missing_values:
            raise BiogemeError(
                'The first-stage results do not contain values for parameters '
                f'required by the sequential estimator: {missing_values}.'
            )
        non_finite_values = [
            name
            for name in required_parameters
            if not math.isfinite(first_stage_values[name])
        ]
        if non_finite_values:
            raise BiogemeError(
                'The first-stage results contain non-finite values for parameters '
                f'required by the sequential estimator: {non_finite_values}.'
            )

        overrides = ParameterOverrides()
        for name in first_stage_parameters_to_fix:
            overrides.set(name, first_stage_values[name])

        second_stage_database = self.database
        optimization_log_likelihood = second_stage_log_likelihood
        if estimator is HybridEstimator.SEQ_POSTERIOR:
            second_stage_database = self._posterior_second_stage_database()
            optimization_log_likelihood = self.model.fiml_log_likelihood - Variable(
                _MIMIC_CACHE_COLUMN
            )
        second_stage_formula = apply_parameter_overrides(
            optimization_log_likelihood, overrides
        )

        if first_stage_results is not None and with_murphy_topel:
            # Match the fresh-estimation draw ordering. The second BIOGEME
            # constructor resets a configured seed, so initialize the loaded
            # first stage's draws before constructing it. Otherwise the first
            # stage would lazily generate different draws after stage two.
            _ = first_biogeme.model_elements.draws_management

        second_biogeme = self._make_biogeme(
            second_stage_formula,
            suffix=suffix,
            parameter_groups=self.model.second_stage_parameter_groups,
            database=second_stage_database,
        )
        if estimator is HybridEstimator.SEQ_POSTERIOR:
            self._cache_mimic_contributions(
                second_biogeme=second_biogeme,
                second_database=second_stage_database,
                first_stage_values=first_stage_values,
            )
        second_stage = second_biogeme.estimate()
        if not second_stage.algorithm_has_converged:
            raise BiogemeError(
                'The second stage of sequential estimation did not converge.'
            )

        sequential_metadata = {
            'estimator': str(estimator),
            'first_stage_source': first_stage_source,
        }
        if isinstance(first_stage.model_name, str):
            sequential_metadata['first_stage_model_name'] = first_stage.model_name
        if first_stage_results_file is not None:
            sequential_metadata['first_stage_results_file'] = first_stage_results_file
        raw_second_stage = second_stage.raw_estimation_results
        raw_second_stage.sequential_metadata = dict(sequential_metadata)

        murphy_topel = None
        if with_murphy_topel:
            first_evaluator = self._differentiation_evaluator(
                self.model.first_stage_log_likelihood, first_biogeme
            )
            second_evaluator = self._differentiation_evaluator(
                second_stage_log_likelihood, second_biogeme
            )
            second_stage_parameter_names = tuple(second_stage.beta_names)
            murphy_topel = calculate_murphy_topel(
                first_stage_evaluator=first_evaluator,
                second_stage_evaluator=second_evaluator,
                first_stage_values=first_stage_values,
                second_stage_values=second_stage.get_beta_values(),
                first_stage_parameters=self.model.first_stage_parameters,
                second_stage_parameters=second_stage_parameter_names,
                choice_first_stage_parameters=(first_stage_parameters_to_fix),
                estimator=str(estimator),
            )
            if not murphy_topel.is_valid:
                raise BiogemeError(
                    'Murphy-Topel covariance calculation failed: '
                    + ' '.join(murphy_topel.warnings)
                )
            if murphy_topel.parameter_names != second_stage_parameter_names:
                raise BiogemeError(
                    'Murphy-Topel parameter ordering is incompatible with the '
                    'second-stage estimation results.'
                )
            raw_second_stage.murphy_topel = murphy_topel.covariance.tolist()
            raw_second_stage.murphy_topel_naive_covariance = (
                murphy_topel.naive_covariance.tolist()
            )
            raw_second_stage.murphy_topel_first_stage_correction = (
                murphy_topel.first_stage_correction.tolist()
            )
            raw_second_stage.murphy_topel_cross_term_correction = (
                murphy_topel.cross_term_correction.tolist()
            )
            raw_second_stage.murphy_topel_metadata = {
                'estimator': murphy_topel.estimator,
                'cross_terms': True,
                'number_of_observations': murphy_topel.number_of_observations,
                'condition_numbers': dict(murphy_topel.condition_numbers),
                'warnings': list(murphy_topel.warnings),
            }
            # Record Murphy-Topel as reporting provenance before the YAML dump.
            second_stage.select_variance_covariance_type(
                EstimateVarianceCovariance.MURPHY_TOPEL
            )
            if second_biogeme.generate_html:
                generate_html_file(
                    estimation_results=second_stage,
                    filename=second_biogeme.html_filename,
                    overwrite=True,
                    variance_covariance_type=(EstimateVarianceCovariance.MURPHY_TOPEL),
                    group_of_parameters=second_biogeme.group_of_parameters,
                )

        # BIOGEME writes its standard outputs before returning from estimate().
        # Rewrite YAML after attaching sequential provenance and, when requested,
        # the corrected covariance, so persisted and in-memory results agree.
        if second_biogeme.yaml_filename is not None:
            second_stage.dump_yaml_file(filename=second_biogeme.yaml_filename)

        metadata = {'model_name': self.model_name, **sequential_metadata}
        return TwoStageEstimationResults(
            first_stage=first_stage,
            second_stage=second_stage,
            estimator=estimator,
            murphy_topel=murphy_topel,
            metadata=metadata,
        )

    def _differentiation_evaluator(
        self, expression, biogeme: BIOGEME
    ) -> CompiledFormulaEvaluator:
        """Compile an independent expression using the estimation's frozen draws.

        A deep copy prevents registry changes in one stage from mutating another
        stage's expression nodes. The supplied Biogeme object's draw manager is
        reused. After estimation it is already populated; after loading results
        it is populated lazily from the current configuration without optimizing
        the first stage.

        :param expression: Symbolic log-likelihood to compile.
        :param biogeme: Configured estimation object whose draw manager and
            numerical configuration are reused.
        :return: Evaluator using the same second-derivative mode as the
            completed estimation object. Murphy--Topel supports analytical and
            finite-difference Hessians; disabled second derivatives are rejected
            before either estimation stage starts.
        :rtype: CompiledFormulaEvaluator
        """
        draws_management = biogeme.model_elements.draws_management
        model_elements = ModelElements.from_expression_and_weight(
            log_like=copy.deepcopy(expression),
            weight=None,
            adapter=RegularAdapter(database=self.database),
            draws_management=draws_management,
            use_jit=self.database.use_jit,
        )
        return CompiledFormulaEvaluator(
            model_elements=model_elements,
            second_derivatives_mode=biogeme.second_derivatives_mode,
            numerically_safe=biogeme.numerically_safe,
            analytical_hessian_mode=biogeme.analytical_hessian_mode,
            hessian_parameter_block_size=biogeme.hessian_parameter_block_size,
            hessian_observation_batch_size=biogeme.hessian_observation_batch_size,
        )
