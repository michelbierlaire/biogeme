"""
Implementation of the main Biogeme class

:author: Michel Bierlaire
:date: Tue Mar 26 16:45:15 2019

It combines the database and the model specification.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import warnings
from datetime import datetime
from pathlib import Path

import arviz as az
import jax
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from tqdm import tqdm

from biogeme.bayesian_estimation import (
    BayesianResults,
    BayesianResultsSummary,
    RawBayesianResults,
    run_sampling,
)
from biogeme.bayesian_estimation import (
    generate_html_file_from_results as generate_bayesian_html_file_from_results,
)
from biogeme.bayesian_estimation.bayesian_results import CHOICE_LABEL
from biogeme.bayesian_estimation.sampling_strategy import make_sampling_config
from biogeme.biogeme_logging import suppress_logs
from biogeme.catalog import (
    CentralController,
    Configuration,
    SelectedConfigurationsIterator,
)
from biogeme.constants import LOG_LIKE, WEIGHT
from biogeme.database import ContiguousPanelMap, Database, build_contiguous_panel_map
from biogeme.default_parameters import ParameterValue
from biogeme.deprecated import deprecated_parameters
from biogeme.dict_of_formulas import (
    check_validity,
    get_expression,
    insert_valid_keyword,
)
from biogeme.draws import RandomNumberGeneratorTuple
from biogeme.exceptions import BiogemeError, ValueOutOfRange
from biogeme.expressions import (
    Dimension,
    Expression,
    ExpressionOrNumeric,
    MultipleSum,
    log,
)
from biogeme.expressions.prepare_for_panel import prepare_for_panel
from biogeme.expressions.set_panel_id import set_panel_id
from biogeme.filenames import get_new_file_name
from biogeme.function_output import (
    FunctionOutput,
)
from biogeme.jax_calculator import (
    CallableExpression,
    CompiledFormulaEvaluator,
    MultiRowEvaluator,
    evaluate_simple_expression,
    function_from_compiled_formula,
)
from biogeme.likelihood import AlgorithmResults, model_estimation
from biogeme.likelihood.bootstrap import bootstrap
from biogeme.model_elements import (
    FlatPanelAdapter,
    ModelElements,
    RegularAdapter,
)
from biogeme.monte_carlo_diagnostic import (
    MonteCarloDiagnosticConfiguration,
    MonteCarloDiagnosticResult,
    run_monte_carlo_diagnostic,
)
from biogeme.optimization import OptimizationAlgorithm, algorithms
from biogeme.parameters import (
    DEFAULT_FILE_NAME as DEFAULT_PARAMETER_FILE_NAME,
)
from biogeme.parameters import (
    Parameters,
)
from biogeme.pymc_calculator import pymc_formula_evaluator
from biogeme.results_processing import (
    RawEstimationResults,
    generate_html_file,
)
from biogeme.results_processing.estimation_results import EstimationResults
from biogeme.second_derivatives import SecondDerivativesMode
from biogeme.tools import (
    CheckDerivativesResults,
    ModelNames,
    check_derivatives,
    report_jax_cpu_devices,
    safe_serialize_array,
    warning_cpu_devices,
)
from biogeme.tools.files import files_of_type
from biogeme.validation import ValidationResult, cross_validate_model

DEFAULT_MODEL_NAME = 'biogeme_model_default_name'
logger = logging.getLogger(__name__)


class BIOGEME:
    """Main class that combines the database and the model
        specification.

    It works in two modes: estimation and simulation.

    The following attributes are imported from the parameter file.


    """

    # Type hints for dynamically injected attributes
    __annotations__ = {
        'seed': int,
        'tolerance': float,
        'steptol': float,
        'max_iterations': int,
        'number_of_threads': int,
        'enlarging_factor': float,
        'initial_radius': float,
        'infeasible_cg': bool,
        'second_derivatives': int,
        'dogleg': bool,
        'bootstrap_samples': int,
        'save_iterations': bool,
        'generate_html': bool,
        'generate_yaml': bool,
        'generate_netcdf': bool,
        'optimization_algorithm': str,
        'analytical_hessian_mode': str,
        'hessian_parameter_block_size': int,
        'hessian_observation_batch_size': int,
        'hessian_memory_fraction': float,
        'monte_carlo_diagnostic_auto': bool,
        'monte_carlo_diagnostic_draw_factors': str,
        'monte_carlo_diagnostic_replications': int,
        'monte_carlo_diagnostic_time_budget': int,
        'monte_carlo_diagnostic_max_draws': int,
        'monte_carlo_diagnostic_safety_factor': float,
        'monte_carlo_diagnostic_objective_tolerance': float,
        'monte_carlo_diagnostic_gradient_tolerance': float,
        'monte_carlo_diagnostic_minimum_level_factor': float,
        'maximum_number_catalog_expressions': int,
        'max_number_parameters_to_report': int,
    }

    def __init__(
        self,
        database: Database,
        formulas: Expression | dict[str, Expression],
        random_number_generators: dict[str, RandomNumberGeneratorTuple] | None = None,
        user_notes: str | None = None,
        parameters: str | Parameters | None = None,
        group_of_parameters: dict[str, list[str]] | None = None,
        **kwargs,
    ):
        """Constructor

        :param database: choice data.
        :param formulas: expression or dictionary of expressions that
             define the model specification.  The concept is that each
             expression is applied to each entry of the database. The
             keys of the dictionary allow to provide a name to each
             formula.  In the estimation mode, two formulas are
             needed, with the keys 'loglike' and 'weight'. If only one
             formula is provided, it is associated with the label
             'loglike'. If no formula is labeled 'weight', the weight
             of each piece of data is supposed to be 1.0. In the
             simulation mode, the labels of each formula are used as
             labels of the resulting database.

        :param random_number_generators: user defined random number generators.
        :param user_notes: these notes will be included in the report file.
        :param parameters: name of the .toml file where the parameters are read, or Parameters object containing
        :param group_of_parameters: optional dictionary mapping group names
            to lists of parameter names. When HTML reports are generated,
            estimated parameters are organized according to these groups.
        :raise BiogemeError: an audit of the formulas is performed.
           If a formula has issues, an error is detected and an
           exception is raised.

        """
        if isinstance(parameters, Parameters):
            logger.info('Biogeme parameters provided by the user.')
            self.biogeme_parameters: Parameters = parameters
        else:
            self.biogeme_parameters: Parameters = Parameters()
            if isinstance(parameters, str):
                self.biogeme_parameters.read_file(parameters)
            else:
                if parameters is None:
                    self.biogeme_parameters.read_file(DEFAULT_PARAMETER_FILE_NAME)
                else:
                    error_msg = (
                        f'Argument "parameters" is of wrong type: {type(parameters)}'
                    )
                    raise AttributeError(error_msg)

        database.reset_indices()
        self.parameter_file: str = self.biogeme_parameters.file_name
        self.html_filename: str | None = None
        self.yaml_filename: str | None = None
        self.netcdf_filename: str | None = (
            None  # Network Common Data Form, for the posterior draws in Bayesian.
        )

        # We allow the values of the parameters to be set with arguments
        self.biogeme_parameters.set_several_parameters(dict_of_parameters=kwargs)

        for name in self.biogeme_parameters.parameter_names:
            self._define_property(name)

        self.maximum_number_of_observations_per_individual: int | None = None
        self.database = database

        self.log_like_name: str = LOG_LIKE
        """ Keywords used for the name of the loglikelihood formula.
        Default: 'log_like'"""

        self.log_like_valid_names: list[str] = [LOG_LIKE, 'loglike']

        self.weight_name = WEIGHT
        """Keyword used for the name of the weight formula. Default: 'weight'
        """

        self.weight_valid_names = [WEIGHT, 'weights']

        self.model_name = DEFAULT_MODEL_NAME
        """Name of the model. Default: 'biogemeModelDefaultName'
        """

        self.random_number_generators = random_number_generators
        self.group_of_parameters = group_of_parameters
        """Optional grouping of parameters used when generating reports."""

        self.second_derivatives_mode = SecondDerivativesMode(
            self.calculating_second_derivatives
        )

        if self.seed != 0:
            np.random.seed(self.seed)

        self.short_names: ModelNames | None = None

        self.formulas = self._normalize_formulas(formulas)

        self.user_notes = user_notes  #: User notes

        self.init_loglikelihood = None  #: Init value of the likelihood function

        self.null_loglikelihood = None  #: Log likelihood of the null model

        self.best_iteration = None  #: Store the best iteration found so far.

        self._model_elements = None

        self._function_evaluator = None
        self._simulation_evaluator: MultiRowEvaluator | None = None

        self._use_flatten_database = False

    @classmethod
    def from_configuration_and_controller(
        cls,
        config_id: str,
        central_controller: CentralController,
        database: Database,
        user_notes: str | None = None,
        parameters: str | Parameters | None = None,
        group_of_parameters: dict[str, list[str]] | None = None,
        **kwargs,
    ) -> BIOGEME:
        """Obtain the Biogeme object corresponding to the
        configuration of a multiple expression

        :param config_id: identifier of the configuration

        :param central_controller: central controller for the multiple expression containing all the catalogs.

        :param database: database to be passed to the Biogeme object

        :param user_notes: these notes will be included in the report file.

        :param parameters: object with the parameters

        """
        if central_controller.all_configurations:
            # We verify that the configuration is valid
            the_set = central_controller.all_configurations_ids
            if not the_set:
                error_msg = 'No configuration found in the expression'
                raise BiogemeError(error_msg)
            if config_id not in the_set:
                close_matches = difflib.get_close_matches(config_id, the_set)
                if close_matches:
                    error_msg = (
                        f'Unknown configuration: [{config_id}]. '
                        f'Did you mean [{close_matches[0]}]?'
                    )
                else:
                    error_msg = f'Unknown configuration: {config_id}.'
                raise BiogemeError(error_msg)
        the_configuration = Configuration.from_string(config_id)
        central_controller.set_configuration(the_configuration)
        if user_notes is None:
            user_notes = the_configuration.get_html()
        flat_expression = central_controller.expression.deep_flat_copy()
        return cls(
            database=database,
            formulas=flat_expression,
            user_notes=user_notes,
            parameters=parameters,
            group_of_parameters=group_of_parameters,
            **kwargs,
        )

    @classmethod
    def from_configuration(
        cls,
        config_id: str,
        multiple_expression: Expression,
        database: Database,
        user_notes: str | None = None,
        parameters: str | Parameters | None = None,
        group_of_parameters: dict[str, list[str]] | None = None,
        **kwargs,
    ) -> BIOGEME:
        """Obtain the Biogeme object corresponding to the
        configuration of a multiple expression
        :param config_id: identifier of the configuration

        :param multiple_expression: multiple expression containing the catalog.

        :param database: database to be passed to the Biogeme object

        :param user_notes: these notes will be included in the report file.

        :param parameters: object with the parameters

        """
        central_controller = CentralController(expression=multiple_expression)
        return cls.from_configuration_and_controller(
            config_id=config_id,
            central_controller=central_controller,
            database=database,
            user_notes=user_notes,
            parameters=parameters,
            group_of_parameters=group_of_parameters,
            **kwargs,
        )

    def _define_property(self, name: str):
        def getter(obj):
            return obj.biogeme_parameters.get_value(name=name)

        def setter(obj, value):
            error_msg = (
                f"Direct assignment to '{name}' is not allowed. Please set the value in the "
                f'constructor or in the .toml file.'
            )
            raise BiogemeError(error_msg)

        prop = property(getter, setter)
        setattr(self.__class__, name, prop)

    @property
    def sample_size(self):
        return self.model_elements.sample_size

    @property
    def number_of_observations(self):
        return self.model_elements.number_of_observations

    @property
    def generate_pickle(self) -> bool:
        warnings.warn(
            "'generate_pickle' is deprecated. Use 'generate_yaml' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return False

    @property
    def use_flatten_database(self) -> bool:
        return self._use_flatten_database

    @use_flatten_database.setter
    def use_flatten_database(self, value: bool):
        self._use_flatten_database = value
        self._model_elements = None
        self._simulation_evaluator = None

    @generate_pickle.setter
    def generate_pickle(self, value: bool) -> None:
        warnings.warn(
            "'generate_pickle' is deprecated. Use 'generate_yaml' instead. This statement is ignored",
            DeprecationWarning,
            stacklevel=2,
        )

    @property
    def modelName(self) -> str:
        return self.model_name

    @modelName.setter
    def modelName(self, value: str) -> None:
        warnings.warn(
            "'modelName' is deprecated. Please use 'model_name' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.model_name = value

    @property
    def expressions_registry(self):
        return self.model_elements.expressions_registry

    @property
    def log_like(self) -> Expression | None:
        return get_expression(
            dict_of_formulas=self.formulas, valid_keywords=self.log_like_valid_names
        )

    def contains_log_likelihood(self) -> bool:
        return self.log_like is not None

    @property
    def weight(self) -> Expression | None:
        return get_expression(
            dict_of_formulas=self.formulas, valid_keywords=self.weight_valid_names
        )

    @property
    def model_elements(self) -> ModelElements | None:
        if self._model_elements is None:
            adapter = (
                FlatPanelAdapter(database=self.database)
                if self.use_flatten_database
                else RegularAdapter(database=self.database)
            )

            self._model_elements = ModelElements(
                expressions=self.formulas,
                adapter=adapter,
                number_of_draws=self.biogeme_parameters.get_value(
                    name='number_of_draws'
                ),
                user_defined_draws=self.random_number_generators,
                use_jit=self.biogeme_parameters.get_value(name='use_jit'),
            )
        return self._model_elements

    @property
    def function_evaluator(self) -> CompiledFormulaEvaluator:
        if self._function_evaluator is None:
            hessian_mode = self._select_analytical_hessian_mode()
            self._function_evaluator = (
                CompiledFormulaEvaluator(
                    model_elements=self.model_elements,
                    second_derivatives_mode=self.second_derivatives_mode,
                    numerically_safe=self.numerically_safe,
                    analytical_hessian_mode=hessian_mode,
                    hessian_parameter_block_size=self.hessian_parameter_block_size,
                    hessian_observation_batch_size=self.hessian_observation_batch_size,
                )
                if self.contains_log_likelihood()
                else None
            )
        return self._function_evaluator

    @staticmethod
    def _parse_slurm_memory(value: str | None) -> int | None:
        """Convert a Slurm memory value to bytes.

        Slurm exports bare memory values in megabytes. Explicit binary unit
        suffixes are accepted as well, which also makes this helper robust to
        values supplied by wrappers or tests.
        """
        if value is None:
            return None
        match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*([KMGTP]?)B?\s*', value.upper())
        if match is None:
            return None
        amount = float(match.group(1))
        if amount <= 0:
            return None
        suffix = match.group(2) or 'M'
        multiplier = {
            'K': 1024,
            'M': 1024**2,
            'G': 1024**3,
            'T': 1024**4,
            'P': 1024**5,
        }[suffix]
        return int(amount * multiplier)

    @classmethod
    def _slurm_memory_allocation(cls) -> int | None:
        """Return the memory allocated to this Slurm job on the current node."""
        per_node = cls._parse_slurm_memory(os.environ.get('SLURM_MEM_PER_NODE'))
        if per_node is not None:
            return per_node

        per_cpu = cls._parse_slurm_memory(os.environ.get('SLURM_MEM_PER_CPU'))
        if per_cpu is None:
            return None
        cpu_count = next(
            (
                count
                for variable in ('SLURM_CPUS_ON_NODE', 'SLURM_CPUS_PER_TASK')
                if (count := cls._parse_positive_integer(os.environ.get(variable)))
                is not None
            ),
            1,
        )
        return per_cpu * cpu_count

    @staticmethod
    def _parse_positive_integer(value: str | None) -> int | None:
        """Parse a positive integer environment value."""
        if value is None:
            return None
        try:
            parsed = int(value)
        except ValueError:
            return None
        return parsed if parsed > 0 else None

    @classmethod
    def _available_jax_memory(cls) -> int | None:
        """Best-effort effective memory available to the active JAX process."""
        candidates: list[int] = []
        try:
            statistics = jax.devices()[0].memory_stats()
            if statistics and statistics.get('bytes_limit') is not None:
                device_available = max(
                    0,
                    int(statistics['bytes_limit'])
                    - int(statistics.get('bytes_in_use', 0)),
                )
                if device_available > 0:
                    candidates.append(device_available)
        except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
            pass

        slurm_allocation = cls._slurm_memory_allocation()
        if slurm_allocation is not None:
            candidates.append(slurm_allocation)

        try:
            available = int(os.sysconf('SC_AVPHYS_PAGES')) * int(
                os.sysconf('SC_PAGE_SIZE')
            )
            if available > 0:
                candidates.append(available)
        except (AttributeError, OSError, TypeError, ValueError):
            pass
        return min(candidates) if candidates else None

    def _select_analytical_hessian_mode(self) -> str:
        """Select and validate the analytical Hessian implementation."""
        requested = self.analytical_hessian_mode
        if self.second_derivatives_mode != SecondDerivativesMode.ANALYTICAL:
            return 'full'

        observations = self.model_elements.number_of_observations
        parameters = self.expressions_registry.number_of_free_betas
        draws = (
            max(int(self.model_elements.number_of_draws or 0), 1)
            if self.expressions_registry.requires_draws
            else 1
        )
        available_memory = self._available_jax_memory()
        budget = (
            None
            if available_memory is None
            else int(available_memory * self.hessian_memory_fraction)
        )

        # This conservative proxy accounts for double precision tangent values
        # and a safety multiplier for several live autodiff intermediates.
        bytes_per_tangent_cell = np.dtype(np.float64).itemsize * 8

        def estimate_bytes(parameter_block: int, observation_batch: int) -> int:
            return (
                min(parameter_block, parameters)
                * min(observation_batch, observations)
                * draws
                * bytes_per_tangent_cell
            )

        full_estimate = estimate_bytes(parameters, observations)
        chunked_estimate = estimate_bytes(
            self.hessian_parameter_block_size,
            self.hessian_observation_batch_size,
        )

        if requested == 'automatic':
            if budget is None:
                selected = (
                    'chunked' if self.expressions_registry.requires_draws else 'full'
                )
            else:
                selected = 'full' if full_estimate <= budget else 'chunked'
        else:
            selected = requested

        selected_estimate = full_estimate if selected == 'full' else chunked_estimate
        if budget is not None and selected_estimate > budget:
            denominator = (
                max(1, min(self.hessian_parameter_block_size, parameters))
                * draws
                * bytes_per_tangent_cell
            )
            suggested_observation_batch = max(
                1, min(observations, int(budget / denominator))
            )
            raise BiogemeError(
                'The configured analytical Hessian is estimated to exceed the '
                'memory budget.\n'
                f'Requested method: {requested}\n'
                f'Available memory: {available_memory / 1024**3:.2f} GB\n'
                f'Hessian memory budget: {budget / 1024**3:.2f} GB\n'
                f'Observations: {observations}; draws: {draws}; parameters: {parameters}\n'
                'Suggested configuration:\n'
                "analytical_hessian_mode = 'chunked'\n"
                f'hessian_parameter_block_size = {min(4, parameters)}\n'
                f'hessian_observation_batch_size = {suggested_observation_batch}'
            )

        logger.info(f'Analytical Hessian method: {selected}')
        if budget is not None:
            logger.info(
                f'Estimated Hessian working memory: {selected_estimate / 1024**3:.2f} GB; '
                f'budget: {budget / 1024**3:.2f} GB'
            )
        if selected == 'chunked':
            logger.info(
                f'Hessian parameter block size: {self.hessian_parameter_block_size}; '
                f'observation batch size: {self.hessian_observation_batch_size}'
            )
        return selected

    def _normalize_formulas(
        self, formulas: Expression | dict[str, Expression]
    ) -> dict[str, Expression]:
        """
        Normalize user input to a dictionary of expressions.
        Raises BiogemeError if input is invalid.

        :param formulas: a single expression or a dictionary of named expressions.
        :return: a dictionary mapping names to expressions.
        """
        if isinstance(formulas, Expression):
            return {self.log_like_name: formulas}
        if isinstance(formulas, dict):
            check_validity(formulas)
            return insert_valid_keyword(
                dict_of_formulas=formulas,
                reference_keyword=self.log_like_name,
                valid_keywords=self.log_like_valid_names,
            )
        raise BiogemeError(
            f'Invalid type for formulas: {type(formulas)}. Expected Expression or dict.'
        )

    def is_model_complex(self) -> bool:
        """Check if the model is potentially complex to estimate"""
        return self.log_like.is_complex()

    @property
    def loglike(self) -> Expression:
        """For backward compatibility"""
        return self.log_like

    @property
    def function_parameters(self) -> dict[str, ParameterValue]:
        """Prepare the parameters for the function"""
        return {
            'tolerance': self.biogeme_parameters.get_value('tolerance'),
            'steptol': self.biogeme_parameters.get_value('steptol'),
        }

    @property
    def algo_parameters(self) -> dict[str, ParameterValue]:
        """Prepare the parameters for the optimization algorithm.

        :raises BiogemeError: if a Newton algorithm is selected while second
            derivatives are disabled.
        """
        hessian_required_algorithms = {
            'simple_bounds_newton',
            'TR-newton',
            'LS-newton',
        }
        if (
            self.second_derivatives_mode == SecondDerivativesMode.NEVER
            and self.optimization_algorithm in hessian_required_algorithms
        ):
            raise BiogemeError(
                f'The optimization algorithm "{self.optimization_algorithm}" '
                'requires second derivatives, but '
                'calculating_second_derivatives="never". Use a BFGS algorithm, '
                '"automatic", or enable second derivatives.'
            )
        common_bounds_params = {
            'infeasibleConjugateGradient': self.biogeme_parameters.get_value(
                'infeasible_cg'
            ),
            'radius': self.biogeme_parameters.get_value('initial_radius'),
            'enlargingFactor': self.biogeme_parameters.get_value('enlarging_factor'),
            'maxiter': self.biogeme_parameters.get_value('max_iterations'),
            'max_number_parameters_to_report': self.biogeme_parameters.get_value(
                'max_number_parameters_to_report'
            ),
        }

        if self.optimization_algorithm == 'automatic':
            if (
                self.is_model_complex()
                or self.second_derivatives_mode == SecondDerivativesMode.NEVER
            ):
                logger.info(
                    'As the model is rather complex, we cancel the calculation of second derivatives. '
                    'If you want to control the parameters, change the algorithm from "automatic" '
                    'to "simple_bounds" in the TOML file.'
                )
                algo_parameters = common_bounds_params | {
                    'proportionAnalyticalHessian': 0,
                }
            else:
                logger.info(
                    'As the model is not too complex, we activate the calculation of second derivatives. '
                    'To change this behavior, modify the algorithm to "simple_bounds" in the TOML file.'
                )
                algo_parameters = common_bounds_params | {
                    'proportionAnalyticalHessian': 1,
                }
            return algo_parameters

        if self.optimization_algorithm == 'simple_bounds':
            algo_parameters = common_bounds_params | {
                'proportionAnalyticalHessian': self.biogeme_parameters.get_value(
                    'second_derivatives'
                ),
            }
            if (
                self.second_derivatives_mode == SecondDerivativesMode.FINITE_DIFFERENCES
                and self.biogeme_parameters.get_value('second_derivatives') > 0
            ):
                warning = (
                    'The proportion of the analytical hessian is not zero, and the second derivatives are approximated by '
                    'finite difference. It may not be the desired configuration.'
                )
                logger.warning(warning)
            if (
                self.second_derivatives_mode == SecondDerivativesMode.NEVER
                and self.biogeme_parameters.get_value('second_derivatives') > 0
            ):
                error_msg = (
                    'The proportion of the analytical hessian is not zero, and the second derivatives cannot be '
                    'evaluated. The parameters "calculating_second_derivatives" and "second_derivatives" are inconsistent.'
                )
                raise BiogemeError(error_msg)
            return algo_parameters

        if self.optimization_algorithm in {
            'simple_bounds_newton',
            'simple_bounds_BFGS',
        }:
            return common_bounds_params

        if self.optimization_algorithm in {'TR-newton', 'TR-BFGS'}:
            algo_parameters = common_bounds_params | {
                'dogleg': self.biogeme_parameters.get_value('dogleg'),
                'radius': self.biogeme_parameters.get_value('initial_radius'),
                'maxiter': self.biogeme_parameters.get_value('max_iterations'),
            }
            return algo_parameters

        if self.optimization_algorithm in {'LS-newton', 'LS-BFGS'}:
            return common_bounds_params

        return common_bounds_params

    @property
    def optimization_parameters(self) -> dict[str, ParameterValue]:
        return self.function_parameters | self.algo_parameters

    def _save_iterations_file_name(self) -> str:
        """
        :return: The name of the file where the iterations are saved.
        :rtype: str
        """
        return f'__{self.model_name}.iter'

    def _default_yaml_file_path(self) -> Path:
        """Generate the default YAML file path from the model name.

        :return: Path to the default YAML file associated with the current model name.
        """
        return Path(get_new_file_name(self.model_name, 'yaml'))

    def _validate_loaded_parameter_names(
        self, loaded_names: list[str], source: str
    ) -> None:
        """Validate that the parameter names in the loaded object match the current model.

        :param loaded_names: parameter names loaded from file
        :param source: description of the source (for error messages)
        :raises BiogemeError: if the parameter sets differ
        """
        expected = set(self.free_betas_names)
        loaded = set(loaded_names)

        if expected != loaded:
            missing = expected - loaded
            extra = loaded - expected
            message = (
                f'Parameter mismatch between current model and {source}.\n'
                f'Expected parameters: {sorted(expected)}\n'
                f'Loaded parameters: {sorted(loaded)}\n'
            )
            if missing:
                message += f'Missing in loaded file: {sorted(missing)}\n'
            if extra:
                message += f'Unexpected in loaded file: {sorted(extra)}\n'
            raise BiogemeError(message)

    def _validate_loaded_estimation_results(self, results: EstimationResults) -> None:
        """Validate that loaded estimation results are consistent with the current model.

        :param results: loaded estimation results
        :raises BiogemeError: if validation fails
        """
        raw = results.raw_estimation_results

        if raw.model_name != self.model_name:
            raise BiogemeError(
                f'Model name mismatch: current model is "{self.model_name}", '
                f'but loaded results correspond to "{raw.model_name}".'
            )

        valid_data_names = {self.database.name}
        if self.database.is_panel():
            valid_data_names.add(f'flat {self.database.name}')
        if raw.data_name not in valid_data_names:
            raise BiogemeError(
                f'Data name mismatch: current database is "{self.database.name}", '
                f'but loaded results correspond to "{raw.data_name}".'
            )

        self._validate_loaded_parameter_names(
            loaded_names=raw.beta_names,
            source='estimation results YAML file',
        )

    def _validate_loaded_bayesian_summary(
        self, summary: BayesianResultsSummary
    ) -> None:
        """Validate that a loaded Bayesian summary is consistent with the current model.

        :param summary: loaded Bayesian summary
        :raises BiogemeError: if validation fails
        """
        if summary.model_name != self.model_name:
            raise BiogemeError(
                f'Model name mismatch: current model is "{self.model_name}", '
                f'but loaded summary corresponds to "{summary.model_name}".'
            )

        valid_data_names = {self.database.name}
        if self.database.is_panel():
            valid_data_names.add(f'flat {self.database.name}')
        if summary.data_name not in valid_data_names:
            raise BiogemeError(
                f'Data name mismatch: current database is "{self.database.name}", '
                f'but loaded summary corresponds to "{summary.data_name}".'
            )

        self._validate_loaded_parameter_names(
            loaded_names=summary.beta_names,
            source='Bayesian summary YAML file',
        )

    @property
    def free_betas_names(self) -> list[str]:
        """Returns the names of the parameters that must be estimated

        :return: list of names of the parameters
        :rtype: list(str)
        """
        return self.expressions_registry.free_betas_names

    def number_unknown_parameters(self) -> int:
        """Returns the number of parameters that must be estimated

        :return: number of parameters
        :rtype: int
        """
        return self.expressions_registry.number_of_free_betas

    def calculate_null_loglikelihood(self, avail: dict[int, ExpressionOrNumeric]):
        """Calculate the log likelihood of the null model that predicts equal
        probability for each alternative

        :param avail: list of expressions to evaluate the availability
                      conditions for each alternative. If 1 is provided, it is always available.
        :type avail: list of :class:`biogeme.expressions.Expression`

        :return: value of the log likelihood
        :rtype: float

        """
        expression = -log(MultipleSum(avail))
        result = evaluate_simple_expression(
            expression=expression,
            database=self.database,
            numerically_safe=False,
            use_jit=self.use_jit,
        )
        self.null_loglikelihood = result
        return self.null_loglikelihood

    def calculate_init_likelihood(self) -> float:
        """Calculate the value of the log likelihood function

        The default values of the parameters are used.

        :return: value of the log likelihood.
        :rtype: float.
        """
        # Value of the loglikelihood for the default values of the parameters.

        result = self.function_evaluator.evaluate(
            the_betas=self.expressions_registry.free_betas_init_values,
            gradient=False,
            hessian=False,
            bhhh=False,
        )
        return result.function

    def _get_likelihood_function(
        self,
    ) -> CallableExpression:
        return function_from_compiled_formula(
            the_compiled_function=self.function_evaluator,
            the_betas=self.expressions_registry.free_betas_init_values,
        )

    def report_array(self, array: np.ndarray, with_names: bool = True) -> str:
        """Reports the entries of the array up to the maximum number

        :param array: array to report
        :type array: numpy.array

        :param with_names: if True, the names of the parameters are included
        :type with_names: bool

        :return: string reporting the values
        :rtype: str
        """
        length = min(
            array.size,
            self.biogeme_parameters.get_value('max_number_parameters_to_report'),
        )
        if with_names:
            names = self.expressions_registry.free_betas_names
            report = ', '.join(
                [
                    f'{name}={value:.2g}'
                    for name, value in zip(names[:length], array[:length])
                ]
            )
            return report
        report = ', '.join([f'{value:.2g}' for value in array[:length]])
        return report

    def _save_iteration(self, values_to_save: dict[str, float]) -> None:
        filename = self._save_iterations_file_name()
        with open(
            filename,
            'w',
            encoding='utf-8',
        ) as pf:
            for key, value in values_to_save.items():
                print(
                    f'{key} = {value}',
                    file=pf,
                )

    def _load_saved_iteration(self) -> dict[str, float]:
        """Reads the values of the parameters from a text file where each line
        has the form name_of_beta = value_of_beta, and use these values in all
        formulas.

        """
        filename = self._save_iterations_file_name()
        betas = {}
        try:
            with open(filename, encoding='utf-8') as fp:
                for line in fp:
                    ell = line.split('=')
                    betas[ell[0].strip()] = float(ell[1])
            self.change_init_values(betas)
            logger.info(f'Parameter values restored from {filename}')
            return betas
        except OSError:
            logger.info(f'Cannot read file {filename}. Statement is ignored.')
            return {}

    def set_random_init_values(self, default_bound: float = 100.0) -> None:
        """Modifies the initial values of the parameters in all formulas,
        using randomly generated values. The value is drawn from a
        uniform distribution on the interval defined by the
        bounds.

        :param default_bound: If the upper bound is missing, it is
            replaced by this value. If the lower bound is missing, it is
            replaced by the opposite of this value. Default: 100.
        :type default_bound: float
        """
        random_betas = {
            beta.name: np.random.uniform(
                low=-default_bound if beta.lower_bound is None else beta.lower_bound,
                high=default_bound if beta.upper_bound is None else beta.upper_bound,
            )
            for beta in self.expressions_registry.free_betas
        }
        self.change_init_values(random_betas)

    def change_init_values(self, betas: dict[str, float]) -> None:
        """Modifies the initial values of the parameters in all formula

        :param betas: dictionary where the keys are the names of the
                      parameters, and the values are the new value for
                      the parameters.
        :type betas: dict(string:float)
        """
        for expression in self.formulas.values():
            expression.change_init_values(betas)
        for beta in self.expressions_registry.free_betas:
            value = betas.get(beta.name)
            if value is not None:
                beta.init_value = value

    def _load_saved_estimates(self) -> EstimationResults:
        yaml_files = files_of_type('yaml', name=self.model_name)
        yaml_files.sort()
        if yaml_files:
            yaml_to_read = yaml_files[-1]
            if len(yaml_files) > 1:
                warning_msg = (
                    f'Several files .yaml are available for '
                    f'this model: {yaml_files}. '
                    f'The file {yaml_to_read} '
                    f'is used to load the results.'
                )
                logger.warning(warning_msg)
            results = EstimationResults.from_yaml_file(filename=yaml_to_read)
            logger.warning(
                f'Estimation results read from {yaml_to_read}. '
                f'There is no guarantee that they correspond '
                f'to the specified model.'
            )
            return results
        raise BiogemeError(f'No yaml file has been found for model {self.model_name}')

    def _bootstrap(
        self, estimated_parameters: dict[str, float]
    ) -> list[AlgorithmResults]:
        number_of_bootstrap_samples = self.biogeme_parameters.get_value(
            'bootstrap_samples'
        )
        if number_of_bootstrap_samples == 0:
            return []

        logger.info(
            f'Re-estimate the model {self.biogeme_parameters.get_value("bootstrap_samples")} '
            f'times for bootstrapping'
        )
        with suppress_logs(level=logging.WARNING):
            # For some reason, the self.optimization_parameters cannot be used as such in the function call below.
            # I have no clue why.
            opt_parameters = self.optimization_parameters
            bootstrap_results: list[AlgorithmResults] = bootstrap(
                number_of_bootstrap_samples=number_of_bootstrap_samples,
                the_algorithm=self._algorithm_configuration(),
                modeling_elements=self.model_elements,
                parameters=opt_parameters,
                starting_values=estimated_parameters,
                second_derivatives_mode=self.second_derivatives_mode,
                numerically_safe=self.numerically_safe,
                number_of_jobs=self.biogeme_parameters.get_value(name='number_of_jobs'),
                use_jit=self.use_jit,
                analytical_hessian_mode=self._select_analytical_hessian_mode(),
                hessian_parameter_block_size=self.hessian_parameter_block_size,
                hessian_observation_batch_size=self.hessian_observation_batch_size,
            )

        return bootstrap_results

    @staticmethod
    def _store_bootstrap_results(
        raw_results: RawEstimationResults,
        bootstrap_results: list[AlgorithmResults],
        start_time: datetime,
    ) -> None:
        """Store bootstrap solutions and their per-refit convergence flags.

        ``bootstrap_complete`` records that all requested refits returned and
        were stored. It does not imply that the refits converged; the
        convergence flags are stored separately in ``bootstrap_convergence``.

        :param raw_results: raw estimation results to update in place.
        :param bootstrap_results: optimizer results for each bootstrap refit.
        :param start_time: time at which the bootstrap calculation started.
        """
        raw_results.bootstrap = [
            one_result.solution.tolist() for one_result in bootstrap_results
        ]
        raw_results.bootstrap_convergence = [
            bool(one_result.convergence) for one_result in bootstrap_results
        ]
        raw_results.bootstrap_time = datetime.now() - start_time
        raw_results.bootstrap_complete = True

    def retrieve_saved_estimates(self) -> EstimationResults | None:
        """
        Attempt to retrieve previously saved estimation results from a YAML file.

        :return:
            An EstimationResults object if a saved result is found. If no file is found or loading fails,
            None is returned and a warning is logged.

        :raises BiogemeError:
            Raised internally by _load_saved_estimates if loading fails, and is caught to log a warning instead.
        """
        try:
            return self._load_saved_estimates()
        except BiogemeError as e:
            logger.warning(e)
            return None

    def bayesian_estimation(
        self, starting_values: dict[str, float] | None = None
    ) -> BayesianResults:
        saved_starting_values = {}
        if self.biogeme_parameters.get_value('save_iterations'):
            logger.info(
                f'*** Initial values of the parameters are '
                f'obtained from the file {self._save_iterations_file_name()}'
            )
            saved_starting_values = self._load_saved_iteration()

        if starting_values is None:
            starting_values = saved_starting_values.copy()
        else:
            for key, value in saved_starting_values.items():
                starting_values.setdefault(key, value)
        logger.info(f'Starting values for the algorithm: {starting_values}')
        if self.database.is_panel():
            return self.bayesian_estimation_panel(starting_values=starting_values)
        return self.bayesian_estimation_non_panel(starting_values=starting_values)

    def bayesian_estimation_or_load_summary(
        self,
        yaml_file_name: str | None = None,
        starting_values: dict[str, float] | None = None,
    ) -> BayesianResultsSummary:
        """Load a Bayesian summary from YAML, or estimate and build one.

        If ``yaml_file_name`` is provided, that file is considered. Otherwise,
        the default YAML filename is generated from the model name. If the file
        exists, the summary is read from it and returned directly. If the file
        does not exist, Bayesian estimation is performed using
        :meth:`bayesian_estimation`, and the resulting full Bayesian results are
        converted to a :class:`BayesianResultsSummary`.

        :param yaml_file_name: YAML summary file to load. If None, the default
            filename generated from the model name is used.
        :param starting_values: Optional starting values forwarded to Bayesian
            estimation when estimation is required.
        :return: Bayesian summary results.
        """
        yaml_path = (
            Path(yaml_file_name)
            if yaml_file_name is not None
            else self._default_yaml_file_path()
        )

        if yaml_path.exists():
            logger.info(
                f'Bayesian summary is read from {yaml_path}. No estimation is performed.'
            )
            bayesian_summary = BayesianResultsSummary.from_yaml_file(
                filename=str(yaml_path)
            )
            self._validate_loaded_bayesian_summary(summary=bayesian_summary)
            return bayesian_summary

        logger.info(
            f'No YAML file found at {yaml_path}. Bayesian estimation is performed.'
        )
        estimation_results = self.bayesian_estimation(starting_values=starting_values)

        return estimation_results.to_summary()

    def bayesian_estimation_non_panel(
        self, starting_values: dict[str, float]
    ) -> BayesianResults:
        warning_cpu_devices()
        logger.info(report_jax_cpu_devices())
        bayesian_draws = self.biogeme_parameters.get_value('bayesian_draws')
        warmup = self.biogeme_parameters.get_value('warmup')
        chains = self.biogeme_parameters.get_value('chains')
        target_accept = self.biogeme_parameters.get_value('target_accept')
        sampling_strategy = self.biogeme_parameters.get_value('mcmc_sampling_strategy')
        calculate_likelihood = self.biogeme_parameters.get_value('calculate_likelihood')
        calculate_waic = self.biogeme_parameters.get_value('calculate_waic')
        calculate_loo = self.biogeme_parameters.get_value('calculate_loo')
        sample_from_prior = self.biogeme_parameters.get_value('sample_from_prior')
        sampling_config = make_sampling_config(
            strategy=sampling_strategy, target_accept=target_accept
        )

        start_time = datetime.now()
        obs_coord = np.arange(self.model_elements.number_of_observations)
        with pm.Model(coords={Dimension.OBS: obs_coord}) as model:
            loglike_total = pymc_formula_evaluator(model_elements=self.model_elements)
            pm.Deterministic(self.log_like_name, loglike_total, dims=Dimension.OBS)
            pm.Potential('choice_logp', pt.sum(loglike_total))

            # --- Prior draws (stored in the .nc file if generated) ---
            # If priors are defined in the model builder, PyMC can generate prior samples.
            # We use the same number of draws as for the posterior by default.
            try:
                prior_idata = (
                    pm.sample_prior_predictive(
                        draws=int(bayesian_draws),
                        return_inferencedata=True,
                        random_seed=None if self.seed == 0 else int(self.seed),
                    )
                    if sample_from_prior
                    else None
                )
            except Exception as e:  # pragma: no cover
                # Prior sampling is a convenience feature. If it fails for any reason,
                # we continue without a prior group.
                logger.warning(
                    f'Could not generate prior draws (they will not be saved in the NetCDF file): {e}'
                )
                prior_idata = None

            idata, used_numpyro = run_sampling(
                model=model,
                draws=int(bayesian_draws),
                tune=int(warmup),
                chains=int(chains),
                config=sampling_config,
                starting_values=starting_values,
            )

            # Attach the prior group(s) to the returned InferenceData, so they are
            # preserved when dumping to NetCDF.
            if prior_idata is not None:
                for group in prior_idata.groups:
                    if group == '/':
                        continue
                    idata[group] = prior_idata[group]

        sampling_time = datetime.now() - start_time

        if self.log_like_name in idata.posterior.data_vars:
            log_likelihood = idata.posterior[self.log_like_name]
            log_likelihood = xr.DataArray(
                np.asarray(log_likelihood.values),
                dims=log_likelihood.dims,
                coords=log_likelihood.coords,
                name=CHOICE_LABEL,
            )

            idata['log_likelihood'] = xr.DataTree(
                dataset=xr.Dataset({CHOICE_LABEL: log_likelihood})
            )

        posterior_means = {
            name: float(idata.posterior[name].mean().values)
            for name in self.free_betas_names
        }
        self._save_iteration(posterior_means)

        bayes_results = RawBayesianResults(
            idata=idata,
            model_name=self.model_name,
            log_like_name=self.log_like_name,
            number_of_observations=self.model_elements.number_of_observations,
            user_notes=self.user_notes,
            data_name=self.database.name,
            beta_names=self.free_betas_names,
            sampler='NUTS',
            target_accept=float(target_accept),
            run_time=sampling_time,
        )

        final_results = BayesianResults(
            raw=bayes_results,
            calculate_likelihood=calculate_likelihood,
            calculate_waic=calculate_waic,
            calculate_loo=calculate_loo,
        )
        bayesian_summary = None
        if self.biogeme_parameters.get_value(
            'generate_html'
        ) or self.biogeme_parameters.get_value('generate_yaml'):
            bayesian_summary = final_results.to_summary()
        if self.biogeme_parameters.get_value('generate_html'):
            self.html_filename = get_new_file_name(self.model_name, 'html')
            generate_bayesian_html_file_from_results(
                filename=self.html_filename,
                estimation_results=final_results,
                identification_threshold=self.biogeme_parameters.get_value(
                    'identification_threshold'
                ),
            )
        if self.biogeme_parameters.get_value('generate_yaml'):
            self.yaml_filename = get_new_file_name(self.model_name, 'yaml')
            if bayesian_summary is None:
                bayesian_summary = final_results.to_summary()
            bayesian_summary.dump_yaml(path=self.yaml_filename)
        if self.biogeme_parameters.get_value('generate_netcdf'):
            self.netcdf_filename = get_new_file_name(self.model_name, 'nc')
            final_results.dump(path=self.netcdf_filename)
            logger.info(
                f'Bayesian estimation completed. The file {self.netcdf_filename} '
                f'containing all posterior draws has been generated.'
            )
        return final_results

    def bayesian_estimation_panel(
        self, starting_values: dict[str, float]
    ) -> BayesianResults:
        panel_id = self.database.panel_column
        set_panel_id(expr=self.log_like, panel_id=panel_id)
        warning_cpu_devices()
        logger.info(report_jax_cpu_devices())

        bayesian_draws = self.biogeme_parameters.get_value('bayesian_draws')
        warmup = self.biogeme_parameters.get_value('warmup')
        chains = self.biogeme_parameters.get_value('chains')
        target_accept = self.biogeme_parameters.get_value('target_accept')
        sampling_strategy = self.biogeme_parameters.get_value('mcmc_sampling_strategy')
        calculate_ll = self.biogeme_parameters.get_value('calculate_likelihood')
        calculate_waic = self.biogeme_parameters.get_value('calculate_waic')
        calculate_loo = self.biogeme_parameters.get_value('calculate_loo')
        sample_from_prior = self.biogeme_parameters.get_value('sample_from_prior')

        sampling_config = make_sampling_config(
            strategy=sampling_strategy, target_accept=target_accept
        )

        df = self.model_elements.database.dataframe

        # ---- Build coords for INDIVIDUALS (required by PanelLogLikelihood) ----

        if not panel_id or panel_id not in df.columns:
            raise BiogemeError(
                'Panel mode requires a panel-id column configured on the database '
                "(e.g., database.panel_id_column = 'ID') and present in the dataframe."
            )

        panel_map: ContiguousPanelMap = build_contiguous_panel_map(
            df, panel_column=panel_id
        )
        if panel_map.indptr[0] != 0:
            first = int(panel_map.indptr[0])
            error_msg = (
                'Inconsistent panel mapping: panel_map.indptr[0] must be 0 '
                f'(first observation index), but is {first}. '
                'This usually indicates that the ContiguousPanelMap was built from a '
                'dataframe that is not aligned with the one used to compute the '
                'observation-level log-likelihood, or that observations for each '
                'individual are not stored in contiguous blocks by panel_id. '
                'Check that:\n'
                '  1. The same dataframe, with the same row order, is passed both to '
                'build_contiguous_panel_map and to the PyMC log-likelihood builder, and\n'
                '  2. The dataframe is sorted so that all rows for a given panel_id '
                'are contiguous.'
            )
            raise BiogemeError(error_msg)
        if panel_map.indptr[-1] != df.shape[0]:
            last = int(panel_map.indptr[-1])
            n_obs = int(df.shape[0])
            error_msg = (
                'Inconsistent panel mapping: panel_map.indptr[-1] must equal the number '
                f'of observations ({n_obs}), but is {last}. '
                'This suggests a mismatch between the dataframe used to build the '
                'ContiguousPanelMap and the one used to compute logp_obs, or that some '
                'observations were dropped/filtered after building the panel map.'
            )
            raise BiogemeError(error_msg)
        n_individuals = int(panel_map.unique_ids.size)

        obs_coord = np.arange(self.model_elements.number_of_observations)
        individual_coord = np.arange(n_individuals)
        prepare_for_panel(expr=self.loglike, panel_column=panel_id)
        logp_obs_builder = self.log_like.recursive_construct_pymc_model_builder()
        start_time = datetime.now()
        with pm.Model(
            coords={
                Dimension.INDIVIDUALS: individual_coord,
                Dimension.OBS: obs_coord,
            }
        ) as model:
            logp_obs = logp_obs_builder(dataframe=df)
            s = pt.cumsum(logp_obs)  # (N_obs,)

            zero = pt.zeros((), dtype=logp_obs.dtype)
            s_pad = pt.concatenate([zero[None], s])

            # pm.Deterministic(f"{LOG_LIKE}_obs", logp_obs, dims=Dimension.OBS)
            panel_block_ptr = pt.as_tensor_variable(
                panel_map.indptr.astype(np.int64)
            )  # (K+1,)
            ll_indiv = s_pad[panel_block_ptr[1:]] - s_pad[panel_block_ptr[:-1]]  # (K,)
            pm.Deterministic(self.log_like_name, ll_indiv, dims=Dimension.INDIVIDUALS)

            # Sampling target: sum over individuals
            pm.Potential('panel_choice_logp', pt.sum(ll_indiv))

            # --- Prior draws (stored in the .nc file if generated) ---
            # If priors are defined in the model builder, PyMC can generate prior samples.
            # We use the same number of draws as for the posterior by default.
            try:
                prior_idata = (
                    pm.sample_prior_predictive(
                        draws=int(bayesian_draws),
                        return_inferencedata=True,
                        random_seed=None if self.seed == 0 else int(self.seed),
                    )
                    if sample_from_prior
                    else None
                )
            except Exception as e:  # pragma: no cover
                logger.warning(
                    f'Could not generate prior draws (they will not be saved in the NetCDF file): {e}'
                )
                prior_idata = None

            idata, used_numpyro = run_sampling(
                model=model,
                draws=int(bayesian_draws),
                tune=int(warmup),
                chains=int(chains),
                config=sampling_config,
                starting_values=starting_values,
            )

            # Attach the prior group(s) to the returned InferenceData, so they are
            # preserved when dumping to NetCDF.
            if prior_idata is not None:
                for group in prior_idata.groups:
                    if group == '/':
                        continue
                    idata[group] = prior_idata[group]

        sampling_time = datetime.now() - start_time

        if self.log_like_name in idata.posterior.data_vars:
            log_likelihood = idata.posterior[self.log_like_name]
            log_likelihood = xr.DataArray(
                np.asarray(log_likelihood.values),
                dims=log_likelihood.dims,
                coords=log_likelihood.coords,
                name=CHOICE_LABEL,
            )

            idata['log_likelihood'] = xr.DataTree(
                dataset=xr.Dataset({CHOICE_LABEL: log_likelihood})
            )

        posterior_means = {
            name: float(idata.posterior[name].mean().values)
            for name in self.free_betas_names
        }
        self._save_iteration(posterior_means)
        bayes_results = RawBayesianResults(
            idata=idata,
            model_name=self.model_name,
            log_like_name=self.log_like_name,
            number_of_observations=self.model_elements.number_of_observations,
            user_notes=self.user_notes,
            data_name=self.database.name,
            beta_names=self.free_betas_names,
            sampler='NUTS',
            target_accept=float(target_accept),
            run_time=sampling_time,
        )
        final_results = BayesianResults(
            raw=bayes_results,
            calculate_likelihood=calculate_ll,
            calculate_waic=calculate_waic,
            calculate_loo=calculate_loo,
        )
        bayesian_summary = None
        if self.biogeme_parameters.get_value(
            'generate_html'
        ) or identification_threshold('generate_yaml'):
            bayesian_summary = final_results.to_summary()
        if self.biogeme_parameters.get_value('generate_html'):
            self.html_filename = get_new_file_name(self.model_name, 'html')
            generate_bayesian_html_file_from_results(
                filename=self.html_filename,
                estimation_results=final_results,
                identification_threshold=self.biogeme_parameters.get_value(
                    'identification_threshold'
                ),
            )
        if self.biogeme_parameters.get_value('generate_yaml'):
            self.yaml_filename = get_new_file_name(self.model_name, 'yaml')
            if bayesian_summary is None:
                bayesian_summary = final_results.to_summary()
            bayesian_summary.dump_yaml(path=self.yaml_filename)
        if self.biogeme_parameters.get_value('generate_netcdf'):
            self.netcdf_filename = get_new_file_name(self.model_name, 'nc')
            final_results.dump(path=self.netcdf_filename)
            logger.info(
                f'Bayesian estimation completed. The file {self.netcdf_filename} '
                f'containing all posterior draws has been generated.'
            )

        return final_results

    def estimate_or_load(
        self,
        yaml_file_name: str | None = None,
        starting_values: dict[str, float] | None = None,
        run_bootstrap: bool = False,
    ) -> EstimationResults:
        """Load estimation results from YAML, or estimate the model.

        If ``yaml_file_name`` is provided, that file is considered. Otherwise,
        the default YAML filename is generated from the model name. If the file
        exists, estimation results are loaded from it and no estimation is
        performed. If the file does not exist, the model is estimated.

        :param yaml_file_name: YAML file to load. If None, the default filename
            generated from the model name is used.
        :param starting_values: Optional starting values forwarded to the
            estimation procedure when estimation is required.
        :param run_bootstrap: If True, bootstrapping is performed when
            estimation is required.
        :return: Estimation results, either loaded from YAML or freshly
            estimated.
        """
        yaml_path = (
            Path(yaml_file_name)
            if yaml_file_name is not None
            else self._default_yaml_file_path()
        )

        if yaml_path.exists():
            logger.info(
                f'Estimation results are read from {yaml_path}. No estimation is performed.'
            )
            estimation_results = EstimationResults.from_yaml_file(
                filename=str(yaml_path)
            )
            self._validate_loaded_estimation_results(results=estimation_results)
            if not (
                estimation_results.raw_estimation_results.gradient_bhhh_complete
                and estimation_results.raw_estimation_results.hessian_complete
                and estimation_results.raw_estimation_results.bootstrap_complete
            ):
                logger.info(
                    'Optimization results are complete, but post-processing is '
                    'incomplete. The optimization will not be repeated.'
                )
                estimation_results = self.complete_estimation_results(
                    estimation_results=estimation_results,
                    yaml_file_name=str(yaml_path),
                    resuming=True,
                    complete_bootstrap=True,
                )
            return self._run_automatic_monte_carlo_diagnostic(estimation_results)
        logger.info(f'No YAML file found at {yaml_path}. Estimation is performed.')
        estimation_results = self.estimate(
            starting_values=starting_values,
            run_bootstrap=run_bootstrap,
            yaml_file_name=str(yaml_path),
        )
        return self._run_automatic_monte_carlo_diagnostic(estimation_results)

    def _run_automatic_monte_carlo_diagnostic(
        self, estimation_results: EstimationResults
    ) -> EstimationResults:
        """Optionally run the explicitly disabled-by-default diagnostic."""
        if self.biogeme_parameters.get_value('monte_carlo_diagnostic_auto'):
            self.check_monte_carlo_stability(
                estimation_results=estimation_results
            )
        return estimation_results

    def check_monte_carlo_stability(
        self,
        estimation_results: EstimationResults,
        output_directory: str | Path | None = None,
        basename: str | None = None,
        resume: bool = True,
    ) -> MonteCarloDiagnosticResult:
        """Evaluate post-estimation sensitivity to Monte Carlo draw designs.

        The model criterion and gradient are evaluated at the fixed estimated
        parameter vector. This method never calls :meth:`estimate`, never runs
        an optimizer, and never requests a Hessian. Results are written to
        separate ``*_monte_carlo_diagnostic.yaml`` and Markdown files.

        :param estimation_results: Existing results for this exact model and
            database specification.
        :param output_directory: Directory for the two companion files. The
            current directory is used by default.
        :param basename: Optional filename prefix. The diagnostic suffix is
            always appended so the normal estimation YAML cannot be replaced.
        :param resume: Resume a compatible existing diagnostic checkpoint.
        :return: Structured diagnostic data and the two output paths.
        """
        if not isinstance(estimation_results, EstimationResults):
            raise BiogemeError(
                'check_monte_carlo_stability requires existing EstimationResults.'
            )
        # Estimation always uses the flattened representation for panel data.
        # A standalone postprocessing script has not necessarily called
        # ``estimate`` first, so establish the same representation here before
        # validation constructs the model elements.
        if self.database.is_panel() and not self.use_flatten_database:
            self.use_flatten_database = True
        self._validate_loaded_estimation_results(results=estimation_results)

        configuration = MonteCarloDiagnosticConfiguration.from_parameters(
            self.biogeme_parameters
        )
        directory = Path(output_directory) if output_directory is not None else Path()
        prefix = Path(basename).name if basename is not None else self.model_name
        if prefix.endswith(('.yaml', '.yml', '.md')):
            prefix = Path(prefix).stem
        suffix = '_monte_carlo_diagnostic'
        prefix += suffix
        yaml_file = directory / f'{prefix}.yaml'
        markdown_file = directory / f'{prefix}.md'

        return run_monte_carlo_diagnostic(
            estimation_results=estimation_results,
            model_elements=self.model_elements,
            configuration=configuration,
            yaml_file=yaml_file,
            markdown_file=markdown_file,
            numerically_safe=self.numerically_safe,
            user_generators=self.random_number_generators,
            configured_seed=int(self.seed),
            resume=resume,
        )

    def complete_estimation_results(
        self,
        estimation_results: EstimationResults,
        yaml_file_name: str | None = None,
        resuming: bool = True,
        complete_bootstrap: bool = False,
    ) -> EstimationResults:
        """Calculate missing post-estimation derivatives without optimizing again.

        :param estimation_results: Results containing a completed optimization.
        :param yaml_file_name: Optional checkpoint file updated after each phase.
        :param resuming: Whether this completion occurs in a new recovery phase.
        :param complete_bootstrap: Complete a previously requested bootstrap.
        """
        self._validate_loaded_estimation_results(results=estimation_results)
        raw_results = estimation_results.raw_estimation_results
        if not raw_results.optimization_complete:
            raise BiogemeError(
                'Cannot complete results before optimization is complete.'
            )
        if resuming and raw_results.monte_carlo:
            logger.warning(
                'Post-estimation derivatives are resumed for a Monte Carlo model. '
                'Exact reproduction of the optimization draws is guaranteed only '
                'when a fixed random seed was configured.'
            )

        checkpoint = Path(yaml_file_name) if yaml_file_name is not None else None

        def save_checkpoint() -> None:
            if checkpoint is not None:
                estimation_results.dump_yaml_file(filename=str(checkpoint))

        beta_values = estimation_results.get_beta_values()
        if not raw_results.gradient_bhhh_complete:
            logger.info('Calculate final gradient and BHHH')
            derivative_result = self.function_evaluator.evaluate(
                the_betas=beta_values,
                gradient=True,
                hessian=False,
                bhhh=True,
            )
            raw_results.final_log_likelihood = derivative_result.function
            raw_results.gradient = safe_serialize_array(derivative_result.gradient)
            raw_results.bhhh = safe_serialize_array(derivative_result.bhhh)
            raw_results.gradient_bhhh_complete = True
            save_checkpoint()

        if not raw_results.hessian_complete:
            requested_mode = self.second_derivatives_mode
            raw_results.second_derivatives_mode = requested_mode.value
            raw_results.hessian = None
            raw_results.hessian_failure = None
            modes = {
                SecondDerivativesMode.NEVER: (),
                SecondDerivativesMode.ANALYTICAL: (
                    SecondDerivativesMode.ANALYTICAL,
                    SecondDerivativesMode.FINITE_DIFFERENCES,
                ),
                SecondDerivativesMode.FINITE_DIFFERENCES: (
                    SecondDerivativesMode.FINITE_DIFFERENCES,
                ),
            }[requested_mode]
            failures = []
            expected_shape = (len(beta_values), len(beta_values))
            for mode in modes:
                logger.info('Calculate second derivatives using %s', mode.value)
                try:
                    if mode == SecondDerivativesMode.ANALYTICAL:
                        result = self.function_evaluator.evaluate(
                            the_betas=beta_values,
                            gradient=True,
                            hessian=True,
                            bhhh=False,
                        )
                    else:
                        result = self.function_evaluator.evaluate_hessian(
                            the_betas=beta_values, mode=mode
                        )
                    hessian = np.asarray(result.hessian, dtype=float)
                    if hessian.shape != expected_shape or not np.all(
                        np.isfinite(hessian)
                    ):
                        raise BiogemeError(
                            'The Hessian is missing, has an invalid shape, '
                            'or contains non-finite values.'
                        )
                except (
                    BiogemeError,
                    RuntimeError,
                    MemoryError,
                    ArithmeticError,
                ) as error:
                    failures.append(
                        'the analytical Hessian calculation failed'
                        if mode == SecondDerivativesMode.ANALYTICAL
                        else 'the finite-difference Hessian calculation failed'
                    )
                    logger.warning(
                        'Hessian calculation using %s failed: %s', mode.value, error
                    )
                    continue

                raw_results.hessian = safe_serialize_array(hessian)
                raw_results.second_derivatives_mode = mode.value
                break

            raw_results.hessian_failure = ' and '.join(failures) or None
            raw_results.hessian_complete = True
            used_analytical = (
                raw_results.hessian is not None
                and raw_results.second_derivatives_mode
                == SecondDerivativesMode.ANALYTICAL.value
            )
            raw_results.analytical_hessian_mode = (
                self.function_evaluator.analytical_hessian_mode
                if used_analytical
                else None
            )
            raw_results.hessian_parameter_block_size = (
                self.hessian_parameter_block_size if used_analytical else None
            )
            raw_results.hessian_observation_batch_size = (
                self.hessian_observation_batch_size if used_analytical else None
            )
            save_checkpoint()

        if complete_bootstrap and not raw_results.bootstrap_complete:
            logger.info('Resume bootstrap calculations')
            start_time = datetime.now()
            bootstrap_results = self._bootstrap(estimated_parameters=beta_values)
            self._store_bootstrap_results(
                raw_results=raw_results,
                bootstrap_results=bootstrap_results,
                start_time=start_time,
            )
            save_checkpoint()

        completed_results = EstimationResults(raw_estimation_results=raw_results)
        if not completed_results.variance_covariance_missing:
            completed_results.select_variance_covariance_type()
            save_checkpoint()
        return completed_results

    @deprecated_parameters(
        {
            'recycle': None,
            'bootstrap': None,
            'algorithm': None,
            'algo_parameters': None,
            'algoParameters': None,
        }
    )
    def estimate(
        self,
        starting_values: dict[str, float] | None = None,
        run_bootstrap: bool = False,
        yaml_file_name: str | None = None,
    ) -> EstimationResults:
        """Estimate the parameters of the model(s).

        :param yaml_file_name: Optional YAML destination used for recoverable
            intermediate and final results.
        :return: object containing the estimation results.
        :rtype: biogeme.bioResults

        Example::

            # Create an instance of biogeme
            biogeme = bio.BIOGEME(database, logprob)

            # Gives a name to the model
            biogeme.modelName = 'mymodel'

            # Estimate the parameters
            results = biogeme.estimate()

        :raises BiogemeError: if no expression has been provided for the
            likelihood

        """

        self.use_flatten_database = self.database.is_panel()

        if self.log_like is None:
            raise BiogemeError('No log likelihood function has been specified')

        if self.model_name == DEFAULT_MODEL_NAME:
            logger.warning(
                f'You have not defined a name for the model. '
                f'The output files are named from the model name. '
                f'The default is [{DEFAULT_MODEL_NAME}]'
            )
        if self.database.is_panel():
            if self._function_evaluator is not None:
                raise BiogemeError('Function evaluator has already been created')

        if self.expressions_registry.number_of_free_betas == 0:
            raise BiogemeError(
                f'There is no parameter to estimate in the formula: {self.log_like}.'
            )

        save_iteration_file_name = None
        saved_starting_values = {}
        if self.biogeme_parameters.get_value('save_iterations'):
            logger.info(
                f'*** Initial values of the parameters are '
                f'obtained from the file {self._save_iterations_file_name()}'
            )
            save_iteration_file_name = self._save_iterations_file_name()
            saved_starting_values = self._load_saved_iteration()

        if starting_values is None:
            starting_values = saved_starting_values.copy()
        else:
            for key, value in saved_starting_values.items():
                starting_values.setdefault(key, value)
        logger.info(f'Starting values for the algorithm: {starting_values}')
        init_log_likelihood = self.calculate_init_likelihood()
        logger.debug(f'Init log likelihood: {init_log_likelihood}')

        # For some reason, the self.optimization_parameters cannot be used as such in the function call below.
        # I have no clue why.
        opt_parameters = self.optimization_parameters

        algorithm_results: AlgorithmResults = model_estimation(
            the_algorithm=self._algorithm_configuration(),
            function_evaluator=self.function_evaluator,
            parameters=opt_parameters,
            some_starting_values=starting_values,
            save_iterations_filename=save_iteration_file_name,
        )
        if algorithm_results.convergence:
            logger.info('Optimization algorithm has converged.')
        else:
            logger.info('Optimization algorithm has *not* converged.')
        for key, msg in algorithm_results.optimization_messages.items():
            logger.info(f'{key}: {msg}')

        optimal_betas = self.expressions_registry.get_named_betas_values(
            algorithm_results.solution
        )

        clean_optimization_messages = {}
        for key, value in algorithm_results.optimization_messages.items():
            if isinstance(value, np.floating):
                clean_optimization_messages[key] = float(value)
            elif isinstance(value, np.ndarray):
                clean_optimization_messages[key] = value.tolist()
            else:
                clean_optimization_messages[key] = value

        null_log_likelihood = (
            float(self.null_loglikelihood)
            if self.null_loglikelihood is not None
            else None
        )
        final_function = self.function_evaluator.evaluate(
            the_betas=optimal_betas,
            gradient=False,
            hessian=False,
            bhhh=False,
        )
        checkpoint_path: Path | None = None
        if self.biogeme_parameters.get_value('generate_yaml'):
            checkpoint_path = (
                Path(yaml_file_name)
                if yaml_file_name is not None
                else self._default_yaml_file_path()
            )
            self.yaml_filename = str(checkpoint_path)

        raw_estimation_results = RawEstimationResults(
            model_name=self.model_name,
            user_notes=self.user_notes,
            beta_names=self.expressions_registry.free_betas_names,
            beta_values=algorithm_results.solution.tolist(),
            lower_bounds=[bound[0] for bound in self.expressions_registry.bounds],
            upper_bounds=[bound[1] for bound in self.expressions_registry.bounds],
            gradient=None,
            hessian=None,
            bhhh=None,
            null_log_likelihood=null_log_likelihood,
            initial_log_likelihood=init_log_likelihood,
            final_log_likelihood=final_function.function,
            data_name=self.model_elements.database.name,
            sample_size=self.model_elements.sample_size,
            number_of_observations=self.model_elements.number_of_observations,
            monte_carlo=self.expressions_registry.requires_draws,
            number_of_draws=int(self.model_elements.draws_management.number_of_draws),
            types_of_draws=self.model_elements.draws_management.draw_types,
            number_of_excluded_data=self.model_elements.database.number_of_excluded_data,
            draws_processing_time=self.model_elements.draws_management.processing_time,
            optimization_messages=clean_optimization_messages,
            convergence=algorithm_results.convergence,
            bootstrap=[],
            bootstrap_time=None,
            optimization_complete=True,
            gradient_bhhh_complete=False,
            hessian_complete=(
                self.second_derivatives_mode == SecondDerivativesMode.NEVER
            ),
            bootstrap_complete=not run_bootstrap,
            analytical_hessian_mode=self.function_evaluator.analytical_hessian_mode,
            hessian_parameter_block_size=self.hessian_parameter_block_size,
            hessian_observation_batch_size=self.hessian_observation_batch_size,
            second_derivatives_mode=self.second_derivatives_mode.value,
            seed=int(self.seed),
        )
        estimation_results = EstimationResults(
            raw_estimation_results=raw_estimation_results
        )
        if checkpoint_path is not None:
            logger.info(
                f'Optimization is complete. Save recoverable results in {checkpoint_path}.'
            )
            estimation_results.dump_yaml_file(filename=str(checkpoint_path))

        estimation_results = self.complete_estimation_results(
            estimation_results=estimation_results,
            yaml_file_name=(None if checkpoint_path is None else str(checkpoint_path)),
            resuming=False,
        )

        if run_bootstrap:
            start_time = datetime.now()
            bootstrap_results = self._bootstrap(estimated_parameters=optimal_betas)
            self._store_bootstrap_results(
                raw_results=estimation_results.raw_estimation_results,
                bootstrap_results=bootstrap_results,
                start_time=start_time,
            )
            if checkpoint_path is not None:
                estimation_results.dump_yaml_file(filename=str(checkpoint_path))

        estimated_betas = estimation_results.get_beta_values()
        for f in self.formulas.values():
            f.change_init_values(estimated_betas)

        if not estimation_results.algorithm_has_converged:
            logger.warning(
                'It seems that the optimization algorithm did not converge. '
                'Therefore, the results may not correspond to the maximum '
                'likelihood estimator. Check the specification of the model, '
                'or the criteria for convergence of the algorithm.'
            )
        # Record the covariance estimator used by the standard report before
        # writing the final YAML checkpoint, including when HTML is disabled.
        if not estimation_results.variance_covariance_missing:
            estimation_results.select_variance_covariance_type()
        if self.biogeme_parameters.get_value('generate_html'):
            self.html_filename = get_new_file_name(self.model_name, 'html')
            generate_html_file(
                filename=self.html_filename,
                estimation_results=estimation_results,
                group_of_parameters=self.group_of_parameters,
            )
        if checkpoint_path is not None:
            estimation_results.dump_yaml_file(filename=str(checkpoint_path))
        return estimation_results

    def quick_estimate(self) -> EstimationResults:
        """| Estimate the parameters of the model. Same as estimate, where any
             extra calculation is skipped (init loglikelihood,
             t-statistics, etc.)

        :return: object containing the estimation results.
        :rtype: biogeme.results.bioResults

        Example::

            # Create an instance of biogeme
            biogeme = bio.BIOGEME(database, logprob)

            # Gives a name to the model
            biogeme.modelName = 'mymodel'

            # Estimate the parameters
            results = biogeme.quickEstimate()

        :raises BiogemeError: if no expression has been provided for the
            likelihood

        """
        # For some reason, the self.optimization_parameters cannot be used as such in the function call below.
        # I have no clue why.
        save_iteration_file_name = None
        starting_values = {}
        if self.biogeme_parameters.get_value('save_iterations'):
            logger.info(
                f'*** Initial values of the parameters are '
                f'obtained from the file {self._save_iterations_file_name()}'
            )
            save_iteration_file_name = self._save_iterations_file_name()
            starting_values = self._load_saved_iteration()

        # For some reason, the self.optimization_parameters cannot be used as such in the function call below.
        # I have no clue why.
        opt_parameters = self.optimization_parameters

        algorithm_results: AlgorithmResults = model_estimation(
            the_algorithm=self._algorithm_configuration(),
            function_evaluator=self.function_evaluator,
            parameters=opt_parameters,
            some_starting_values=starting_values,
            save_iterations_filename=save_iteration_file_name,
        )

        optimal_betas = self.expressions_registry.get_named_betas_values(
            algorithm_results.solution
        )
        f_g_h_b: FunctionOutput = self.function_evaluator.evaluate(
            the_betas=optimal_betas,
            gradient=False,
            hessian=False,
            bhhh=False,
        )

        clean_optimization_messages = {}
        for key, value in algorithm_results.optimization_messages.items():
            if isinstance(value, np.floating):
                clean_optimization_messages[key] = float(value)
            elif isinstance(value, np.ndarray):
                clean_optimization_messages[key] = value.tolist()
            else:
                clean_optimization_messages[key] = value

        null_log_likelihood = (
            float(self.null_loglikelihood)
            if self.null_loglikelihood is not None
            else None
        )
        raw_estimation_results = RawEstimationResults(
            model_name=self.model_name,
            user_notes=self.user_notes,
            beta_names=self.expressions_registry.free_betas_names,
            beta_values=algorithm_results.solution.tolist(),
            lower_bounds=[bound[0] for bound in self.expressions_registry.bounds],
            upper_bounds=[bound[1] for bound in self.expressions_registry.bounds],
            gradient=[],
            hessian=[[]],
            bhhh=[[]],
            null_log_likelihood=null_log_likelihood,
            initial_log_likelihood=None,
            final_log_likelihood=f_g_h_b.function,
            data_name=self.model_elements.database.name,
            sample_size=self.model_elements.sample_size,
            number_of_observations=self.model_elements.number_of_observations,
            monte_carlo=self.expressions_registry.requires_draws,
            number_of_draws=int(self.model_elements.draws_management.number_of_draws),
            types_of_draws=self.model_elements.draws_management.draw_types,
            number_of_excluded_data=self.model_elements.database.number_of_excluded_data,
            draws_processing_time=self.model_elements.draws_management.processing_time,
            optimization_messages=clean_optimization_messages,
            convergence=algorithm_results.convergence,
            bootstrap=[],
            bootstrap_time=None,
            second_derivatives_mode=self.second_derivatives_mode.value,
            seed=int(self.seed),
        )
        return EstimationResults(raw_estimation_results=raw_estimation_results)

    def estimate_catalog(
        self,
        selected_configurations: set[Configuration] = None,
        quick_estimate: bool = False,
        run_bootstrap: bool = False,
    ) -> dict[str, EstimationResults]:
        """Estimate all or selected versions of a model with Catalog's,
        corresponding to multiple specifications.

        :param selected_configurations: set of configurations. If
            None, all configurations are considered.
        :param quick_estimate: if True, the final statistics are not calculated.
        :param run_bootstrap: if True, bootstrapping is applied.
        :return: object containing the estimation results associated
            with the name of each specification, as well as a
            description of each configuration

        """
        if self.short_names is None:
            self.short_names = ModelNames(prefix=self.modelName)

        if self.log_like is None:
            raise BiogemeError('No log likelihood function has been specified')

        central_controller = CentralController(
            expression=self.log_like,
            maximum_number_of_configurations=self.biogeme_parameters.get_value(
                'maximum_number_catalog_expressions'
            ),
        )
        if selected_configurations is None:
            number_of_specifications = central_controller.number_of_configurations()
            logger.info(f'Estimating {number_of_specifications} models.')

            if (
                number_of_specifications is None
                or number_of_specifications > self.maximum_number_catalog_expressions
            ):
                error_msg = (
                    f'There are too many [{number_of_specifications}] different '
                    f'specifications for the log likelihood function. This is '
                    f'above the maximum number: '
                    f'{self.maximum_number_catalog_expressions}. Simplify '
                    f'the specification, change the value of the parameter '
                    f'maximum_number_catalog_expressions, or consider using '
                    f'the AssistedSpecification object in the "biogeme.assisted" '
                    f'module.'
                )
                raise ValueOutOfRange(error_msg)

            the_iterator = SelectedConfigurationsIterator(
                the_central_controller=central_controller
            )
        else:
            the_iterator = SelectedConfigurationsIterator(
                the_central_controller=central_controller,
                selected_configurations=selected_configurations,
            )
        configurations = {}
        for config in the_iterator:
            config_id = config.get_string_id()
            b = self.__class__.from_configuration(
                config_id=config_id,
                multiple_expression=self.log_like,
                database=self.database,
                user_notes=self.user_notes,
                parameters=self.biogeme_parameters,
            )
            b.model_name = self.short_names(config_id)
            results = (
                b.quick_estimate()
                if quick_estimate
                else b.estimate_or_load(run_bootstrap=run_bootstrap)
            )
            configurations[config_id] = results

        return configurations

    def validate(
        self,
        estimation_results: EstimationResults,
        slices: int,
        groups: str | None = None,
    ) -> list[ValidationResult]:
        """
        Perform out-of-sample validation of the model.

        The validation procedure operates by dividing the dataset into a number of slices.
        For each slice:

          - The slice is used as the validation set.
          - The remaining data forms the estimation set.
          - The model is re-estimated on the estimation set.
          - The model is applied to the validation set to compute the log likelihood.

        :param estimation_results: Estimation results obtained from the full dataset.
        :param slices: Number of data splits to create for cross-validation.
        :param groups: Optional column name used to group data entries (e.g., panel data). If provided, splitting preserves groups.

        :return: List of validation results, one for each data slice.
        :raises BiogemeError: If the dataset is structured as panel data and incompatible with validation.
        """
        # For some reason, the self.optimization_parameters cannot be used as such in the function call below.
        # I have no clue why.
        parameters = self.optimization_parameters
        parameters['calculating_second_derivatives'] = (
            self.biogeme_parameters.get_value(name='calculating_second_derivatives')
        )
        return cross_validate_model(
            the_algorithm=self._algorithm_configuration(),
            modeling_elements=self.model_elements,
            parameters=parameters,
            starting_values=estimation_results.get_beta_values(),
            slices=slices,
            numerically_safe=self.numerically_safe,
            groups=groups,
        )

    def _algorithm_configuration(self) -> OptimizationAlgorithm:
        configured_algorithm = self.biogeme_parameters.get_value(
            'optimization_algorithm'
        )
        effective_algorithm = (
            'simple_bounds'
            if configured_algorithm == 'automatic'
            else configured_algorithm
        )
        return algorithms.get(effective_algorithm)

    def simulate_bayesian(
        self,
        bayesian_estimation_results: BayesianResults,
        lower_quantile: float = 0.025,
        upper_quantile: float = 0.975,
        percentage_of_draws_to_use: float = 10.0,
    ) -> pd.DataFrame:
        """
        Simulate all formulas in self.formulas over posterior draws and
        summarize them per observation.

        For each observation and each simulation formula, this returns the
        mean, lower_quantile and upper_quantile across the selected
        posterior draws.
        """
        if percentage_of_draws_to_use <= 0:
            error_msg = f'Percentage must be positive, not {percentage_of_draws_to_use}'
            raise BiogemeError(error_msg)
        if percentage_of_draws_to_use > 100:
            warning_msg = f'Percentage cannot exceed 100. The value of 100 is assumed instead of {percentage_of_draws_to_use}.'
            logger.warning(warning_msg)
            percentage_of_draws_to_use = 100.0

        total_draws = int(bayesian_estimation_results.posterior_draws)
        number_of_draws_to_use = int(
            np.ceil(total_draws * percentage_of_draws_to_use / 100.0)
        )
        if number_of_draws_to_use <= 0:
            raise BiogemeError(
                'No posterior draws selected for simulation. '
                'Check percentage_of_draws_to_use and posterior_draws.'
            )
        if number_of_draws_to_use < 100:
            ideal_percentage = int(np.ceil(10_000 / total_draws))
            warning_msg = (
                f'Bayesian simulation performed with {percentage_of_draws_to_use}% of the draws, that is '
                f'{number_of_draws_to_use}/{total_draws} draws. It is advised to use at least 100 draws. You may want to adjust the parameter "percentage_of_draws_to_use={ideal_percentage}"'
            )
            logger.warning(warning_msg)
        else:
            info_msg = (
                f'Bayesian simulation performed with {percentage_of_draws_to_use}% of the draws, that is '
                f'{number_of_draws_to_use}/{total_draws} draws. Adjust the parameter "percentage_of_draws_to_use" if you need a different number of draws.'
            )
            logger.info(info_msg)
        # Flatten posterior to (draw, parameter) DataFrame
        ds = az.extract(
            bayesian_estimation_results.idata,
            combined=True,  # chains × draws flattened into a single sample dim (if supported)
        )

        draws_df = ds.to_dataframe().reset_index(drop=True)

        # In case posterior_draws and len(draws_df) are not exactly aligned
        number_of_draws_to_use = min(number_of_draws_to_use, len(draws_df))

        # Evenly spaced draw indices
        idx = np.linspace(
            0,
            len(draws_df) - 1,
            number_of_draws_to_use,
            dtype=int,
        )

        all_simulations: list[pd.DataFrame] = []

        for draw_id in tqdm(idx):
            # Restrict to parameters that actually appear in the model
            beta_values = {
                name: draws_df.iloc[draw_id][name]
                for name in self.free_betas_names
                if name in draws_df.columns
            }

            sim_i = self.simulate(beta_values)

            # Keep track of which draw and which observation
            _INTERNAL_OBS_COL = '__biogeme_internal_obs_id__'
            _INTERNAL_DRAW_COL = '__biogeme_internal_draw_id__'
            sim_i = sim_i.copy()
            sim_i[_INTERNAL_DRAW_COL] = int(draw_id)
            sim_i[_INTERNAL_OBS_COL] = sim_i.index

            all_simulations.append(sim_i)

        all_simulations_df = pd.concat(all_simulations, ignore_index=True)

        # Names of formulas to summarize: keys of self.formulas
        formula_names = [
            name for name in self.formulas.keys() if name in all_simulations_df.columns
        ]
        if not formula_names:
            raise BiogemeError(
                'No simulation columns found in the results matching formula '
                f'names. Expected one of: {list(self.formulas.keys())}, '
                f'but found columns: {list(all_simulations_df.columns)}'
            )

        # Group by observation and compute summary stats for each formula
        grouped = all_simulations_df.groupby(_INTERNAL_OBS_COL)[formula_names]

        def _named_quantile_func(q: float):
            """Return a quantile function with a stable __name__ like 'q025'."""

            def _q(x):
                return float(np.quantile(x, q))

            # e.g. q=0.025 -> "q025", q=0.975 -> "q975"
            _q.__name__ = f'q{int(round(q * 1000)):03d}'
            return _q

        q_lower_fn = _named_quantile_func(lower_quantile)
        q_upper_fn = _named_quantile_func(upper_quantile)

        summary = grouped.agg(
            {
                col: [
                    'mean',
                    q_lower_fn,
                    q_upper_fn,
                ]
                for col in formula_names
            }
        )

        summary.columns = [
            f'{col}_{stat}' for col, stat in summary.columns.to_flat_index()
        ]

        return summary

    def simulate(self, the_beta_values: dict[str, float] | None) -> pd.DataFrame:
        """Evaluate all simulation formulas on each row of the database using the specified parameter values.

        :param the_beta_values: Dictionary mapping parameter names to values.
                                If None, an exception is raised. Use results.get_beta_values()
                                after estimation or provide explicit values.

        :return: A pandas DataFrame where each row corresponds to an observation in the database,
                 and each column corresponds to a simulation formula.

        :raises BiogemeError: If the_beta_values is None or if the number of parameters is incorrect.
        """
        if the_beta_values is None:
            current_beta_values = self.expressions_registry.free_betas
            err = (
                f'Contrarily to previous versions of Biogeme, '
                f'the values of Beta must '
                f'now be explicitly mentioned. If they have been estimated, they can be obtained from '
                f'results.get_beta_values(). If not, use the default values: {current_beta_values}'
            )
            raise BiogemeError(err)

        if not isinstance(the_beta_values, dict):
            error_msg = f'the_beta_values must be a dict, and not an object of type {type(the_beta_values)}'
            raise BiogemeError(error_msg)

        if self._simulation_evaluator is None:
            self._simulation_evaluator = MultiRowEvaluator(
                model_elements=self.model_elements,
                numerically_safe=self.numerically_safe,
                use_jit=self.use_jit,
            )

        results = self._simulation_evaluator.evaluate(the_beta_values)
        return results

    def confidence_intervals(
        self, beta_values: list[dict[str, float]], interval_size: float = 0.9
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Calculate confidence intervals on the simulated quantities


        :param beta_values: array of parameters values to be used in
               the calculations. Typically, it is a sample drawn from
               a distribution.
        :type beta_values: list(dict(str: float))

        :param interval_size: size of the reported confidence interval,
                    in percentage. If it is denoted by s, the interval
                    is calculated for the quantiles (1-s)/2 and
                    (1+s)/2. The default (0.9) corresponds to
                    quantiles for the confidence interval [0.05, 0.95].
        :type interval_size: float

        :return: two pandas data frames 'left' and 'right' with the
            same dimensions. Each row corresponds to a row in the
            database, and each column to a formula. 'left' contains the
            left value of the confidence interval, and 'right' the right
            value

            Example::

                # Read the estimation results from a file
                results = EstimationEResults.from_yaml_file(filename='my_model.yaml')
                # Retrieve the names of the betas parameters that have been
                # estimated
                betas = biogeme.freeBetaNames

                # Draw 100 realization of the distribution of the estimators
                b = results.getBetasForSensitivityAnalysis(betas, size=100)

                # Simulate the formulas using the nominal values
                simulatedValues = biogeme.simulate(beta_values)

                # Calculate the confidence intervals for each formula
                left, right = biogeme.confidenceIntervals(b, 0.9)

        :rtype: tuple of two Pandas dataframes.

        """
        list_of_results = []
        for b in tqdm(beta_values):
            r = self.simulate(b)
            list_of_results += [r]
        all_results = pd.concat(list_of_results)
        r = (1.0 - interval_size) / 2.0
        left = all_results.groupby(level=0).quantile(r)
        right = all_results.groupby(level=0).quantile(1.0 - r)
        return left, right

    def __str__(self) -> str:
        r = f'{self.model_name}: database [{self.model_elements.database.name}]'
        r += str(self.formulas)
        return r

    @deprecated_parameters({'beta': None})
    def check_derivatives(self, verbose: bool = False) -> CheckDerivativesResults:
        """Verifies the implementation of the derivatives.

        It compares the analytical version with the finite differences
        approximation.

        :param verbose: if True, the comparisons are reported. Default: False.

        :return: f, g, h, gdiff, hdiff where

            - f is the value of the function,
            - g is the analytical gradient,
            - h is the analytical hessian,
            - gdiff is the difference between the analytical and the
              finite differences gradient,
            - hdiff is the difference between the analytical and the
              finite differences hessian,

        """

        starting_values = (
            self.model_elements.expressions_registry.complete_dict_of_free_beta_values(
                the_betas={}
            )
        )

        the_log_likelihood: CallableExpression = function_from_compiled_formula(
            the_compiled_function=self.function_evaluator,
            the_betas=starting_values,
        )

        return check_derivatives(
            the_log_likelihood,
            np.asarray(
                self.model_elements.expressions_registry.list_of_free_betas_init_values
            ),
            self.model_elements.expressions_registry.free_betas_names,
            verbose,
        )
