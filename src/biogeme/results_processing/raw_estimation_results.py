"""
Implementation of classes containing the estimation results.

Michel Bierlaire
Sun Sep 29 16:54:42 2024
"""

import logging
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from yaml import (
    SafeLoader,
    add_constructor,
    add_representer,
    dump,
    load,
)

from biogeme.tools import safe_deserialize_array
from biogeme.tools.yaml import (
    check_for_invalid_yaml_values,
    contains_python_tags,
    timedelta_constructor,
    timedelta_representer,
)
from biogeme.version import get_version, versionDate

logger = logging.getLogger(__name__)


@dataclass
class RawEstimationResults:
    """Data class containing the unprocessed estimation results.

    The object must remain simple and contain no method so that it can be
    serialized easily. Optional provenance fields identify the second-derivative
    method used during estimation, the covariance estimator selected for
    reporting, the random seed, sequential-estimation provenance, and the
    Murphy--Topel covariance decomposition. They default to ``None`` when
    loading files written before these fields were introduced.

    ``bootstrap_complete`` records only that all requested bootstrap refits
    returned and were stored. It does not imply that the refits converged.
    ``bootstrap_convergence`` stores the optimizer convergence flag for each
    stored bootstrap draw; it is ``None`` for results written before the field
    was introduced.
    """

    model_name: str
    user_notes: str
    beta_names: list[str]
    beta_values: list[float]
    lower_bounds: list[float]
    upper_bounds: list[float]
    gradient: list[float] | None
    hessian: list[list[float]] | None
    bhhh: list[list[float]] | None
    null_log_likelihood: float
    initial_log_likelihood: float | None
    final_log_likelihood: float
    data_name: str
    sample_size: int
    number_of_observations: int
    monte_carlo: bool
    number_of_draws: int
    types_of_draws: dict[str, str]
    number_of_excluded_data: int
    draws_processing_time: timedelta
    optimization_messages: dict[str, Any]
    convergence: bool
    bootstrap: list[list[float]]
    bootstrap_time: timedelta | None
    optimization_complete: bool = True
    gradient_bhhh_complete: bool = True
    hessian_complete: bool = True
    bootstrap_complete: bool = True
    bootstrap_convergence: list[bool] | None = None
    analytical_hessian_mode: str | None = None
    hessian_parameter_block_size: int | None = None
    hessian_observation_batch_size: int | None = None
    murphy_topel: list[list[float]] | None = None
    murphy_topel_metadata: dict[str, Any] | None = None
    second_derivatives_mode: str | None = None
    variance_covariance_type: str | None = None
    murphy_topel_naive_covariance: list[list[float]] | None = None
    murphy_topel_first_stage_correction: list[list[float]] | None = None
    murphy_topel_cross_term_correction: list[list[float]] | None = None
    seed: int | None = None
    sequential_metadata: dict[str, Any] | None = None
    hessian_failure: str | None = None


# Register the custom handlers with PyYAML
add_representer(timedelta, timedelta_representer)
add_constructor('tag:yaml.org,2002:str', timedelta_constructor)


# To serialize the RawEstimationResults instance to a YAML file
def serialize_to_yaml(data: RawEstimationResults, filename: str) -> None:
    """Dump the data in an ASCII file

    :param data: raw estimation results
    :param filename: name of the file
    """
    dict_data = asdict(data)
    check_for_invalid_yaml_values(dict_data)
    # Convert to YAML string
    yaml_string = dump(dict_data)

    # Check for unsafe Python-specific tags
    if contains_python_tags(yaml_string):
        raise ValueError(
            f'The YAML output [{yaml_string}] contains unsafe Python object tags. Aborting serialization of {filename}.'
        )

    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            dir=destination.parent,
            prefix=f'.{destination.name}.',
            suffix='.tmp',
            delete=False,
        ) as file:
            temporary_name = file.name
            now = datetime.now()
            print(
                f'# File {filename} has automatically been generated on {now}',
                file=file,
            )
            print(f'# biogeme {get_version()} [{versionDate}]\n', file=file)
            file.write(yaml_string)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, destination)
    finally:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
    logger.info(f'File {filename} has been generated.')


# To deserialize the RawEstimationResults instance from a YAML file
def deserialize_from_yaml(filename: str) -> RawEstimationResults:
    """Restore data from a YAML file

    :param filename: name of the file
    :return: raw estimation results
    """
    with open(filename, 'r') as file:
        data = load(file, Loader=SafeLoader)
    bootstrap_time = (
        timedelta(seconds=float(data['bootstrap_time']))
        if data['bootstrap_time'] is not None
        else None
    )
    if data['optimization_messages'] is not None:
        if 'Optimization time' in data['optimization_messages']:
            optimization_time = timedelta(
                seconds=float(data['optimization_messages']['Optimization time'])
            )
            data['optimization_messages']['Optimization time'] = optimization_time
    return RawEstimationResults(
        model_name=data['model_name'],
        user_notes=data['user_notes'],
        beta_names=list(data['beta_names']),
        beta_values=list(data['beta_values']),
        lower_bounds=data['lower_bounds'],
        upper_bounds=data['upper_bounds'],
        gradient=(
            None
            if data['gradient'] is None
            else safe_deserialize_array(data['gradient'])
        ),
        hessian=(
            None if data['hessian'] is None else safe_deserialize_array(data['hessian'])
        ),
        bhhh=(None if data['bhhh'] is None else safe_deserialize_array(data['bhhh'])),
        null_log_likelihood=data['null_log_likelihood'],
        initial_log_likelihood=data['initial_log_likelihood'],
        final_log_likelihood=data['final_log_likelihood'],
        data_name=data['data_name'],
        sample_size=data['sample_size'],
        number_of_observations=data['number_of_observations'],
        monte_carlo=data['monte_carlo'],
        number_of_draws=data['number_of_draws'],
        types_of_draws=data['types_of_draws'],
        number_of_excluded_data=data['number_of_excluded_data'],
        draws_processing_time=timedelta(seconds=float(data['draws_processing_time'])),
        optimization_messages=data['optimization_messages'],
        convergence=data['convergence'],
        bootstrap=data['bootstrap'],
        bootstrap_time=bootstrap_time,
        optimization_complete=data.get('optimization_complete', True),
        gradient_bhhh_complete=data.get('gradient_bhhh_complete', True),
        hessian_complete=data.get('hessian_complete', True),
        bootstrap_complete=data.get('bootstrap_complete', True),
        bootstrap_convergence=(
            None
            if data.get('bootstrap_convergence') is None
            else [bool(flag) for flag in data['bootstrap_convergence']]
        ),
        analytical_hessian_mode=data.get('analytical_hessian_mode'),
        hessian_parameter_block_size=data.get('hessian_parameter_block_size'),
        hessian_observation_batch_size=data.get('hessian_observation_batch_size'),
        murphy_topel=data.get('murphy_topel'),
        murphy_topel_metadata=data.get('murphy_topel_metadata'),
        second_derivatives_mode=data.get('second_derivatives_mode'),
        variance_covariance_type=data.get('variance_covariance_type'),
        murphy_topel_naive_covariance=data.get('murphy_topel_naive_covariance'),
        murphy_topel_first_stage_correction=data.get(
            'murphy_topel_first_stage_correction'
        ),
        murphy_topel_cross_term_correction=data.get(
            'murphy_topel_cross_term_correction'
        ),
        seed=data.get('seed'),
        sequential_metadata=data.get('sequential_metadata'),
        hessian_failure=data.get('hessian_failure'),
    )
