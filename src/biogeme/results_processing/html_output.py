"""
Generates an HTML output

Michel Bierlaire
Wed Oct 2 16:10:54 2024
"""

import logging
import os
from datetime import datetime
from html import escape

import numpy as np

import biogeme.version as version
from biogeme.exceptions import BiogemeError

from ..parameters import Parameters
from .estimation_results import (
    EstimateVarianceCovariance,
    EstimationResults,
    calc_p_value,
    calculates_correlation_matrix,
)

logger = logging.getLogger(__name__)


def format_real_number(value: float) -> str:
    """Format a real number to be included in the HTML table"""

    formatted_value = f'{value:.3g}'
    return formatted_value


def get_html_header(estimation_results: EstimationResults) -> str:
    """Prepare the header for the HTML file, containing comments and the
    version of Biogeme.

    :return: string containing the header.
    """
    html = ''
    html += '<html>\n'
    html += '<head>\n'
    html += '<script src="http://transp-or.epfl.ch/biogeme/sorttable.js"></script>\n'
    html += '<meta http-equiv="Content-Type" content="text/html; charset=utf-8" />\n'
    if estimation_results.raw_estimation_results is None:
        html += '<p>No estimation result is available.</p>'
        return html
    html += (
        f'<title>{estimation_results.raw_estimation_results.model_name} - Report from '
        f'biogeme {version.get_version()} '
        f'[{version.versionDate}]</title>\n'
    )
    html += (
        '<meta name="keywords" content="biogeme, discrete choice, random utility">\n'
    )
    html += (
        f'<meta name="description" content="Report from '
        f'biogeme {version.get_version()} '
        f'[{version.versionDate}]">\n'
    )
    html += '<meta name="author" content="{bv.author}">\n'
    html += '<style type=text/css>\n'
    html += '.biostyle\n'
    html += '	{font-size:10.0pt;\n'
    html += '	font-weight:400;\n'
    html += '	font-style:normal;\n'
    html += '	font-family:Courier;}\n'
    html += '.boundstyle\n'
    html += '	{font-size:10.0pt;\n'
    html += '	font-weight:400;\n'
    html += '	font-style:normal;\n'
    html += '	font-family:Courier;\n'
    html += '        color:red}\n'
    html += '</style>\n'
    html += '</head>\n'
    html += '<body bgcolor="#ffffff">\n'
    return html


def get_html_footer() -> str:
    """Prepare the footer for the HTML file, containing comments and the
    version of Biogeme.
    """
    html = '</body>\n</html>'
    return html


def get_html_preamble(estimation_results: EstimationResults, file_name: str) -> str:
    """Generates the first part of the HTML, with the preamble information.

    :param estimation_results: estimation results
    :param file_name: name of the HTML file (used only for reporting)
    :return: HTML code
    """
    now = datetime.now()
    html = version.get_html()
    html += f'<p>This file has automatically been generated on {now}</p>\n'
    if estimation_results.raw_estimation_results is None:
        html += '<p>No estimation result is available.</p>'
        return html
    html += '<table>\n'
    html += (
        f'<tr class=biostyle><td align=right>'
        f'<strong>Report file</strong>:	</td>'
        f'<td>{file_name}</td></tr>\n'
    )
    html += (
        f'<tr class=biostyle><td align=right>'
        f'<strong>Database name</strong>:	</td>'
        f'<td>{estimation_results.raw_estimation_results.data_name}</td></tr>\n'
    )
    html += '</table>\n'

    if not estimation_results.algorithm_has_converged:
        html += '<h2>Algorithm failed to converge</h2>\n'
        html += (
            '<p>It seems that the optimization algorithm did not converge. '
            'Therefore, the results below do not correspond to the maximum '
            'likelihood estimator. Check the specification of the model, '
            'or the criteria for convergence of the algorithm. </p>'
        )
    identification_threshold = Parameters().get_value('identification_threshold')
    try:
        if np.abs(estimation_results.smallest_eigenvalue) <= identification_threshold:
            html += '<h2>Warning: identification issue</h2>\n'
            html += (
                f'<p>The second derivatives matrix is close to singularity. '
                f'The smallest eigenvalue is '
                f'{np.abs(estimation_results.smallest_eigenvalue):.3g}. This warning is '
                f'triggered when it is smaller than the parameter '
                f'<code>identification_threshold</code>='
                f'{identification_threshold}.</p>'
                f'<p>Variables involved:'
            )
            html += '<table>'
            for i, ev in enumerate(estimation_results.smallest_eigenvector):
                if np.abs(ev) > identification_threshold:
                    html += (
                        f'<tr><td>{ev:.3g}</td>'
                        f'<td> *</td>'
                        f'<td> {estimation_results.beta_names[i]}</td></tr>\n'
                    )
            html += '</table>'
            html += '</p>\n'
    except BiogemeError:
        html += '<h2>Warning: second derivatives matrix not available.</h2>\n'
        html += '<p>The second derivatives matrix has not been calculated. The statistics requiring '
        html += 'it have been generated using the BHHH matrix or the bootstrap samples (if available).</p>'

    if estimation_results.user_notes is not None:
        # User notes
        html += (
            f'<blockquote style="border: 2px solid #666; '
            f'padding: 10px; background-color:'
            f' #ccc;">{estimation_results.user_notes}</blockquote>'
        )
    return html


def get_html_general_statistics(estimation_results: EstimationResults) -> str:
    """Get the general statistics coded in HTML

    :return: HTML code
    """

    html = '<table border="0">\n'
    statistics = estimation_results.get_general_statistics()
    for description, value in statistics.items():
        if value is not None:
            html += (
                f'<tr class=biostyle><td align=right >'
                f'<strong>{description}</strong>: </td> '
                f'<td>{value}</td></tr>\n'
            )
    for key, value in estimation_results.optimization_messages.items():
        if key in (
            'Relative projected gradient',
            'Relative change',
            'Relative gradient',
        ):
            html += (
                f'<tr class=biostyle><td align=right >'
                f'<strong>{key}</strong>: </td> '
                f'<td>{value:.7g}</td></tr>\n'
            )
        else:
            html += (
                f'<tr class=biostyle><td align=right >'
                f'<strong>{key}</strong>: </td> '
                f'<td>{value}</td></tr>\n'
            )

    html += '</table>\n'
    return html


def get_html_one_parameter(
    estimation_results: EstimationResults,
    parameter_index: int,
    variance_covariance_type: EstimateVarianceCovariance,
    parameter_number=None,
    parameter_name=None,
    variance_covariance_matrix: np.ndarray | None = None,
):
    """Generate the HTML code for one row of the table of the estimated parameters.

    :param estimation_results: estimation results.
    :param parameter_index: index of the parameter
    :param variance_covariance_type: type of variance-covariance estimate to be used.
    :param parameter_number: number of the parameter to report. If None, it is the index.
    :param parameter_name: name of the parameter to report. If None, taken from estimation results.
    :param variance_covariance_matrix: optional precomputed variance-covariance
        matrix. When provided, it avoids recomputing the matrix for this row.
    :return: HTML code for the row
    """
    if parameter_index < 0 or parameter_index >= len(estimation_results.beta_names):
        error_msg = f'Invalid parameter index {parameter_index}. Valid range: 0- {len(estimation_results.beta_names) - 1}'
        raise ValueError(error_msg)
    if parameter_number is None:
        parameter_number = parameter_index
    if parameter_name is None:
        parameter_name = estimation_results.beta_names[parameter_index]

    output = '<tr class=biostyle>'
    output += f'<td>{parameter_number}</td>'
    output += f'<td>{parameter_name}</td>'
    # Value
    value = estimation_results.get_parameter_value_from_index(
        parameter_index=parameter_index
    )
    output += f'<td>{format_real_number(value)}</td>'
    # std err
    if variance_covariance_matrix is None:
        std_err = estimation_results.get_parameter_std_err_from_index(
            parameter_index=parameter_index, estimate_var_covar=variance_covariance_type
        )
    else:
        variance = variance_covariance_matrix[parameter_index, parameter_index]
        if variance < 0:
            std_err = float(np.finfo(float).max)
        else:
            std_err = np.sqrt(variance)
    output += f'<td>{format_real_number(std_err)}</td>'
    # t-test against 0
    if std_err == 0:
        t_test = float(np.finfo(float).max)
    else:
        value = estimation_results.get_parameter_value_from_index(
            parameter_index=parameter_index
        )
        t_test = float(np.nan_to_num(value / std_err))
    output += f'<td>{format_real_number(t_test)}</td>'
    # p-value against 0
    p_value = calc_p_value(t_test)
    output += f'<td>{format_real_number(p_value)}</td>'
    if estimation_results.is_bound_active(
        parameter_name=estimation_results.beta_names[parameter_index]
    ):
        output += '<td>Active bound</td>'
    output += '</tr>'
    return output


def _get_html_estimated_parameters(
    estimation_results: EstimationResults,
    selected_parameters: list[str],
    renaming_parameters: dict[str, str] | None = None,
    sort_by_name: bool = False,
    variance_covariance_type: EstimateVarianceCovariance | None = None,
    variance_covariance_matrix: np.ndarray | None = None,
) -> str:
    """Generate the HTML table for a selected subset of estimated parameters.

    The function builds one table row for each parameter listed in
    ``selected_parameters``. The order follows ``estimation_results.beta_names``
    unless ``sort_by_name`` is True, in which case the rows are sorted according
    to the reported parameter names, after applying ``renaming_parameters`` when
    provided.

    :param estimation_results: estimation results containing the parameter
        estimates and their statistics.
    :param selected_parameters: names of the parameters to include in the table.
        Each name must appear in ``estimation_results.beta_names``.
    :param renaming_parameters: dictionary mapping original parameter names to
        the names to be reported in the table. Parameters not appearing in the
        dictionary keep their original names.
    :param sort_by_name: if True, sort the rows alphabetically by reported
        parameter name.
    :param variance_covariance_type: type of variance-covariance estimate used
        to compute standard errors, t-statistics, and p-values. If None, the
        default variance-covariance matrix of ``estimation_results`` is used.
    :param variance_covariance_matrix: optional precomputed variance-covariance
        matrix shared by all rows in the table.
    :return: HTML code for the table of selected estimated parameters.
    """
    variance_covariance_type = estimation_results.select_variance_covariance_type(
        variance_covariance_type
    )
    unknown_parameters = set(selected_parameters) - set(estimation_results.beta_names)
    if unknown_parameters:
        error_msg = (
            f'Unknown parameters requested in the HTML table: '
            f'{sorted(unknown_parameters)}'
        )
        raise ValueError(error_msg)
    selected_parameters_set = set(selected_parameters)
    if renaming_parameters is not None:
        # Verify that the renaming is well-defined.
        name_values = list(renaming_parameters.values())
        if len(name_values) != len(set(name_values)):
            warning_msg = (
                f'The new renaming assigns the same name for multiple parameters. It may not be the '
                f'desired action: {renaming_parameters}'
            )
            logger.warning(warning_msg)

    covar_header = str(variance_covariance_type)
    html = '<table border="1">\n'
    html += '<tr class=biostyle>'
    html += '<th>Id</th>'
    html += '<th>Name</th>'
    html += '<th>Value</th>'
    html += f'<th>{covar_header} std err.</th>'
    html += f'<th>{covar_header} t-stat.</th>'
    html += f'<th>{covar_header} p-value</th>'
    if estimation_results.is_any_bound_active():
        html += '<th></th>'
    html += '</tr>\n'

    rows = []
    for parameter_index, parameter_name in enumerate(estimation_results.beta_names):
        if parameter_name not in selected_parameters_set:
            continue
        name = (
            renaming_parameters.get(parameter_name)
            if renaming_parameters is not None
            else parameter_name
        )
        row_html = (
            get_html_one_parameter(
                estimation_results=estimation_results,
                parameter_index=parameter_index,
                variance_covariance_type=variance_covariance_type,
                parameter_number=parameter_index,
                parameter_name=name,
                variance_covariance_matrix=variance_covariance_matrix,
            )
            + '\n'
        )
        rows.append((parameter_index, name, row_html))

    if sort_by_name:
        rows.sort(key=lambda x: x[1])

    for _, _, row_html in rows:
        html += row_html
    html += '</table>'
    return html


def get_html_estimated_parameters(
    estimation_results: EstimationResults,
    group_of_parameters: dict[str, list[str]] = None,
    renaming_parameters: dict[str, str] | None = None,
    sort_by_name: bool = False,
    variance_covariance_type: EstimateVarianceCovariance | None = None,
    variance_covariance_matrix: np.ndarray | None = None,
) -> dict[str, str]:
    """Get the estimated parameters coded in HTML.

    The function returns one HTML table for each group of parameters. If no
    group is provided, a single table containing all estimated parameters is
    returned. If groups are provided, one table is generated for each group, and
    an additional table is generated for the parameters that do not belong to
    any group. A parameter may appear in several groups.

    :param estimation_results: estimation results.
    :param group_of_parameters: dictionary mapping the name of each group to the
        corresponding list of parameters. If None, all parameters are reported in
        a single table.
    :param renaming_parameters: a dict that suggests new names for some or all
        parameters.
    :param sort_by_name: if True, parameters are sorted alphabetically by name.
    :param variance_covariance_type: type of variance-covariance estimate to be
        used.
    :return: dictionary mapping each group name to the corresponding HTML code.
        The key is an empty string when no grouping is requested.
    """
    all_parameters = estimation_results.beta_names
    variance_covariance_type = estimation_results.select_variance_covariance_type(
        variance_covariance_type
    )
    if variance_covariance_matrix is None:
        variance_covariance_matrix = estimation_results.get_variance_covariance_matrix(
            variance_covariance_type=variance_covariance_type
        )
    if group_of_parameters is None:
        return {
            '': _get_html_estimated_parameters(
                estimation_results=estimation_results,
                selected_parameters=all_parameters,
                renaming_parameters=renaming_parameters,
                sort_by_name=sort_by_name,
                variance_covariance_type=variance_covariance_type,
                variance_covariance_matrix=variance_covariance_matrix,
            )
        }

    html_tables = {}
    parameters_in_groups = set()
    for group_name, selected_parameters in group_of_parameters.items():
        parameters_in_groups.update(selected_parameters)
        html_tables[group_name] = _get_html_estimated_parameters(
            estimation_results=estimation_results,
            selected_parameters=selected_parameters,
            renaming_parameters=renaming_parameters,
            sort_by_name=sort_by_name,
            variance_covariance_type=variance_covariance_type,
            variance_covariance_matrix=variance_covariance_matrix,
        )

    remaining_parameters = [
        parameter_name
        for parameter_name in all_parameters
        if parameter_name not in parameters_in_groups
    ]
    if remaining_parameters:
        remaining_group_name = 'Other parameters'
        if remaining_group_name in html_tables:
            remaining_group_name = 'Other parameters not in groups'
        html_tables[remaining_group_name] = _get_html_estimated_parameters(
            estimation_results=estimation_results,
            selected_parameters=remaining_parameters,
            renaming_parameters=renaming_parameters,
            sort_by_name=sort_by_name,
            variance_covariance_type=variance_covariance_type,
            variance_covariance_matrix=variance_covariance_matrix,
        )

    return html_tables


def get_html_one_pair_of_parameters(
    estimation_results: EstimationResults,
    first_parameter_index: int,
    second_parameter_index: int,
    variance_covariance_type: EstimateVarianceCovariance,
    first_parameter_name=None,
    second_parameter_name=None,
    covariance_matrix: np.ndarray | None = None,
    correlation_matrix: np.ndarray | None = None,
) -> str:
    """Generate one row of the HTML table of the correlation data for estimated parameters.

    :param estimation_results: estimation results.
    :param first_parameter_index: index of the first parameter
    :param second_parameter_index: index of the second parameter
    :param variance_covariance_type: type of variance-covariance estimate to be used.
    :param first_parameter_name: name of the parameter to report. If None, taken from estimation results.
    :param second_parameter_name: name of the parameter to report. If None, taken from estimation results.
    :param covariance_matrix: optional precomputed covariance matrix.
    :param correlation_matrix: optional precomputed correlation matrix.
    :return: one row of the table
    """
    if first_parameter_index < 0 or first_parameter_index >= len(
        estimation_results.beta_names
    ):
        error_msg = (
            f'Invalid parameter index {first_parameter_index}. Valid range: 0-'
            f' {len(estimation_results.beta_names) - 1}'
        )
        raise ValueError(error_msg)
    if second_parameter_index < 0 or second_parameter_index >= len(
        estimation_results.beta_names
    ):
        error_msg = (
            f'Invalid parameter index {second_parameter_index}. Valid range: 0-'
            f' {len(estimation_results.beta_names) - 1}'
        )
        raise ValueError(error_msg)

    if first_parameter_name is None:
        first_parameter_name = estimation_results.beta_names[first_parameter_index]
    if second_parameter_name is None:
        second_parameter_name = estimation_results.beta_names[second_parameter_index]

    if covariance_matrix is None:
        covariance_matrix = estimation_results.get_variance_covariance_matrix(
            variance_covariance_type=variance_covariance_type
        )
    if correlation_matrix is None:
        correlation_matrix = calculates_correlation_matrix(covariance=covariance_matrix)
    covariance = float(covariance_matrix[first_parameter_index, second_parameter_index])
    correlation = float(
        correlation_matrix[first_parameter_index, second_parameter_index]
    )
    t_test = estimation_results.calculate_test(
        first_parameter_index, second_parameter_index, covariance_matrix
    )
    p_value = calc_p_value(t_test)
    the_row = '<tr class=biostyle>'
    the_row += f'<td>{first_parameter_name}</td>'
    the_row += f'<td>{second_parameter_name}</td>'
    the_row += f'<td>{format_real_number(covariance)}</td>'
    the_row += f'<td>{format_real_number(correlation)}</td>'
    the_row += f'<td>{format_real_number(t_test)}</td>'
    the_row += f'<td>{format_real_number(p_value)}</td>'
    the_row += '</tr>'
    return the_row


def get_html_correlation_results(
    estimation_results: EstimationResults,
    variance_covariance_type: EstimateVarianceCovariance | None = None,
    involved_parameters: dict[str, str] | None = None,
    covariance_matrix: np.ndarray | None = None,
    correlation_matrix: np.ndarray | None = None,
) -> str:
    """Get the correlation results in an HTML format

    :param estimation_results: estimation results.
    :param variance_covariance_type: type of variance-covariance estimate to be used.
    :param involved_parameters: a dict that identifies the parameters to involve, as assign them with a name for the
        reporting.
    :param covariance_matrix: optional precomputed covariance matrix shared by
        all rows in the table.
    :param correlation_matrix: optional precomputed correlation matrix shared by
        all rows in the table.
    :return: HTML code
    """
    variance_covariance_type = estimation_results.select_variance_covariance_type(
        variance_covariance_type
    )
    if covariance_matrix is None:
        covariance_matrix = estimation_results.get_variance_covariance_matrix(
            variance_covariance_type=variance_covariance_type
        )
    if correlation_matrix is None:
        correlation_matrix = calculates_correlation_matrix(covariance=covariance_matrix)
    covar_header = str(variance_covariance_type)

    if involved_parameters is None:
        list_of_parameters = {
            index: name for index, name in enumerate(estimation_results.beta_names)
        }
    else:
        list_of_parameters = {
            estimation_results.get_parameter_index(orig_name): new_name
            for orig_name, new_name in involved_parameters.items()
        }

    html = '<table border="1">\n'
    html += '<tr class=biostyle>'
    html += '<th>Coefficient 1</th>'
    html += '<th>Coefficient 2</th>'
    html += f'<th>{covar_header} covariance</th>'
    html += f'<th>{covar_header} correlation</th>'
    html += f'<th>{covar_header} t-test</th>'
    html += f'<th>{covar_header} p-value</th>'
    html += '</tr>'
    for first_parameter_index, first_parameter_name in list_of_parameters.items():
        for second_parameter_index, second_parameter_name in list_of_parameters.items():
            if first_parameter_index > second_parameter_index:
                the_row = get_html_one_pair_of_parameters(
                    estimation_results=estimation_results,
                    first_parameter_index=first_parameter_index,
                    second_parameter_index=second_parameter_index,
                    variance_covariance_type=variance_covariance_type,
                    first_parameter_name=first_parameter_name,
                    second_parameter_name=second_parameter_name,
                    covariance_matrix=covariance_matrix,
                    correlation_matrix=correlation_matrix,
                )
                html += the_row + '\n'
    html += '</table>'
    return html


def get_html_condition_number(estimation_results: EstimationResults) -> str:
    """Report the smallest and largest eigenvalues, and the condition number.

    :param estimation_results: estimation results
    :return: HTML code
    """
    html = f'<p>Smallest eigenvalue: {estimation_results.smallest_eigenvalue:.6g}</p>\n'
    html += f'<p>Largest eigenvalue: {estimation_results.largest_eigenvalue:.6g}</p>\n'
    html += f'<p>Condition number: {estimation_results.condition_number:.6g}</p>\n'
    return html


def _get_html_inference_provenance(
    estimation_results: EstimationResults,
    *,
    automatic_selection: bool,
) -> str:
    """Describe the covariance and Hessian methods used for standard errors.

    For bootstrap covariance, the description also reports how many stored
    refits converged, or notes that convergence status was not recorded for
    legacy results.

    :param estimation_results: Estimation results containing reporting provenance.
    :param automatic_selection: Whether the report used the default estimator.
    :return: HTML paragraph, or an empty string for older results without
        covariance provenance.
    """
    raw = estimation_results.raw_estimation_results
    if raw is None or raw.variance_covariance_type is None:
        return ''
    try:
        covariance_type = EstimateVarianceCovariance(raw.variance_covariance_type)
    except ValueError:
        covariance_type = None
        covariance_description = str(raw.variance_covariance_type)
    else:
        covariance_descriptions = {
            EstimateVarianceCovariance.RAO_CRAMER: (
                'Rao-Cramer covariance (inverse negative Hessian)'
            ),
            EstimateVarianceCovariance.ROBUST: 'robust sandwich covariance',
            EstimateVarianceCovariance.BOOTSTRAP: ('bootstrap empirical covariance'),
            EstimateVarianceCovariance.BHHH: 'BHHH covariance',
            EstimateVarianceCovariance.MURPHY_TOPEL: (
                'Murphy-Topel two-stage covariance'
            ),
        }
        covariance_description = covariance_descriptions[covariance_type]
        if covariance_type == EstimateVarianceCovariance.BOOTSTRAP:
            total_draws = len(raw.bootstrap) if raw.bootstrap is not None else 0
            if raw.bootstrap_convergence is None:
                covariance_description += (
                    f' ({total_draws} stored draws; convergence status not recorded)'
                )
            else:
                converged_draws = sum(
                    bool(flag) for flag in raw.bootstrap_convergence
                )
                covariance_description += (
                    f' ({converged_draws} converged refits out of '
                    f'{total_draws} stored)'
                )

    hessian_descriptions = {
        'analytical': 'analytical Hessian',
        'finite_differences': 'finite-difference Hessian',
        'never': 'no Hessian calculated (never)',
    }
    hessian_description = hessian_descriptions.get(
        raw.second_derivatives_mode,
        (
            raw.second_derivatives_mode.replace('_', ' ')
            if raw.second_derivatives_mode is not None
            else None
        ),
    )
    if not estimation_results.is_hessian_available:
        if raw.second_derivatives_mode == 'never':
            hessian_description = 'unavailable (second derivatives disabled)'
        elif raw.hessian_failure:
            if raw.second_derivatives_mode == 'analytical':
                hessian_description = (
                    'unavailable (analytical and finite-difference attempts failed)'
                )
            else:
                hessian_description = 'unavailable (finite differences failed)'
        else:
            hessian_description = 'unavailable'
    elif raw.hessian_failure and raw.second_derivatives_mode == 'finite_differences':
        hessian_description = 'finite-difference Hessian after analytical failure'
    if (
        automatic_selection
        and covariance_type == EstimateVarianceCovariance.BHHH
        and not estimation_results.is_hessian_available
    ):
        covariance_description = (
            f'Biogeme fell back to BHHH because the Hessian was {hessian_description}'
        )
    elif hessian_description is not None:
        covariance_description += f'; Hessian: {hessian_description}'
    return (
        f'<p><strong>Standard errors</strong>: {escape(covariance_description)}.</p>\n'
    )


def generate_html_file(
    estimation_results: EstimationResults,
    filename: str,
    overwrite=False,
    variance_covariance_type: EstimateVarianceCovariance | None = None,
    group_of_parameters: dict[str, list[str]] | None = None,
) -> None:
    """Generate an HTML file with the estimation results

    :param estimation_results: estimation results
    :param filename: name of the file
    :param overwrite: if True and the file exists, it is overwritten
    :param variance_covariance_type: select which type of variance-covariance matrix is used to generate the
        statistics. If None, the default available covariance estimator is used.
        An unavailable explicit bootstrap request falls back to that default
        with a warning.
    :param group_of_parameters: dictionary mapping section names to lists of
        parameter names. If None, all estimated parameters are reported in one
        table. If provided, one table is generated for each group, and another
        table is generated for parameters that do not appear in any group.
    """
    requested_covariance_type = variance_covariance_type
    variance_covariance_type = estimation_results.select_variance_covariance_type(
        variance_covariance_type
    )
    if not overwrite and os.path.exists(filename):
        raise FileExistsError(f"The file '{filename}' already exists.")

    with open(filename, 'w') as file:
        variance_covariance_matrix = estimation_results.get_variance_covariance_matrix(
            variance_covariance_type=variance_covariance_type
        )
        correlation_matrix = calculates_correlation_matrix(
            covariance=variance_covariance_matrix
        )
        header = get_html_header(estimation_results=estimation_results)
        preamble = get_html_preamble(
            estimation_results=estimation_results, file_name=filename
        )
        general_statistics = get_html_general_statistics(
            estimation_results=estimation_results
        )
        inference_provenance = _get_html_inference_provenance(
            estimation_results=estimation_results,
            automatic_selection=requested_covariance_type != variance_covariance_type,
        )
        parameters: dict[str, str] = get_html_estimated_parameters(
            estimation_results=estimation_results,
            group_of_parameters=group_of_parameters,
            sort_by_name=True,
            variance_covariance_type=variance_covariance_type,
            variance_covariance_matrix=variance_covariance_matrix,
        )
        correlation_results = get_html_correlation_results(
            estimation_results=estimation_results,
            variance_covariance_type=variance_covariance_type,
            covariance_matrix=variance_covariance_matrix,
            correlation_matrix=correlation_matrix,
        )

        footer = get_html_footer()

        print(header, file=file)
        print(preamble, file=file)
        print('<h1>Estimation report</h1>', file=file)
        print(general_statistics, file=file)
        if inference_provenance:
            print(inference_provenance, file=file, end='')
        print('<h1>Estimated parameters</h1>', file=file)
        for group_name, table_html in parameters.items():
            if group_name:
                print(f'<h3>{group_name}</h3>', file=file)
            print(table_html, file=file)
        print('<h2>Correlation of coefficients</h2>', file=file)
        print(correlation_results, file=file)
        try:
            condition_number = get_html_condition_number(
                estimation_results=estimation_results
            )
            print(condition_number, file=file)
        except BiogemeError:
            ...
        print(footer, file=file)
    logger.info(f'File {filename} has been generated.')
