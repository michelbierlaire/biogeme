import os
import unittest
from datetime import timedelta
from unittest.mock import patch

import numpy as np

from biogeme.results_processing import (
    EstimateVarianceCovariance,
    EstimationResults,
    RawEstimationResults,
    format_real_number,
    generate_html_file,
    get_html_condition_number,
    get_html_correlation_results,
    get_html_estimated_parameters,
    get_html_footer,
    get_html_general_statistics,
    get_html_header,
    get_html_preamble,
    html_output,
)
from biogeme.version import get_version, versionDate


class TestHTMLGeneration(unittest.TestCase):
    def setUp(self):
        # Setting up real estimation results using RawEstimationResults
        raw_estimation = RawEstimationResults(
            model_name='test_model',
            user_notes='user notes',
            beta_names=['beta1', 'beta2'],
            beta_values=[1.2, 1.3],
            lower_bounds=[-10, -11],
            upper_bounds=[None, 23],
            gradient=[0.001, -0.002],
            hessian=[[1, 2], [3, 4]],
            bhhh=[[10, 20], [30, 40]],
            null_log_likelihood=-1000,
            initial_log_likelihood=-2000,
            final_log_likelihood=-500,
            data_name='test_data',
            sample_size=1234,
            number_of_observations=987,
            monte_carlo=True,
            number_of_draws=10_000,
            types_of_draws={'var1': 'UNIFORM'},
            number_of_excluded_data=10,
            draws_processing_time=timedelta(seconds=10),
            optimization_messages={'Diagnostic': 'test'},
            convergence=False,
            bootstrap=[[1.0, 1.0], [2.0, 2.0]],
            bootstrap_time=timedelta(seconds=20),
        )

        self.estimation_results = EstimationResults(
            raw_estimation_results=raw_estimation
        )

    def test_format_real_number(self):
        self.assertEqual(format_real_number(123456.789), '1.23e+05')
        self.assertEqual(format_real_number(0.000123), '0.000123')

    def test_get_html_header(self):
        result = get_html_header(self.estimation_results)
        self.assertIn('<html>', result)
        self.assertIn('<title>test_model', result)
        self.assertIn(f'Report from biogeme {get_version()} [{versionDate}]', result)

    def test_get_html_footer(self):
        result = get_html_footer()
        self.assertEqual(result, '</body>\n</html>')

    def test_get_html_preamble(self):
        result = get_html_preamble(self.estimation_results, 'testfile.html')
        self.assertIn('testfile.html', result)
        self.assertIn('test_data', result)
        self.assertIn('Algorithm failed to converge', result)

    def test_get_html_general_statistics(self):
        result = get_html_general_statistics(self.estimation_results)
        self.assertIn('<strong>Final log likelihood</strong>', result)
        self.assertIn('<strong>Number of draws</strong>', result)
        self.assertIn('<strong>Sample size</strong>', result)

    def test_robust_variance_covariance_uses_one_hessian_inverse(self):
        with patch(
            'biogeme.results_processing.estimation_results.pinv',
            wraps=np.linalg.pinv,
        ) as pseudo_inverse:
            _ = self.estimation_results.robust_variance_covariance_matrix

        self.assertEqual(pseudo_inverse.call_count, 1)

    def test_get_html_estimated_parameters(self):
        result = get_html_estimated_parameters(
            self.estimation_results,
            variance_covariance_type=EstimateVarianceCovariance.ROBUST,
        )
        self.assertIn('', result)
        self.assertNotIn('Estimated parameters', result)

        table = result['']
        self.assertIn('<th>Name</th>', table)
        self.assertIn('<td>beta1</td>', table)
        self.assertIn('<td>beta2</td>', table)
        self.assertIn('<td>1.2</td>', table)

    def test_get_html_estimated_parameters_with_murphy_topel(self):
        self.estimation_results.raw_estimation_results.murphy_topel = [
            [4.0, 1.0],
            [1.0, 9.0],
        ]

        result = get_html_estimated_parameters(
            self.estimation_results,
            variance_covariance_type=EstimateVarianceCovariance.MURPHY_TOPEL,
        )

        self.assertIn('Murphy-Topel', result[''])
        self.assertIn('<td>beta1</td>', result[''])
        self.assertIn('<td>2</td>', result[''])
        self.assertIn('<td>3</td>', result[''])

    def test_get_html_estimated_parameters_reuses_precomputed_matrix(self):
        variance_covariance_type = EstimateVarianceCovariance.ROBUST
        variance_covariance_matrix = (
            self.estimation_results.get_variance_covariance_matrix(
                variance_covariance_type=variance_covariance_type
            )
        )
        without_precomputation = get_html_estimated_parameters(
            self.estimation_results,
            variance_covariance_type=variance_covariance_type,
        )
        with_precomputation = get_html_estimated_parameters(
            self.estimation_results,
            variance_covariance_type=variance_covariance_type,
            variance_covariance_matrix=variance_covariance_matrix,
        )

        self.assertEqual(with_precomputation, without_precomputation)

    def test_bootstrap_request_falls_back_to_available_default(self):
        self.estimation_results.raw_estimation_results.bootstrap_complete = False

        result = get_html_estimated_parameters(
            self.estimation_results,
            variance_covariance_type=EstimateVarianceCovariance.BOOTSTRAP,
        )

        self.assertIn('Robust std err.', result[''])
        self.assertNotIn('Bootstrap std err.', result[''])

    def test_get_html_estimated_parameters_by_group(self):
        result = get_html_estimated_parameters(
            self.estimation_results,
            group_of_parameters={'First group': ['beta1']},
            variance_covariance_type=EstimateVarianceCovariance.ROBUST,
        )
        self.assertIsInstance(result, dict)
        self.assertIn('First group', result)
        self.assertIn('Other parameters', result)

        first_group_table = result['First group']
        self.assertIn('<td>beta1</td>', first_group_table)
        self.assertNotIn('<td>beta2</td>', first_group_table)

        other_parameters_table = result['Other parameters']
        self.assertNotIn('<td>beta1</td>', other_parameters_table)
        self.assertIn('<td>beta2</td>', other_parameters_table)

    def test_get_html_estimated_parameters_parameter_in_several_groups(self):
        result = get_html_estimated_parameters(
            self.estimation_results,
            group_of_parameters={
                'First group': ['beta1'],
                'Second group': ['beta1', 'beta2'],
            },
            variance_covariance_type=EstimateVarianceCovariance.ROBUST,
        )
        self.assertIn('First group', result)
        self.assertIn('Second group', result)
        self.assertNotIn('Other parameters', result)

        self.assertIn('<td>beta1</td>', result['First group'])
        self.assertNotIn('<td>beta2</td>', result['First group'])
        self.assertIn('<td>beta1</td>', result['Second group'])
        self.assertIn('<td>beta2</td>', result['Second group'])

    def test_get_html_condition_number(self):
        result = get_html_condition_number(self.estimation_results)
        self.assertIn('<p>Smallest eigenvalue', result)
        self.assertIn('<p>Largest eigenvalue', result)

    def test_get_html_correlation_results(self):
        result = get_html_correlation_results(
            self.estimation_results,
            variance_covariance_type=EstimateVarianceCovariance.ROBUST,
        )
        self.assertIn('<th>Coefficient 1</th>', result)
        self.assertIn('<th>Coefficient 2</th>', result)
        self.assertIn('<th>Robust covariance</th>', result)
        self.assertIn('<th>Robust correlation</th>', result)
        self.assertIn('<th>Robust t-test</th>', result)
        self.assertIn('<th>Robust p-value</th>', result)

    def test_get_html_correlation_results_reuses_precomputed_matrices(self):
        variance_covariance_type = EstimateVarianceCovariance.ROBUST
        covariance_matrix = self.estimation_results.get_variance_covariance_matrix(
            variance_covariance_type=variance_covariance_type
        )
        from biogeme.results_processing.html_output import (
            calculates_correlation_matrix,
        )

        correlation_matrix = calculates_correlation_matrix(covariance_matrix)
        without_precomputation = get_html_correlation_results(
            self.estimation_results,
            variance_covariance_type=variance_covariance_type,
        )
        with_precomputation = get_html_correlation_results(
            self.estimation_results,
            variance_covariance_type=variance_covariance_type,
            covariance_matrix=covariance_matrix,
            correlation_matrix=correlation_matrix,
        )

        self.assertEqual(with_precomputation, without_precomputation)

    def test_generate_html_file(self):
        filename = 'testfile.html'

        if os.path.exists(filename):
            os.remove(filename)

        generate_html_file(self.estimation_results, filename, overwrite=True)

        # Check that the file was created and contains HTML content
        self.assertTrue(os.path.exists(filename))

        with open(filename, 'r') as file:
            content = file.read()
            self.assertIn('<html>', content)
            self.assertIn('<h1>Estimation report</h1>', content)
            self.assertIn('<h1>Estimated parameters</h1>', content)
            self.assertNotIn('<h3>Estimated parameters</h3>', content)
            self.assertIn('<td>beta1</td>', content)
            self.assertIn('<td>beta2</td>', content)
            self.assertIn('<h2>Correlation of coefficients</h2>', content)
            self.assertIn('</html>', content)

        # Clean up by removing the file
        os.remove(filename)

    def test_generate_html_file_reports_inference_provenance(self):
        raw = self.estimation_results.raw_estimation_results
        raw.variance_covariance_type = 'Robust'
        raw.second_derivatives_mode = 'finite_differences'
        filename = 'testfile_inference_provenance.html'

        generate_html_file(
            self.estimation_results,
            filename,
            overwrite=True,
            variance_covariance_type=EstimateVarianceCovariance.ROBUST,
        )

        with open(filename) as file:
            content = file.read()
        self.assertIn('<strong>Standard errors</strong>', content)
        self.assertIn('robust sandwich covariance', content)
        self.assertIn('finite-difference Hessian', content)
        os.remove(filename)

    def test_generate_html_file_reports_bootstrap_convergence_provenance(self):
        raw = self.estimation_results.raw_estimation_results
        raw.bootstrap = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
        raw.bootstrap_convergence = [True, True, False]
        raw.second_derivatives_mode = 'analytical'
        filename = 'testfile_bootstrap_provenance.html'

        generate_html_file(
            self.estimation_results,
            filename,
            overwrite=True,
            variance_covariance_type=EstimateVarianceCovariance.BOOTSTRAP,
        )

        with open(filename) as file:
            content = file.read()
        self.assertIn('bootstrap empirical covariance', content)
        self.assertIn('2 converged refits out of 3 stored', content)
        os.remove(filename)

    def test_generate_html_file_reports_legacy_bootstrap_provenance(self):
        raw = self.estimation_results.raw_estimation_results
        raw.bootstrap_convergence = None
        raw.second_derivatives_mode = 'analytical'
        filename = 'testfile_legacy_bootstrap_provenance.html'

        generate_html_file(
            self.estimation_results,
            filename,
            overwrite=True,
            variance_covariance_type=EstimateVarianceCovariance.BOOTSTRAP,
        )

        with open(filename) as file:
            content = file.read()
        self.assertIn('2 stored draws; convergence status not recorded', content)
        os.remove(filename)

    def test_generate_html_file_reports_murphy_topel_provenance(self):
        raw = self.estimation_results.raw_estimation_results
        raw.murphy_topel = [[4.0, 1.0], [1.0, 9.0]]
        raw.second_derivatives_mode = 'analytical'
        filename = 'testfile_murphy_topel_provenance.html'

        generate_html_file(
            self.estimation_results,
            filename,
            overwrite=True,
            variance_covariance_type=EstimateVarianceCovariance.MURPHY_TOPEL,
        )

        with open(filename) as file:
            content = file.read()
        self.assertIn('Murphy-Topel two-stage covariance', content)
        self.assertIn('analytical Hessian', content)
        os.remove(filename)

    def test_generate_html_file_calculates_report_matrices_once(self):
        filename = 'testfile_matrix_calls.html'

        with (
            patch.object(
                self.estimation_results,
                'get_variance_covariance_matrix',
                wraps=self.estimation_results.get_variance_covariance_matrix,
            ) as get_variance_covariance_matrix,
            patch(
                'biogeme.results_processing.html_output.calculates_correlation_matrix',
                wraps=html_output.calculates_correlation_matrix,
            ) as calculates_correlation_matrix,
        ):
            generate_html_file(self.estimation_results, filename, overwrite=True)

        self.assertEqual(get_variance_covariance_matrix.call_count, 1)
        self.assertEqual(calculates_correlation_matrix.call_count, 1)
        os.remove(filename)

    def test_generate_html_file_with_parameter_groups(self):
        filename = 'testfile_groups.html'

        if os.path.exists(filename):
            os.remove(filename)

        generate_html_file(
            self.estimation_results,
            filename,
            overwrite=True,
            group_of_parameters={'First group': ['beta1']},
            variance_covariance_type=EstimateVarianceCovariance.ROBUST,
        )

        self.assertTrue(os.path.exists(filename))

        with open(filename, 'r') as file:
            content = file.read()
            self.assertIn('<h1>Estimated parameters</h1>', content)
            self.assertIn('<h3>First group</h3>', content)
            self.assertIn('<h3>Other parameters</h3>', content)

            first_group_position = content.index('<h3>First group</h3>')
            other_parameters_position = content.index('<h3>Other parameters</h3>')
            first_group_section = content[
                first_group_position:other_parameters_position
            ]
            correlation_position = content.index('<h2>Correlation of coefficients</h2>')
            other_parameters_section = content[
                other_parameters_position:correlation_position
            ]

            self.assertIn('<td>beta1</td>', first_group_section)
            self.assertNotIn('<td>beta2</td>', first_group_section)
            self.assertNotIn('<td>beta1</td>', other_parameters_section)
            self.assertIn('<td>beta2</td>', other_parameters_section)

        os.remove(filename)


if __name__ == '__main__':
    unittest.main()
