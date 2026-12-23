"""
Test the estimation results

Michel Bierlaire
Fri Oct 4 09:52:23 2024
"""

import copy
import unittest
from datetime import timedelta
from unittest.mock import MagicMock, patch

import numpy as np

from biogeme.exceptions import BiogemeError
from biogeme.results_processing import (
    EstimateVarianceCovariance,
    EstimationResults,
    RawEstimationResults,
    calc_p_value,
    get_pandas_estimated_parameters,
)


class TestEstimationResults(unittest.TestCase):
    def setUp(self):
        """Set up the test fixtures."""
        self.raw_results = RawEstimationResults(
            model_name='Test Model',
            user_notes='Test notes',
            beta_names=['beta1', 'beta2'],
            beta_values=[1.0, 1.5],
            lower_bounds=[0.0, 1.5],
            upper_bounds=[1.5, 2.5],
            gradient=[0.1, 0.2],
            hessian=[[-0.5, -0.2], [-0.2, -0.4]],
            bhhh=[[0.01, 0.02], [0.02, 0.03]],
            null_log_likelihood=-300.0,
            initial_log_likelihood=-200.0,
            final_log_likelihood=-150.0,
            data_name='Sample Data',
            sample_size=1000,
            number_of_observations=100,
            monte_carlo=False,
            number_of_draws=500,
            types_of_draws={'type1': 'UNIFORM'},
            number_of_excluded_data=10,
            draws_processing_time=timedelta(seconds=300),
            optimization_messages={'message': 'Optimization successful'},
            convergence=True,
            bootstrap=[[1.0, 2.0], [1.1, 2.1]],
            bootstrap_time=timedelta(seconds=100),
        )
        self.estimation_results = EstimationResults(self.raw_results)

    def test_empty(self):
        with self.assertRaises(BiogemeError):
            the_empty = EstimationResults(raw_estimation_results=None)

    def test_number_of_parameters(self):
        """Test the number_of_parameters property."""
        self.assertEqual(self.estimation_results.number_of_parameters, 2)

    def test_number_of_free_parameters(self):
        """Test the number_of_free_parameters property."""
        self.assertEqual(self.estimation_results.number_of_free_parameters, 1)

    def test_is_any_bound_active(self):
        """Test if any bound is active."""
        self.assertTrue(self.estimation_results.is_any_bound_active())

    def test_is_bound_active(self):
        """Test if a specific bound is active."""
        self.assertFalse(self.estimation_results.is_bound_active('beta1'))
        self.assertTrue(self.estimation_results.is_bound_active('beta2'))

    def test_akaike_information_criterion(self):
        """Test AIC calculation."""
        expected_aic = 2.0 * 2 - 2 * -150.0
        self.assertEqual(
            self.estimation_results.akaike_information_criterion, expected_aic
        )

    def test_bayesian_information_criterion(self):
        """Test BIC calculation."""
        expected_bic = -2.0 * -150.0 + 2 * np.log(1000)
        self.assertAlmostEqual(
            self.estimation_results.bayesian_information_criterion, expected_bic
        )

    def test_algorithm_has_converged(self):
        """Test if the algorithm has converged."""
        self.assertTrue(self.estimation_results.algorithm_has_converged)

    def test_variance_covariance_missing(self):
        """Test if the variance covariance matrix is missing."""
        self.assertFalse(self.estimation_results.variance_covariance_missing)

    def test_eigen_structure(self):
        """Test eigen structure calculation."""
        eigenvalues, eigenvectors = self.estimation_results.eigen_structure()
        self.assertEqual(len(eigenvalues), 2)
        self.assertEqual(eigenvectors.shape, (2, 2))

    def test_smallest_eigenvalue(self):
        """Test smallest eigenvalue calculation."""
        self.assertAlmostEqual(
            self.estimation_results.smallest_eigenvalue, 0.24384471871911698, places=7
        )

    def test_largest_eigenvalue(self):
        """Test largest eigenvalue calculation."""
        self.assertAlmostEqual(
            self.estimation_results.largest_eigenvalue, 0.6561552812808831, places=7
        )

    def test_condition_number(self):
        """Test condition number calculation."""
        expected_condition_number = (
            self.estimation_results.largest_eigenvalue
            / self.estimation_results.smallest_eigenvalue
        )
        self.assertAlmostEqual(
            self.estimation_results.condition_number, expected_condition_number
        )

    def test_rao_cramer_variance_covariance_matrix(self):
        """Test Rao-Cramer variance-covariance matrix calculation."""
        rao_cramer_matrix = (
            self.estimation_results.rao_cramer_variance_covariance_matrix
        )
        self.assertEqual(rao_cramer_matrix.shape, (2, 2))

    def test_likelihood_ratio_null(self):
        """Test likelihood ratio test against the null model."""
        expected_lr_null = -2 * (-300.0 - (-150.0))
        self.assertEqual(
            self.estimation_results.likelihood_ratio_null, expected_lr_null
        )

    def test_get_parameter_value(self):
        """Test parameter value retrieval."""
        self.assertEqual(self.estimation_results.get_parameter_value_from_index(1), 1.5)

    def test_get_parameter_t_test(self):
        """Test t-test calculation for a parameter."""
        t_value = self.estimation_results.get_parameter_t_test_from_index(
            parameter_index=0, estimate_var_covar=EstimateVarianceCovariance.RAO_CRAMER
        )
        self.assertAlmostEqual(np.abs(t_value), 0.632455532033676)
        t_value = self.estimation_results.get_parameter_t_test_from_index(
            parameter_index=0,
            estimate_var_covar=EstimateVarianceCovariance.RAO_CRAMER,
            target=2.0,
        )
        self.assertAlmostEqual(np.abs(t_value), 0.632455532033676)

    def test_get_parameter_p_value(self):
        """Test p-value calculation for a parameter."""
        p_value = self.estimation_results.get_parameter_p_value_from_index(
            0, EstimateVarianceCovariance.RAO_CRAMER
        )
        self.assertAlmostEqual(p_value, 0.5270892568655381)

    def test_calc_p_value(self):
        """Test the p-value calculation using calc_p_value function."""
        t_stat = 1.96
        p_value = calc_p_value(t_stat)
        self.assertAlmostEqual(p_value, 0.05, places=2)

    def test_likelihood_ratio_test(self):
        """Test likelihood ratio test between two models."""
        other_model = MagicMock(spec=EstimationResults)
        other_model.final_log_likelihood = -140.0
        other_model.number_of_parameters = 3

        # Mock the likelihood ratio function
        with patch(
            'biogeme.tools.likelihood_ratio.likelihood_ratio_test',
            return_value=('Pass', 2.0, 3.84),
        ):
            result = self.estimation_results.likelihood_ratio_test(other_model)
            self.assertEqual(result, ('Pass', 2.0, 3.84))

    def test_get_beta_values(self):
        """Test retrieval of beta values."""
        betas = self.estimation_results.get_beta_values()
        self.assertEqual(betas['beta1'], 1.0)

    def test_bootstrap_variance_covariance_matrix(self):
        """Test bootstrap variance-covariance matrix."""
        bootstrap_var_covar = (
            self.estimation_results.bootstrap_variance_covariance_matrix
        )
        self.assertEqual(bootstrap_var_covar.shape, (2, 2))

    def test_one_parameter_bootstrap_covariance_is_matrix(self):
        raw_results = RawEstimationResults(
            model_name='One parameter',
            user_notes='',
            beta_names=['beta1'],
            beta_values=[1.0],
            lower_bounds=[None],
            upper_bounds=[None],
            gradient=[0.0],
            hessian=[[-1.0]],
            bhhh=[[1.0]],
            null_log_likelihood=-100.0,
            initial_log_likelihood=-90.0,
            final_log_likelihood=-80.0,
            data_name='data',
            sample_size=100,
            number_of_observations=100,
            monte_carlo=False,
            number_of_draws=0,
            types_of_draws={},
            number_of_excluded_data=0,
            draws_processing_time=timedelta(seconds=0),
            optimization_messages={},
            convergence=True,
            bootstrap=[[1.0], [2.0], [3.0]],
            bootstrap_time=timedelta(seconds=1),
            bootstrap_convergence=[True, True, True],
        )
        results = EstimationResults(raw_results)

        matrix = results.bootstrap_variance_covariance_matrix

        self.assertEqual(matrix.shape, (1, 1))
        self.assertAlmostEqual(matrix[0, 0], 1.0)
        self.assertAlmostEqual(
            results.get_parameter_std_err_from_index(
                0, EstimateVarianceCovariance.BOOTSTRAP
            ),
            1.0,
        )

    def test_nonconverged_bootstrap_draws_are_excluded(self):
        self.raw_results.bootstrap = [
            [1.0, 2.0],
            [100.0, 200.0],
            [1.2, 2.2],
        ]
        self.raw_results.bootstrap_convergence = [True, False, True]
        results = EstimationResults(self.raw_results)

        with self.assertLogs(
            'biogeme.results_processing.estimation_results', level='WARNING'
        ) as logs:
            matrix = results.bootstrap_variance_covariance_matrix

        self.assertTrue(any('Excluded 1 non-converged' in msg for msg in logs.output))
        expected = np.cov(np.array([[1.0, 2.0], [1.2, 2.2]]), rowvar=False)
        np.testing.assert_allclose(matrix, expected)
        draws = results.get_betas_for_sensitivity_analysis(use_bootstrap=True)
        self.assertEqual(len(draws), 2)
        self.assertNotIn(100.0, [draw['beta1'] for draw in draws])

    def test_bootstrap_with_fewer_than_two_converged_draws_falls_back(self):
        self.raw_results.bootstrap = [
            [1.0, 2.0],
            [100.0, 200.0],
            [101.0, 201.0],
        ]
        self.raw_results.bootstrap_convergence = [True, False, False]
        results = EstimationResults(self.raw_results)

        self.assertFalse(
            results.is_variance_covariance_available(
                EstimateVarianceCovariance.BOOTSTRAP
            )
        )
        self.assertEqual(
            results.get_default_variance_covariance_matrix(),
            EstimateVarianceCovariance.ROBUST,
        )
        with self.assertLogs(
            'biogeme.results_processing.estimation_results', level='WARNING'
        ):
            selected = results.select_variance_covariance_type(
                EstimateVarianceCovariance.BOOTSTRAP
            )
        self.assertEqual(selected, EstimateVarianceCovariance.ROBUST)
        self.assertEqual(self.raw_results.variance_covariance_type, 'Robust')

    def test_legacy_bootstrap_without_convergence_flags_uses_all_draws(self):
        self.raw_results.bootstrap_convergence = None
        results = EstimationResults(self.raw_results)

        with self.assertLogs(
            'biogeme.results_processing.estimation_results', level='WARNING'
        ) as logs:
            matrix = results.bootstrap_variance_covariance_matrix

        self.assertTrue(
            any('convergence status is not recorded' in msg for msg in logs.output)
        )
        expected = np.cov(np.array(self.raw_results.bootstrap), rowvar=False)
        np.testing.assert_allclose(matrix, expected)

    def test_nonfinite_bootstrap_draws_are_unavailable(self):
        self.raw_results.bootstrap = [[1.0, 2.0], [np.nan, 2.1]]
        self.raw_results.bootstrap_convergence = [True, True]
        results = EstimationResults(self.raw_results)

        self.assertFalse(
            results.is_variance_covariance_available(
                EstimateVarianceCovariance.BOOTSTRAP
            )
        )
        with self.assertRaisesRegex(BiogemeError, 'bootstrap'):
            _ = results.bootstrap_variance_covariance_matrix

    def test_explicit_covariance_override_is_respected(self):
        self.raw_results.bootstrap_complete = False
        results = EstimationResults(self.raw_results)

        selected = results.select_variance_covariance_type(
            EstimateVarianceCovariance.RAO_CRAMER
        )

        self.assertEqual(selected, EstimateVarianceCovariance.RAO_CRAMER)
        self.assertEqual(self.raw_results.variance_covariance_type, 'Rao-Cramer')

    def test_murphy_topel_variance_covariance_and_standard_errors(self):
        self.raw_results.murphy_topel = [[4.0, 1.0], [1.0, 9.0]]

        matrix = self.estimation_results.get_variance_covariance_matrix(
            EstimateVarianceCovariance.MURPHY_TOPEL
        )

        np.testing.assert_array_equal(matrix, [[4.0, 1.0], [1.0, 9.0]])
        self.assertAlmostEqual(
            self.estimation_results.get_parameter_std_err_from_index(
                0, EstimateVarianceCovariance.MURPHY_TOPEL
            ),
            2.0,
        )
        self.assertAlmostEqual(
            self.estimation_results.get_parameter_std_err_from_index(
                1, EstimateVarianceCovariance.MURPHY_TOPEL
            ),
            3.0,
        )
        # A stored two-stage covariance is the safe default for this result.
        self.assertEqual(
            self.estimation_results.get_default_variance_covariance_matrix(),
            EstimateVarianceCovariance.MURPHY_TOPEL,
        )

    def test_murphy_topel_missing_does_not_fall_back(self):
        with self.assertRaisesRegex(BiogemeError, 'Murphy-Topel'):
            self.estimation_results.get_variance_covariance_matrix(
                EstimateVarianceCovariance.MURPHY_TOPEL
            )

    def test_murphy_topel_rejects_incompatible_matrix_shape(self):
        self.raw_results.murphy_topel = [[1.0]]
        with self.assertRaisesRegex(BiogemeError, 'Murphy-Topel'):
            EstimationResults(self.raw_results)

    def _raw_without_one_stage_derivatives(self):
        raw_results = copy.deepcopy(self.raw_results)
        raw_results.gradient = None
        raw_results.hessian = None
        raw_results.bhhh = None
        raw_results.gradient_bhhh_complete = False
        raw_results.hessian_complete = False
        raw_results.bootstrap = []
        raw_results.bootstrap_time = None
        raw_results.bootstrap_complete = False
        raw_results.murphy_topel = None
        return raw_results

    def test_rao_cramer_available_without_gradient_or_bhhh(self):
        raw_results = self._raw_without_one_stage_derivatives()
        raw_results.hessian = [[-0.5, -0.2], [-0.2, -0.4]]
        raw_results.hessian_complete = True
        results = EstimationResults(raw_results)

        self.assertTrue(
            results.is_variance_covariance_available(
                EstimateVarianceCovariance.RAO_CRAMER
            )
        )
        self.assertFalse(
            results.is_variance_covariance_available(EstimateVarianceCovariance.ROBUST)
        )
        self.assertFalse(
            results.is_variance_covariance_available(EstimateVarianceCovariance.BHHH)
        )
        self.assertEqual(
            results.get_default_variance_covariance_matrix(),
            EstimateVarianceCovariance.RAO_CRAMER,
        )
        self.assertFalse(results.variance_covariance_missing)
        np.testing.assert_allclose(
            results.get_variance_covariance_matrix(
                EstimateVarianceCovariance.RAO_CRAMER
            ),
            -np.linalg.pinv(np.asarray(raw_results.hessian)),
        )

    def test_murphy_topel_available_without_one_stage_derivatives(self):
        raw_results = self._raw_without_one_stage_derivatives()
        raw_results.murphy_topel = [[4.0, 1.0], [1.0, 9.0]]
        results = EstimationResults(raw_results)

        self.assertTrue(
            results.is_variance_covariance_available(
                EstimateVarianceCovariance.MURPHY_TOPEL
            )
        )
        self.assertEqual(
            results.get_default_variance_covariance_matrix(),
            EstimateVarianceCovariance.MURPHY_TOPEL,
        )
        self.assertFalse(results.variance_covariance_missing)
        np.testing.assert_array_equal(
            results.get_variance_covariance_matrix(None),
            raw_results.murphy_topel,
        )
        self.assertAlmostEqual(
            results.get_parameter_std_err_from_index(
                0, EstimateVarianceCovariance.MURPHY_TOPEL
            ),
            2.0,
        )
        np.testing.assert_array_equal(
            results.get_sub_variance_covariance_matrix(
                ['beta2'], EstimateVarianceCovariance.MURPHY_TOPEL
            ),
            [[9.0]],
        )

    def test_bootstrap_available_without_one_stage_derivatives(self):
        raw_results = self._raw_without_one_stage_derivatives()
        raw_results.bootstrap = [[1.0, 2.0], [1.1, 2.1]]
        raw_results.bootstrap_complete = True
        results = EstimationResults(raw_results)

        self.assertTrue(
            results.is_variance_covariance_available(
                EstimateVarianceCovariance.BOOTSTRAP
            )
        )
        self.assertEqual(
            results.get_default_variance_covariance_matrix(),
            EstimateVarianceCovariance.BOOTSTRAP,
        )
        self.assertFalse(results.variance_covariance_missing)
        self.assertEqual(
            results.get_variance_covariance_matrix(
                EstimateVarianceCovariance.BOOTSTRAP
            ).shape,
            (2, 2),
        )
        self.assertTrue(
            np.isfinite(
                results.get_parameter_std_err_from_index(
                    0, EstimateVarianceCovariance.BOOTSTRAP
                )
            )
        )
        self.assertEqual(
            results.get_sub_variance_covariance_matrix(
                ['beta1'], EstimateVarianceCovariance.BOOTSTRAP
            ).shape,
            (1, 1),
        )

    def test_incomplete_bootstrap_is_unavailable_and_falls_back(self):
        self.raw_results.bootstrap_complete = False

        self.assertFalse(
            self.estimation_results.is_variance_covariance_available(
                EstimateVarianceCovariance.BOOTSTRAP
            )
        )
        self.assertEqual(
            self.estimation_results.get_default_variance_covariance_matrix(),
            EstimateVarianceCovariance.ROBUST,
        )
        with self.assertRaisesRegex(BiogemeError, 'bootstrap'):
            _ = self.estimation_results.bootstrap_variance_covariance_matrix
        with self.assertLogs(
            'biogeme.results_processing.estimation_results', level='WARNING'
        ):
            selected = self.estimation_results.select_variance_covariance_type(
                EstimateVarianceCovariance.BOOTSTRAP
            )
        self.assertEqual(selected, EstimateVarianceCovariance.ROBUST)
        self.assertEqual(self.raw_results.variance_covariance_type, 'Robust')

    def test_reporting_selection_records_covariance_type(self):
        self.assertIsNone(self.raw_results.variance_covariance_type)

        selected = self.estimation_results.select_variance_covariance_type(
            EstimateVarianceCovariance.RAO_CRAMER
        )

        self.assertEqual(selected, EstimateVarianceCovariance.RAO_CRAMER)
        self.assertEqual(self.raw_results.variance_covariance_type, 'Rao-Cramer')

        self.raw_results.murphy_topel = [[4.0, 1.0], [1.0, 9.0]]
        selected = self.estimation_results.select_variance_covariance_type()
        self.assertEqual(selected, EstimateVarianceCovariance.MURPHY_TOPEL)
        self.assertEqual(self.raw_results.variance_covariance_type, 'Murphy-Topel')

    def test_single_bootstrap_draw_is_unavailable(self):
        self.raw_results.bootstrap = [[1.0, 2.0]]

        self.assertFalse(
            self.estimation_results.is_variance_covariance_available(
                EstimateVarianceCovariance.BOOTSTRAP
            )
        )
        self.assertEqual(
            self.estimation_results.get_default_variance_covariance_matrix(),
            EstimateVarianceCovariance.ROBUST,
        )
        with self.assertRaisesRegex(BiogemeError, 'bootstrap'):
            _ = self.estimation_results.bootstrap_variance_covariance_matrix

    def test_completion_flags_control_covariance_availability(self):
        raw_results = copy.deepcopy(self.raw_results)
        raw_results.gradient_bhhh_complete = False
        raw_results.bootstrap = []
        raw_results.bootstrap_time = None
        raw_results.bootstrap_complete = False
        results = EstimationResults(raw_results)

        self.assertFalse(
            results.is_variance_covariance_available(EstimateVarianceCovariance.BHHH)
        )
        self.assertFalse(
            results.is_variance_covariance_available(EstimateVarianceCovariance.ROBUST)
        )
        self.assertTrue(
            results.is_variance_covariance_available(
                EstimateVarianceCovariance.RAO_CRAMER
            )
        )
        self.assertEqual(
            results.get_default_variance_covariance_matrix(),
            EstimateVarianceCovariance.RAO_CRAMER,
        )

        raw_results.hessian_complete = False
        self.assertFalse(
            results.is_variance_covariance_available(
                EstimateVarianceCovariance.RAO_CRAMER
            )
        )
        self.assertTrue(results.variance_covariance_missing)
        with self.assertRaisesRegex(BiogemeError, 'No variance-covariance'):
            results.get_default_variance_covariance_matrix()

    def test_no_covariance_available(self):
        results = EstimationResults(self._raw_without_one_stage_derivatives())

        for covariance_type in EstimateVarianceCovariance:
            self.assertFalse(results.is_variance_covariance_available(covariance_type))
        self.assertTrue(results.variance_covariance_missing)
        with self.assertRaisesRegex(BiogemeError, 'No variance-covariance'):
            results.get_default_variance_covariance_matrix()

    def test_empty_derivative_sentinels_are_unavailable(self):
        raw_results = copy.deepcopy(self.raw_results)
        raw_results.gradient = []
        raw_results.hessian = [[]]
        raw_results.bhhh = [[]]
        raw_results.bootstrap = []
        raw_results.bootstrap_time = None
        results = EstimationResults(raw_results)

        self.assertFalse(results.is_hessian_available)
        for covariance_type in EstimateVarianceCovariance:
            self.assertFalse(results.is_variance_covariance_available(covariance_type))
        self.assertTrue(results.variance_covariance_missing)
        with self.assertRaisesRegex(BiogemeError, 'No variance-covariance'):
            results.get_default_variance_covariance_matrix()

    def test_nonfinite_derivative_matrices_are_rejected(self):
        raw_results = copy.deepcopy(self.raw_results)
        raw_results.hessian[0][0] = np.nan
        results = EstimationResults(raw_results)
        with self.assertRaisesRegex(BiogemeError, 'NaN or infinite'):
            _ = results.rao_cramer_variance_covariance_matrix
        with self.assertRaisesRegex(BiogemeError, 'NaN or infinite'):
            results.eigen_structure()

        raw_results = copy.deepcopy(self.raw_results)
        raw_results.bhhh[0][0] = np.inf
        results = EstimationResults(raw_results)
        with self.assertRaisesRegex(BiogemeError, 'NaN or infinite'):
            _ = results.bhhh_variance_covariance_matrix
        with self.assertRaisesRegex(BiogemeError, 'NaN or infinite'):
            _ = results.robust_variance_covariance_matrix

    def test_rank_deficient_hessian_warns_and_uses_pseudo_inverse(self):
        raw_results = copy.deepcopy(self.raw_results)
        raw_results.hessian = [[-1.0, 0.0], [0.0, 0.0]]
        results = EstimationResults(raw_results)

        with self.assertLogs(
            'biogeme.results_processing.estimation_results', level='WARNING'
        ) as logs:
            matrix = results.rao_cramer_variance_covariance_matrix

        self.assertTrue(any('rank deficient' in message for message in logs.output))
        np.testing.assert_allclose(matrix, -np.linalg.pinv(raw_results.hessian))

    def test_ill_conditioned_hessian_warns(self):
        raw_results = copy.deepcopy(self.raw_results)
        raw_results.hessian = [[-1.0, 0.0], [0.0, -1.0e-14]]
        results = EstimationResults(raw_results)

        with self.assertLogs(
            'biogeme.results_processing.estimation_results', level='WARNING'
        ) as logs:
            _ = results.rao_cramer_variance_covariance_matrix

        self.assertTrue(any('ill-conditioned' in message for message in logs.output))

    def test_non_positive_semidefinite_derivative_matrices_warn(self):
        raw_results = copy.deepcopy(self.raw_results)
        raw_results.hessian = [[1.0, 0.0], [0.0, -1.0]]
        raw_results.bhhh = [[1.0, 0.0], [0.0, -1.0]]
        results = EstimationResults(raw_results)

        with self.assertLogs(
            'biogeme.results_processing.estimation_results', level='WARNING'
        ) as hessian_logs:
            _ = results.rao_cramer_variance_covariance_matrix
        self.assertTrue(
            any(
                'Negative Hessian matrix is not positive semi-definite' in message
                for message in hessian_logs.output
            )
        )

        with self.assertLogs(
            'biogeme.results_processing.estimation_results', level='WARNING'
        ) as bhhh_logs:
            _ = results.bhhh_variance_covariance_matrix
        self.assertTrue(
            any(
                'BHHH matrix is not positive semi-definite' in message
                for message in bhhh_logs.output
            )
        )

    def test_asymmetric_hessian_warns(self):
        raw_results = copy.deepcopy(self.raw_results)
        raw_results.hessian = [[-1.0, 0.5], [0.0, -1.0]]
        results = EstimationResults(raw_results)

        with self.assertLogs(
            'biogeme.results_processing.estimation_results', level='WARNING'
        ) as logs:
            _ = results.rao_cramer_variance_covariance_matrix

        self.assertTrue(any('not symmetric' in message for message in logs.output))

    def test_short_summary(self):
        """Test the short summary method."""
        summary = self.estimation_results.short_summary()
        self.assertIn('Test Model', summary)
        self.assertIn('Nbr of parameters:', summary)
        self.assertIn('Sample size:', summary)

    def test_get_general_statistics(self):
        """Test the general statistics dictionary generation."""
        stats = self.estimation_results.get_general_statistics()
        self.assertIn('Number of estimated parameters', stats)
        self.assertIn('Sample size', stats)

    def test_dump_yaml_file(self):
        """Test the YAML dumping of raw estimation results."""
        with patch(
            'biogeme.results_processing.estimation_results.serialize_to_yaml'
        ) as mock_serialize:
            self.estimation_results.dump_yaml_file('test.yaml')
            mock_serialize.assert_called_once_with(
                data=self.raw_results, filename='test.yaml'
            )

    def test_pandas_results(self):
        pandas_results = get_pandas_estimated_parameters(
            estimation_results=self.estimation_results
        )
        self.assertIsInstance(pandas_results, dict)
        self.assertEqual(len(pandas_results), 1)

        pandas_table = next(iter(pandas_results.values()))
        nrows, ncolumns = pandas_table.shape
        self.assertEqual(nrows, 2)
        self.assertEqual(ncolumns, 6)

    def test_gradient_None(self):
        raw_results = RawEstimationResults(
            model_name='Test Model',
            user_notes='Test notes',
            beta_names=['beta1', 'beta2'],
            beta_values=[1.0, 1.5],
            lower_bounds=[0.0, 1.5],
            upper_bounds=[1.5, 2.5],
            gradient=None,
            hessian=None,
            bhhh=None,
            null_log_likelihood=-300.0,
            initial_log_likelihood=-200.0,
            final_log_likelihood=-150.0,
            data_name='Sample Data',
            sample_size=1000,
            number_of_observations=100,
            monte_carlo=False,
            number_of_draws=500,
            types_of_draws={'type1': 'UNIFORM'},
            number_of_excluded_data=10,
            draws_processing_time=timedelta(seconds=300),
            optimization_messages={'message': 'Optimization successful'},
            convergence=True,
            bootstrap=[[1.0, 2.0], [1.1, 2.1]],
            bootstrap_time=timedelta(seconds=100),
        )
        with self.assertRaises(BiogemeError):
            _ = EstimationResults(raw_results)


if __name__ == '__main__':
    unittest.main()
