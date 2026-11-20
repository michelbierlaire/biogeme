"""Unit tests for the formula implementation

Michel Bierlaire
Sat Mar 29 10:56:48 2025
"""

import unittest

import numpy as np
import pandas as pd

from biogeme.database import Database
from biogeme.expressions import Beta, Variable, exp, log
from biogeme.jax_calculator import CompiledFormulaEvaluator, calculate_single_formula
from biogeme.jax_calculator.single_formula import evaluate_model_per_row
from biogeme.model_elements import FlatPanelAdapter, ModelElements, RegularAdapter
from biogeme.second_derivatives import SecondDerivativesMode


class TestCompiledFormulaEvaluator(unittest.TestCase):
    def setUp(self):
        # Simple synthetic dataset
        self.data = pd.DataFrame.from_dict({'x': [1.0, 2.0, 3.0]})
        self.database = Database('test', self.data)
        self.x = Variable('x')
        self.beta = Beta('beta', 1.0, None, None, 0)
        self.expression = self.beta * self.x
        self.betas = {'beta': 2.0}
        self.draws = None

    def test_function_only(self):
        adapter = (
            FlatPanelAdapter(database=self.database)
            if self.database.is_panel()
            else RegularAdapter(database=self.database)
        )
        model_elements = ModelElements.from_expression_and_weight(
            log_like=self.expression, weight=None, adapter=adapter, use_jit=True
        )
        evaluator = CompiledFormulaEvaluator(
            model_elements=model_elements,
            second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
            numerically_safe=False,
        )

        output = evaluator.evaluate(
            self.betas, gradient=False, hessian=False, bhhh=False
        )
        expected_value = float(np.sum(np.array(self.data['x']) * self.betas['beta']))
        self.assertAlmostEqual(output.function, expected_value, places=6)
        self.assertIsNone(output.gradient)
        self.assertIsNone(output.hessian)
        self.assertIsNone(output.bhhh)

    def test_function_and_gradient(self):
        adapter = (
            FlatPanelAdapter(database=self.database)
            if self.database.is_panel()
            else RegularAdapter(database=self.database)
        )
        model_elements = ModelElements.from_expression_and_weight(
            log_like=self.expression, weight=None, adapter=adapter, use_jit=True
        )
        evaluator = CompiledFormulaEvaluator(
            model_elements=model_elements,
            second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
            numerically_safe=False,
        )
        output = evaluator.evaluate(
            self.betas, gradient=True, hessian=False, bhhh=False
        )
        self.assertIsNotNone(output.gradient)
        expected_gradient = np.sum(self.data['x'])
        self.assertAlmostEqual(output.gradient[0], expected_gradient, places=6)

    def test_function_gradient_hessian(self):
        adapter = (
            FlatPanelAdapter(database=self.database)
            if self.database.is_panel()
            else RegularAdapter(database=self.database)
        )
        model_elements = ModelElements.from_expression_and_weight(
            log_like=self.expression, weight=None, adapter=adapter, use_jit=True
        )
        evaluator = CompiledFormulaEvaluator(
            model_elements=model_elements,
            second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
            numerically_safe=False,
        )
        output = evaluator.evaluate(self.betas, gradient=True, hessian=True, bhhh=False)
        self.assertIsNotNone(output.hessian)
        expected_hessian = np.zeros((1, 1))
        self.assertTrue(np.allclose(output.hessian, expected_hessian))

    def test_finite_difference_hessian_with_nonlinear_weight(self):
        """Finite differences must remain accurate for weighted nonlinear formulas."""
        data = pd.DataFrame(
            {
                'x': [1.0, 2.0, 3.0, 4.0],
                'z': [0.5, -1.0, 2.0, 0.0],
                'weight': [1.0, 0.5, 2.0, 1.5],
            }
        )
        database = Database('nonlinear_weighted', data)
        beta_x = Beta('beta_x', 2.0, None, None, 0)
        beta_z = Beta('beta_z', -1.0, None, None, 0)
        expression = log(exp(beta_x * Variable('x')) + exp(beta_z * Variable('z')))
        betas = {'beta_x': 0.3, 'beta_z': -0.7}

        for use_jit in (False, True):
            adapter = RegularAdapter(database=database)
            model_elements = ModelElements.from_expression_and_weight(
                log_like=expression,
                weight=Variable('weight'),
                adapter=adapter,
                use_jit=use_jit,
            )
            finite_difference_evaluator = CompiledFormulaEvaluator(
                model_elements=model_elements,
                second_derivatives_mode=SecondDerivativesMode.FINITE_DIFFERENCES,
                numerically_safe=False,
            )
            analytical_evaluator = CompiledFormulaEvaluator(
                model_elements=model_elements,
                second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
                numerically_safe=False,
            )

            finite_difference = finite_difference_evaluator.evaluate(
                betas, gradient=True, hessian=True, bhhh=False
            )
            analytical = analytical_evaluator.evaluate(
                betas, gradient=True, hessian=True, bhhh=False
            )

            np.testing.assert_allclose(
                finite_difference.hessian,
                analytical.hessian,
                rtol=1.0e-4,
                atol=1.0e-5,
            )
            np.testing.assert_allclose(
                finite_difference.hessian,
                finite_difference.hessian.T,
                rtol=1.0e-4,
                atol=1.0e-5,
            )

    def test_function_bhhh(self):
        adapter = (
            FlatPanelAdapter(database=self.database)
            if self.database.is_panel()
            else RegularAdapter(database=self.database)
        )
        model_elements = ModelElements.from_expression_and_weight(
            log_like=self.expression, weight=None, adapter=adapter, use_jit=True
        )
        evaluator = CompiledFormulaEvaluator(
            model_elements=model_elements,
            second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
            numerically_safe=False,
        )

        output = evaluator.evaluate(self.betas, gradient=True, hessian=False, bhhh=True)
        self.assertIsNotNone(output.bhhh)
        self.assertEqual(output.bhhh.shape, (1, 1))
        expected_bhhh = np.array([[1.0**2 + 2.0**2 + 3.0**2]])
        self.assertTrue(np.allclose(output.bhhh, expected_bhhh))

    def test_function_bhhh_with_weight(self):
        weight = Variable('weight')
        weighted_data = pd.DataFrame.from_dict(
            {'x': [1.0, 2.0, 3.0], 'weight': [1.0, 0.5, 2.0]}
        )
        weighted_database = Database('weighted_test', weighted_data)
        adapter = (
            FlatPanelAdapter(database=weighted_database)
            if weighted_database.is_panel()
            else RegularAdapter(database=weighted_database)
        )
        model_elements = ModelElements.from_expression_and_weight(
            log_like=self.expression, weight=weight, adapter=adapter, use_jit=True
        )
        evaluator = CompiledFormulaEvaluator(
            model_elements=model_elements,
            second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
            numerically_safe=False,
        )

        output = evaluator.evaluate(self.betas, gradient=True, hessian=False, bhhh=True)

        self.assertIsNotNone(output.gradient)
        self.assertIsNotNone(output.bhhh)
        expected_gradient = np.sum(weighted_data['weight'] * weighted_data['x'])
        expected_bhhh = np.array(
            [[np.sum(weighted_data['weight'] * weighted_data['x'] ** 2)]]
        )
        self.assertAlmostEqual(output.gradient[0], expected_gradient, places=6)
        self.assertTrue(np.allclose(output.bhhh, expected_bhhh))

    def test_missing_beta_uses_default(self):
        betas_missing = {}
        adapter = (
            FlatPanelAdapter(database=self.database)
            if self.database.is_panel()
            else RegularAdapter(database=self.database)
        )
        model_elements = ModelElements.from_expression_and_weight(
            log_like=self.expression, weight=None, adapter=adapter, use_jit=True
        )
        evaluator = CompiledFormulaEvaluator(
            model_elements=model_elements,
            second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
            numerically_safe=False,
        )
        output = evaluator.evaluate(
            betas_missing, gradient=False, hessian=False, bhhh=False
        )
        expected_value = float(
            np.sum(np.array(self.data['x']) * 1.0)
        )  # default beta = 1.0
        self.assertAlmostEqual(output.function, expected_value, places=6)

    def test_legacy_calculate_single_formula(self):
        adapter = (
            FlatPanelAdapter(database=self.database)
            if self.database.is_panel()
            else RegularAdapter(database=self.database)
        )
        model_elements = ModelElements.from_expression_and_weight(
            log_like=self.expression, weight=None, adapter=adapter, use_jit=True
        )
        output = calculate_single_formula(
            model_elements=model_elements,
            the_betas=self.betas,
            gradient=True,
            hessian=False,
            bhhh=False,
            second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
            numerically_safe=False,
        )
        self.assertIsNotNone(output.function)
        self.assertIsNotNone(output.gradient)


class TestEvaluateExpressionPerRow(unittest.TestCase):
    def setUp(self):
        # Sample data: x = [1.0, 2.0, 3.0]
        self.data = pd.DataFrame({'x': [1.0, 2.0, 3.0]})
        self.database = Database('test', self.data)
        self.draws = None

        # Expression: beta * x
        self.x = Variable('x')
        self.beta = Beta('beta', 1.0, None, None, 0)
        self.expression = self.beta * self.x

    def test_evaluate_expression_per_row_with_specified_beta(self):
        betas = {'beta': 2.0}
        adapter = (
            FlatPanelAdapter(database=self.database)
            if self.database.is_panel()
            else RegularAdapter(database=self.database)
        )
        model_elements = ModelElements.from_expression_and_weight(
            log_like=self.expression, weight=None, adapter=adapter, use_jit=True
        )

        results = evaluate_model_per_row(
            model_elements=model_elements,
            the_betas=betas,
            second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
            numerically_safe=False,
        )
        expected = np.array([2.0, 4.0, 6.0])
        np.testing.assert_array_almost_equal(results, expected)

    def test_evaluate_expression_per_row_with_default_beta(self):
        # No beta passed, should use default (1.0)
        betas = {}
        adapter = (
            FlatPanelAdapter(database=self.database)
            if self.database.is_panel()
            else RegularAdapter(database=self.database)
        )
        model_elements = ModelElements.from_expression_and_weight(
            log_like=self.expression, weight=None, adapter=adapter, use_jit=True
        )
        results = evaluate_model_per_row(
            model_elements=model_elements,
            the_betas=betas,
            second_derivatives_mode=SecondDerivativesMode.ANALYTICAL,
            numerically_safe=False,
        )
        expected = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_almost_equal(results, expected)


if __name__ == '__main__':
    unittest.main()
