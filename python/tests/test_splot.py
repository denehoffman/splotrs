from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from splotrs import FitResult, ShapeParameter, SPlotError, SPlotResult, splot, splot_from_fit


def normal(
    mean: float, sigma: float, calls: list[tuple[int, ...]] | None = None
) -> Callable[[np.ndarray, dict[str, float]], np.ndarray]:

    def pdf(events: np.ndarray, _parameters: dict[str, float]) -> np.ndarray:
        if calls is not None:
            calls.append(events.shape)
        z = (events[:, 0] - mean) / sigma
        return np.exp(-0.5 * z**2) / (sigma * np.sqrt(2.0 * np.pi))

    return pdf


def test_one_component_result_and_vectorized_callback():
    data = np.array([[-1.0], [0.0], [0.5], [2.0]], dtype=np.float64)
    calls: list[tuple[int, ...]] = []
    pdf = normal(0.0, 1.0, calls)

    result = splot(data, [pdf])

    assert isinstance(result, SPlotResult)
    assert calls == [data.shape]
    np.testing.assert_allclose(result.yields, [len(data)], atol=1e-6)
    np.testing.assert_allclose(result.sweights, np.ones((len(data), 1)), atol=1e-8)
    assert result.covariance.shape == (1, 1)
    assert result.success
    assert result.objective_evaluations > 0


def test_float32_inputs_are_converted_to_float64():
    data = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
    weights = np.array([1.0, 2.0, 1.0], dtype=np.float32)

    result = splot(data, [normal(0.0, 1.0)], weights=weights)

    np.testing.assert_allclose(result.yields, [weights.sum()], atol=1e-6)


def test_pdf_exception_is_preserved():
    data = np.ones((2, 1), dtype=np.float64)

    def broken(_events, _parameters):
        raise LookupError('pdf failed')

    with pytest.raises(LookupError, match='pdf failed'):
        splot(data, [broken])


def test_pdf_must_be_callable():
    data = np.ones((2, 1), dtype=np.float64)
    with pytest.raises(ValueError, match='PDF 0 must be callable'):
        splot(data, [cast(Any, object())])


def test_pdf_output_shape_is_validated():
    data = np.ones((2, 1), dtype=np.float64)
    with pytest.raises(ValueError, match='returned 1 values, expected 2'):
        splot(data, [lambda _events, _parameters: np.ones(1, dtype=np.float64)])


def test_signed_weights_enter_fit_covariance_and_sweights():
    data = np.array([[-1.0], [0.0], [1.0]], dtype=np.float64)
    weights = np.array([2.0, -1.0, 2.0])
    result = splot(data, [normal(0.0, 1.0)], weights=weights)

    np.testing.assert_allclose(result.yields, [weights.sum()], atol=1e-6)
    np.testing.assert_allclose(result.covariance, [[weights.sum()]], atol=1e-6)
    np.testing.assert_allclose(result.sweights[:, 0], weights, atol=1e-6)


def test_identical_pdfs_raise_splot_error():
    data = np.array([[-1.0], [0.0], [1.0]], dtype=np.float64)
    with pytest.raises(SPlotError, match='event-summed yield information matrix'):
        splot(data, [normal(0.0, 1.0), normal(0.0, 1.0)])


def test_shape_parameter_is_fitted_before_sweights():
    data = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]], dtype=np.float64)
    weights = np.array([1.0, 1.0, 1.0, 1.0, 5.0])
    calls = []

    def gaussian_with_mean(events, parameters):
        calls.append(parameters.copy())
        residual = events[:, 0] - parameters['mean']
        return np.exp(-0.5 * residual**2) / np.sqrt(2.0 * np.pi)

    result = splot(
        data,
        [gaussian_with_mean],
        shape_parameters=[ShapeParameter('mean', 0.7, -5.0, 5.0)],
        weights=weights,
    )

    assert result.shape_parameters['mean'] == pytest.approx(
        np.average(data[:, 0], weights=weights), abs=1e-5
    )
    assert set(result.shape_errors) == {'mean'}
    np.testing.assert_allclose(result.yields, [weights.sum()], atol=1e-6)
    np.testing.assert_allclose(result.covariance, [[weights.sum()]], atol=1e-6)
    np.testing.assert_allclose(result.sweights[:, 0], weights, atol=1e-6)
    assert result.fit_covariance.shape == (2, 2)
    assert len(calls) > 1


def test_missing_joint_uncertainty_preserves_yield_covariance_and_sweights():
    data = np.array([[-1.0], [0.0], [1.0]])
    result = splot(data, [normal(0.0, 1.0)], shape_parameters=[ShapeParameter('unused', 0.0)])

    assert np.isnan(result.fit_covariance).all()
    assert np.isnan(result.yield_errors).all()
    assert np.isnan(result.shape_errors['unused'])
    np.testing.assert_allclose(result.covariance, [[3.0]], atol=1e-6)
    np.testing.assert_allclose(result.sweights, np.ones((3, 1)), atol=1e-8)


def test_shape_parameter_defaults_to_infinite_bounds():
    parameter = ShapeParameter('unbounded', 0.0)
    assert parameter.lower == -np.inf
    assert parameter.upper == np.inf


def test_analytic_gradient_matches_numerical_fit_and_fixed_evaluation() -> None:
    data = np.array([[-2.0], [-0.2], [0.5], [1.0], [3.0]])
    weights = np.array([1.0, -0.5, 1.0, 1.0, 1.0])
    shapes = [ShapeParameter('mean', -0.3, -2.0, 2.0)]
    calls: list[np.ndarray] = []

    def pdf(events: np.ndarray, params: dict[str, float]) -> np.ndarray:
        return np.exp(-0.5 * (events[:, 0] - params['mean']) ** 2) / np.sqrt(2 * np.pi)

    def gradient(x: np.ndarray) -> np.ndarray:
        calls.append(x.copy())
        return np.array([1 - weights.sum() / x[0], weights @ (x[1] - data[:, 0])])

    numeric = splot(data, [pdf], shape_parameters=shapes, initial_yields=[2.75], weights=weights)
    fitted = splot(
        data,
        [pdf],
        shape_parameters=shapes,
        initial_yields=[2.75],
        weights=weights,
        gradient=gradient,
    )
    np.testing.assert_array_equal(calls[0], [2.75, -0.3])
    assert fitted.success and numeric.success
    np.testing.assert_allclose(fitted.yields, numeric.yields, rtol=1e-7)
    assert fitted.shape_parameters == pytest.approx(numeric.shape_parameters, abs=1e-7)
    assert fitted.minimum_nll == pytest.approx(numeric.minimum_nll, abs=1e-10)
    fixed = splot_from_fit(data, [pdf], fitted, weights=weights, gradient=gradient)
    assert (
        fixed.objective_evaluations == fixed.gradient_evaluations == fixed.hessian_evaluations == 0
    )
    np.testing.assert_array_equal(fixed.yields, fitted.yields)
    np.testing.assert_array_equal(fixed.sweights, fitted.sweights)
    np.testing.assert_array_equal(fixed.covariance, fitted.covariance)
    np.testing.assert_allclose(fixed.fit_covariance, fitted.fit_covariance, atol=1e-9)


def test_external_fit_signed_two_species_and_shape_order() -> None:
    data = np.array([[0.8, 0.2], [0.2, 0.8], [0.5, 0.5]])
    weights = np.array([2.0, 2.0, -1.0])
    point = FitResult([1.5, 1.5], {'z': 4.0, 'a': -2.0})
    seen: list[np.ndarray] = []

    def gradient(x: np.ndarray) -> np.ndarray:
        seen.append(x)
        return np.array([1.0, 2.0, 3.0, 4.0]) * (x - [1.5, 1.5, 4.0, -2.0])

    pdfs = [lambda x, p: x[:, 0], lambda x, p: x[:, 1]]
    result = splot_from_fit(data, pdfs, point, weights=weights, gradient=gradient)
    assert np.allclose(seen, [1.5, 1.5, 4.0, -2.0], atol=1e-4)
    assert result.shape_parameters == point.shape_parameters
    assert result.objective_evaluations == 0
    scaled = data / (data @ point.yields)[:, None]
    covariance = np.linalg.inv(scaled.T @ (weights[:, None] * scaled))
    np.testing.assert_allclose(result.covariance, covariance)
    np.testing.assert_allclose(result.fit_covariance, np.diag([1.0, 0.5, 1 / 3, 0.25]))
    np.testing.assert_allclose(result.sweights, weights[:, None] * scaled @ covariance)
    np.testing.assert_allclose(result.sweights.sum(axis=0), point.yields)
    np.testing.assert_allclose(result.sweights.sum(axis=1), weights)


def test_external_fit_does_not_move_or_refit_a_supplied_point() -> None:
    calls: list[tuple[int, ...]] = []
    pdf = normal(0.0, 1.0, calls)
    data = np.array([[0.0], [1.0], [2.0]])
    result = splot_from_fit(data, [pdf], FitResult([2.875]))
    assert calls == [data.shape]
    np.testing.assert_array_equal(result.yields, [2.875])
    assert result.objective_evaluations == 0
    assert np.isnan(result.fit_covariance).all()
    assert result.covariance[0, 0] == pytest.approx(2.875**2 / 3.0)


@pytest.mark.parametrize(
    'bad', [np.zeros(2), np.array([np.nan]), np.ones((1, 1)), np.ones(1, dtype='f')]
)
def test_invalid_gradients_are_rejected(bad: np.ndarray) -> None:
    pdfs = [normal(0.0, 1.0)]
    with pytest.raises(ValueError, match='gradient'):
        splot([[0.0], [1.0]], pdfs, gradient=lambda x: bad)
    with pytest.raises(ValueError, match='gradient'):
        splot_from_fit([[0.0], [1.0]], pdfs, FitResult([2.0]), gradient=lambda x: bad)


def test_external_fit_rejects_invalid_inputs() -> None:
    pdf = normal(0.0, 1.0)
    for values in ([], [1.0, 1.0], [0.0], [-1.0], [np.nan]):
        with pytest.raises(ValueError):
            splot_from_fit([[0.0]], [pdf], FitResult(values))
    with pytest.raises(ValueError, match='weights'):
        splot_from_fit([[0.0]], [pdf], FitResult([1.0]), weights=[1.0, -0.2])
    with pytest.raises(SPlotError, match='singular'):
        splot_from_fit([[0.0]], [pdf, pdf], FitResult([0.5, 0.5]))
