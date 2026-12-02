import numpy as np
import pytest

from data import GEOMETRIC_PATTERNS, generate_dataset, generate_geometric_dataset
from gmm import GMM, INIT_METHODS


def test_generated_dataset_has_expected_shape_and_is_reproducible():
    first = generate_dataset(101, 3, 7)
    second = generate_dataset(101, 3, 7)

    assert first.shape == (101, 2)
    np.testing.assert_array_equal(first, second)


def test_dataset_generation_accepts_editable_distribution_settings():
    points = generate_dataset(200, 2, 7, center_limit=2, min_scale=0.1,
                              max_scale=0.2, max_rotation_degrees=0)

    assert points.shape == (200, 2)
    assert np.max(np.abs(points)) < 4


def test_dataset_generation_rejects_invalid_settings():
    with pytest.raises(ValueError, match="escala"):
        generate_dataset(100, 2, 7, min_scale=1, max_scale=0.5)


@pytest.mark.parametrize("pattern", GEOMETRIC_PATTERNS)
def test_geometric_datasets_are_deterministic_and_have_expected_shape(pattern):
    first = generate_geometric_dataset(101, pattern)
    second = generate_geometric_dataset(101, pattern)

    assert first.shape == (101, 2)
    np.testing.assert_array_equal(first, second)


def test_geometric_circle_has_points_on_a_fixed_radius():
    points = generate_geometric_dataset(100, "Círculo")

    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 4.0)


def test_geometric_dataset_rejects_unknown_patterns():
    with pytest.raises(ValueError, match="desconhecido"):
        generate_geometric_dataset(100, "aleatório")


def sample_points() -> np.ndarray:
    rng = np.random.default_rng(7)
    return np.vstack((
        rng.normal(loc=(-3.0, -2.0), scale=0.6, size=(80, 2)),
        rng.normal(loc=(3.0, 2.0), scale=0.7, size=(80, 2)),
    ))


def test_model_initializes_and_advances_one_em_iteration():
    model = GMM(n_components=2, random_state=7).initialize(sample_points())
    initial_likelihood = model.log_likelihood

    completed = model.run(1)

    assert completed == 1
    assert model.n_iter_ == 1
    assert model.log_likelihood >= initial_likelihood
    np.testing.assert_allclose(model.weights_.sum(), 1.0)
    np.testing.assert_allclose(model.responsibilities_.sum(axis=1), 1.0)


def test_model_reset_restores_initial_state():
    model = GMM(n_components=2, random_state=7).initialize(sample_points())
    initial_means = model.means_.copy()
    model.run(3)

    model.reset()

    assert model.n_iter_ == 0
    assert len(model.loglik_history) == 1
    np.testing.assert_allclose(model.means_, initial_means)


def test_configured_initialization_methods_are_supported():
    for method in INIT_METHODS:
        model = GMM(n_components=2, init_method=method, random_state=7)
        model.initialize(sample_points())

        assert model.means_.shape == (2, 2)
