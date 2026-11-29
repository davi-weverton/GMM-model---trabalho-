"""Geração do conjunto de dados usado pelo simulador."""
import numpy as np


def generate_dataset(
    n_points: int,
    n_groups: int,
    seed: int,
    center_limit: float = 6.0,
    min_scale: float = 0.45,
    max_scale: float = 1.5,
    max_rotation_degrees: float = 180.0,
) -> np.ndarray:
    """Cria grupos 2D reproduzíveis com formas e orientações variadas."""
    if n_points < n_groups or n_groups < 1:
        raise ValueError("É necessário ter pelo menos um ponto por grupo.")
    if center_limit <= 0 or min_scale <= 0 or max_scale < min_scale:
        raise ValueError("Limites de centro e escala inválidos.")
    if not 0 <= max_rotation_degrees <= 180:
        raise ValueError("A rotação máxima deve estar entre 0 e 180 graus.")

    rng = np.random.default_rng(seed)
    centers = rng.uniform(-center_limit, center_limit, size=(n_groups, 2))
    counts = np.full(n_groups, n_points // n_groups)
    counts[:n_points % n_groups] += 1
    clouds = []

    for center, count in zip(centers, counts):
        angle = rng.uniform(0, np.deg2rad(max_rotation_degrees))
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        scales = rng.uniform(min_scale, max_scale, size=2)
        covariance = rotation @ np.diag(scales**2) @ rotation.T
        clouds.append(rng.multivariate_normal(center, covariance, size=count))

    points = np.vstack(clouds)
    return points[rng.permutation(n_points)]
