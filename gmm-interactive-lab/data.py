"""Geração do conjunto de dados usado pelo simulador."""
import numpy as np

GEOMETRIC_PATTERNS = ("Círculo", "Dois anéis", "Espiral", "Grade")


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


def generate_geometric_dataset(n_points: int, pattern: str) -> np.ndarray:
    """Cria pontos 2D determinísticos em uma forma, sem amostragem probabilística."""
    if n_points < 1:
        raise ValueError("É necessário gerar pelo menos um ponto.")
    if pattern not in GEOMETRIC_PATTERNS:
        raise ValueError(f"Padrão geométrico desconhecido: {pattern}")

    if pattern == "Círculo":
        angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        return 4 * np.column_stack((np.cos(angles), np.sin(angles)))

    if pattern == "Dois anéis":
        counts = (n_points + 1) // 2, n_points // 2
        rings = []
        outer_phase = np.pi / counts[1] if counts[1] else 0.0
        for radius, count, phase in ((2.0, counts[0], 0.0), (4.0, counts[1], outer_phase)):
            angles = np.linspace(0, 2 * np.pi, count, endpoint=False) + phase
            rings.append(radius * np.column_stack((np.cos(angles), np.sin(angles))))
        return np.vstack(rings)

    if pattern == "Espiral":
        arm_sizes = np.array([((n_points + 1) // 2), n_points // 2])
        indices = np.arange(n_points)
        arm = indices % 2
        step = indices // 2
        turns = np.maximum(arm_sizes[arm] - 1, 1)
        angles = 4 * np.pi * step / turns + arm * np.pi
        radius = 0.4 + 4.8 * step / turns
        return np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))

    side = int(np.ceil(np.sqrt(n_points)))
    axis = np.linspace(-4, 4, side)
    xx, yy = np.meshgrid(axis, axis)
    return np.column_stack((xx.ravel()[:n_points], yy.ravel()[:n_points]))
