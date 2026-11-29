"""
Gaussian Mixture Model treinado com Expectation-Maximization (EM), só com NumPy.

Esta classe NÃO conhece a interface: ela guarda o estado do modelo e avança com
step() / run(n). Cada chamada continua a partir dos parâmetros atuais.

Notação:
    N pontos, d dimensões, K componentes
    pi_k    peso da componente k           (K,)
    mu_k    média da componente k          (K, d)
    Sigma_k covariância da componente k    (K, d, d)
    gamma   responsabilidades              (N, K)
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

INIT_METHODS = ("kmeans++", "random", "uniform_box")


def initial_means(X, k, method, rng):
    if method == "random":
        return X[rng.choice(len(X), size=k, replace=False)].astype(float)
    if method == "uniform_box":
        return rng.uniform(X.min(axis=0), X.max(axis=0), size=(k, X.shape[1]))
    if method != "kmeans++":
        raise ValueError(f"Inicialização desconhecida: {method}")

    centers = [X[rng.integers(len(X))]]
    distances = np.sum((X - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        index = rng.integers(len(X)) if distances.sum() == 0 else rng.choice(
            len(X), p=distances / distances.sum()
        )
        centers.append(X[index])
        distances = np.minimum(distances, np.sum((X - X[index]) ** 2, axis=1))
    return np.asarray(centers, dtype=float)


def initial_covariances(X, means, regularization):
    groups = np.argmin(((X[:, None] - means[None]) ** 2).sum(axis=2), axis=1)
    identity = np.eye(X.shape[1])
    fallback = np.atleast_2d(np.cov(X, rowvar=False)) + regularization * identity
    return np.array([
        np.atleast_2d(np.cov(X[groups == k], rowvar=False)) + regularization * identity
        if np.sum(groups == k) > 1 else fallback
        for k in range(len(means))
    ])


def initial_weights(k):
    return np.full(k, 1 / k)


class NumericalError(RuntimeError):
    """Erro numérico (matriz singular, NaN, Inf) durante o EM."""

def cholesky_with_jitter(cov: np.ndarray, reg_covar: float, max_tries: int = 6) -> np.ndarray:
    """Cholesky de cov. Se falhar (matriz não positiva definida), soma um jitter
    crescente na diagonal. Protege contra matrizes singulares."""
    d = cov.shape[0]
    base = max(reg_covar, 1e-12)
    for attempt in range(max_tries):
        jitter = 0.0 if attempt == 0 else base * (10.0 ** (2 * attempt))
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(d))
        except np.linalg.LinAlgError:
            continue
    raise NumericalError("Matriz de covariância singular: não foi possível fatorá-la.")


def log_gaussian_pdf(X: np.ndarray, mean: np.ndarray, cov: np.ndarray, reg_covar: float) -> np.ndarray:
    """log N(x | mu, Sigma) para todos os pontos, via Cholesky (Sigma = L L^T):
        log N = -0.5 * [ d*log(2*pi) + log|Sigma| + (x-mu)^T Sigma^-1 (x-mu) ]
        log|Sigma| = 2 * sum(log diag(L))
        distância de Mahalanobis^2 = ||L^-1 (x-mu)||^2
    """
    d = X.shape[1]
    L = cholesky_with_jitter(cov, reg_covar)
    z = solve_triangular(L, (X - mean).T, lower=True)          # (d, N)
    mahalanobis_sq = np.sum(z ** 2, axis=0)
    log_det = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (d * np.log(2.0 * np.pi) + log_det + mahalanobis_sq)


def compute_e_step(X, weights, means, covariances, reg_covar):
    """Passo E.
        gamma_ik = pi_k N(x_i|mu_k,Sigma_k) / sum_j pi_j N(x_i|mu_j,Sigma_j)
    Calculado em log (log-sum-exp) para evitar underflow.
    Retorna (gamma, log_likelihood_total)."""
    K = len(weights)
    log_weighted = np.column_stack([
        np.log(weights[k]) + log_gaussian_pdf(X, means[k], covariances[k], reg_covar)
        for k in range(K)
    ])                                                          # log(pi_k N_ik), (N, K)
    log_norm = logsumexp(log_weighted, axis=1)                  # log p(x_i)
    gamma = np.exp(log_weighted - log_norm[:, None])
    return gamma, float(np.sum(log_norm))


def compute_m_step(X, gamma, reg_covar):
    """Passo M, usando as responsabilidades do passo E.
        N_k     = sum_i gamma_ik
        mu_k    = (1/N_k) sum_i gamma_ik x_i
        Sigma_k = (1/N_k) sum_i gamma_ik (x_i-mu_k)(x_i-mu_k)^T + reg*I
        pi_k    = N_k / N
    Retorna (weights, means, covariances)."""
    N, d = X.shape
    Nk = gamma.sum(axis=0)                                      # (K,)
    if np.any(Nk < 1e-10):
        raise NumericalError("Uma componente ficou sem pontos (N_k ≈ 0).")
    means = (gamma.T @ X) / Nk[:, None]
    covariances = np.empty((gamma.shape[1], d, d))
    for k in range(gamma.shape[1]):
        diff = X - means[k]
        covariances[k] = (gamma[:, k, None] * diff).T @ diff / Nk[k] + reg_covar * np.eye(d)
    weights = Nk / N
    return weights, means, covariances


# --------------------------------------------------------------------------- #
# Classe GMM
# --------------------------------------------------------------------------- #
class GMM:
    def __init__(
        self,
        n_components: int = 3,
        init_method: str = "kmeans++",
        reg_covar: float = 1e-6,
        tol: float = 1e-4,
        max_iter: int = 200,
        random_state: int = 42,
    ):
        if n_components < 1:
            raise ValueError("n_components deve ser >= 1.")
        if init_method not in INIT_METHODS:
            raise ValueError(f"init_method deve ser um de {INIT_METHODS}.")
        self.n_components = n_components
        self.init_method = init_method
        self.reg_covar = reg_covar
        self.tol = tol
        self.max_iter = max_iter
        self.random_state = random_state

        self.X_: np.ndarray | None = None
        self.weights_ = self.means_ = self.covariances_ = None
        self.responsibilities_ = None          # gamma consistente com os parâmetros atuais
        self.n_iter_ = 0
        self.converged_ = False
        self.last_error: str | None = None
        self.loglik_history: list[float] = []
        self.params_history: list[dict] = []
        self._initial_params: dict | None = None

    # ------------------------- inicialização / reset ------------------------ #
    def initialize(self, X: np.ndarray, random_state: int | None = None) -> "GMM":
        """(Re)inicializa o modelo nos dados X. Zera histórico e contador."""
        X = self._check_data(X)
        if X.shape[0] < self.n_components:
            raise ValueError("Há menos pontos do que componentes.")
        if random_state is not None:
            self.random_state = random_state
        rng = np.random.default_rng(self.random_state)
        means = initial_means(X, self.n_components, self.init_method, rng)
        self.X_ = X
        self._initial_params = {
            "weights": initial_weights(self.n_components),
            "means": means,
            "covariances": initial_covariances(X, means, self.reg_covar),
        }
        return self.reset()

    def reinitialize(self, random_state: int | None = None) -> "GMM":
        """Novo sorteio de parâmetros iniciais nos mesmos dados (seed opcional)."""
        self._require_data()
        return self.initialize(self.X_, random_state)

    def reset(self) -> "GMM":
        """Volta à iteração 0 com os MESMOS parâmetros iniciais."""
        self._require_data()
        p = self._initial_params
        self.weights_ = p["weights"].copy()
        self.means_ = p["means"].copy()
        self.covariances_ = p["covariances"].copy()
        self.n_iter_ = 0
        self.converged_ = False
        self.last_error = None
        self.responsibilities_, ll = compute_e_step(
            self.X_, self.weights_, self.means_, self.covariances_, self.reg_covar)
        self.loglik_history = [ll]
        self.params_history = []
        self._save_snapshot(ll)
        return self

    # ------------------------------ execução -------------------------------- #
    def step(self) -> float:
        """Executa exatamente UMA iteração do EM (M seguido de E sobre os novos
        parâmetros) e devolve o log-likelihood. Atômico: se ocorrer erro
        numérico, o estado anterior é preservado e NumericalError é levantado."""
        self._require_data()
        weights, means, covs = compute_m_step(self.X_, self.responsibilities_, self.reg_covar)
        self._check_finite(weights, means, covs)
        gamma, ll = compute_e_step(self.X_, weights, means, covs, self.reg_covar)
        if not np.isfinite(ll) or not np.all(np.isfinite(gamma)):
            raise NumericalError("Log-likelihood ou responsabilidades inválidos (NaN/Inf).")

        previous_ll = self.loglik_history[-1]
        self.weights_, self.means_, self.covariances_ = weights, means, covs
        self.responsibilities_ = gamma
        self.n_iter_ += 1
        self.loglik_history.append(ll)
        self._save_snapshot(ll)
        # Convergência: variação do log-likelihood MÉDIO (por ponto) abaixo de tol.
        self.converged_ = abs(ll - previous_ll) / self.X_.shape[0] < self.tol
        return ll

    def run(self, n: int) -> int:
        """Executa n iterações ADICIONAIS a partir do estado atual.
        Para antes apenas se atingir max_iter ou ocorrer erro numérico
        (registrado em last_error). A convergência é apenas sinalizada em
        converged_; não interrompe o run(n). Retorna quantas iterações foram feitas."""
        self._require_data()
        done = 0
        self.last_error = None
        for _ in range(int(n)):
            if self.n_iter_ >= self.max_iter:
                self.last_error = f"Limite de {self.max_iter} iterações atingido."
                break
            try:
                self.step()
            except NumericalError as exc:
                self.last_error = str(exc)
                break
            done += 1
        return done

    def run_until_convergence(self) -> int:
        """Executa até convergir, atingir max_iter ou ocorrer erro numérico."""
        self._require_data()
        done = 0
        self.last_error = None
        while not self.converged_ and self.n_iter_ < self.max_iter:
            if self.run(1) == 0:
                break
            done += 1
        if not self.converged_ and self.last_error is None and self.n_iter_ >= self.max_iter:
            self.last_error = f"Limite de {self.max_iter} iterações atingido."
        return done

    # ------------------------------- consultas ------------------------------ #
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Responsabilidades de pontos arbitrários sob os parâmetros atuais."""
        gamma, _ = compute_e_step(self._check_data(X), self.weights_, self.means_,
                                  self.covariances_, self.reg_covar)
        return gamma

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    @property
    def log_likelihood(self) -> float:
        return self.loglik_history[-1]

    # ------------------------------- internos ------------------------------- #
    def _save_snapshot(self, ll: float) -> None:
        self.params_history.append({
            "iteration": self.n_iter_,
            "weights": self.weights_.copy(),
            "means": self.means_.copy(),
            "covariances": self.covariances_.copy(),
            "log_likelihood": ll,
        })

    @staticmethod
    def _check_data(X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != 2:
            raise ValueError("X deve ter formato (N, 2): dados bidimensionais.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contém NaN ou Inf.")
        return X

    def _require_data(self) -> None:
        if self.X_ is None:
            raise RuntimeError("Chame initialize(X) antes de executar o EM.")

    @staticmethod
    def _check_finite(*arrays) -> None:
        if not all(np.all(np.isfinite(a)) for a in arrays):
            raise NumericalError("Parâmetros com NaN/Inf após o passo M.")
