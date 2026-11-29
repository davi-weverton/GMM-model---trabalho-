"""Teste de sanidade da Etapa 1: dependências e configuração importáveis."""
import importlib

import pytest

from gmm import GMM


@pytest.mark.parametrize("pkg", ["numpy", "scipy", "streamlit", "plotly", "pandas"])
def test_dependencies_importable(pkg):
    importlib.import_module(pkg)


def test_default_model_settings_are_valid():
    model = GMM()
    assert model.n_components >= 1
    assert model.tol > 0
    assert model.max_iter >= 1
