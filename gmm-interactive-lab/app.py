import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import GEOMETRIC_PATTERNS, generate_dataset, generate_geometric_dataset
from gmm import GMM


st.set_page_config(page_title="GMM Interactive Lab", layout="wide")
st.title("GMM Interactive Lab")
st.caption("Ajuste uma mistura gaussiana e acompanhe o algoritmo EM.")

with st.sidebar:
    st.header("Configuração")
    data_mode = st.selectbox("Tipo de dados", ("Mistura gaussiana", "Padrão geométrico"))
    points = st.slider("Pontos", 100, 3_000, 600, step=100)
    if data_mode == "Mistura gaussiana":
        groups = st.slider("Grupos nos dados", 1, 8, 3)
        pattern = None
    else:
        groups = None
        pattern = st.selectbox("Formato", GEOMETRIC_PATTERNS)
    components = st.slider("Componentes do modelo", 1, 8, 3)
    seed = st.number_input("Seed", min_value=0, max_value=4294967295, value=42, step=1)
    st.caption("Os demais ajustes usam valores padrão.")

settings = (data_mode, points, groups, pattern, components, seed)
if st.session_state.get("settings") != settings:
    if data_mode == "Mistura gaussiana":
        data = generate_dataset(points, groups, seed=seed)
    else:
        data = generate_geometric_dataset(points, pattern)
    st.session_state["model"] = GMM(n_components=components, random_state=seed).initialize(data)
    st.session_state["settings"] = settings

model = st.session_state["model"]
actions = st.columns(3)
next_iteration = actions[0].button(
    "Próxima iteração", disabled=model.converged_ or model.n_iter_ >= model.max_iter
)
converge = actions[1].button(
    "Executar até convergir",
    type="primary",
    disabled=model.converged_ or model.n_iter_ >= model.max_iter,
)
restart = actions[2].button("Reiniciar")

if next_iteration:
    model.run(1)
elif converge:
    model.run_until_convergence()
elif restart:
    model.reset()

if model.last_error:
    st.warning(model.last_error)
elif model.converged_:
    st.success(f"Convergiu em {model.n_iter_} iterações.")

metrics = st.columns(2)
metrics[0].metric("Iteração", f"{model.n_iter_}/{model.max_iter}")
metrics[1].metric("Status", "Convergido" if model.converged_ else "Em andamento")

colors = ("#4c78a8", "#f58518", "#54a24b", "#e45756",
          "#b279a2", "#ff9da6", "#9d755d", "#bab0ac")
figure = go.Figure()
labels = model.predict(model.X_)
angles = np.linspace(0, 2 * np.pi, 100)
circle = np.array([np.cos(angles), np.sin(angles)])

for k in range(model.n_components):
    color = colors[k % len(colors)]
    selected = model.X_[labels == k]
    figure.add_trace(go.Scattergl(
        x=selected[:, 0], y=selected[:, 1], mode="markers",
        name=f"Componente {k + 1}",
        marker={"color": color, "size": 6, "opacity": 0.72},
    ))
    values, vectors = np.linalg.eigh(model.covariances_[k])
    ellipse = vectors @ np.diag(np.sqrt(np.maximum(values, 0))) @ circle
    for sigma, dash in ((1, "solid"), (2, "dash")):
        figure.add_trace(go.Scatter(
            x=model.means_[k, 0] + sigma * ellipse[0],
            y=model.means_[k, 1] + sigma * ellipse[1], mode="lines",
            name=f"{sigma}σ — comp. {k + 1}", legendgroup=f"ellipse-{k}",
            showlegend=sigma == 1,
            line={"color": color, "dash": dash},
            hoverinfo="skip",
        ))
figure.add_trace(go.Scatter(
    x=model.means_[:, 0], y=model.means_[:, 1], mode="markers+text",
    text=[f"μ{k + 1}" for k in range(model.n_components)],
    textposition="top center", name="Médias",
    marker={"symbol": "x", "size": 13, "color": "#111827"},
))
figure.update_layout(
    template="plotly_white", height=560, xaxis_title="x₁", yaxis_title="x₂",
    yaxis={"scaleanchor": "x", "scaleratio": 1},
    margin={"l": 10, "r": 10, "t": 20, "b": 10},
)
st.subheader("Distribuição dos pontos e componentes")
st.plotly_chart(figure, width="stretch")

with st.expander("Detalhes do modelo"):
    history = go.Figure(go.Scatter(
        x=list(range(len(model.loglik_history))), y=model.loglik_history,
        mode="lines+markers",
    ))
    history.update_layout(
        template="plotly_white", height=280,
        xaxis_title="Iteração", yaxis_title="Log-verossimilhança",
    )
    st.plotly_chart(history, width="stretch")

    st.dataframe(pd.DataFrame([
        {
            "Componente": k + 1, "Peso": model.weights_[k],
            "Média x₁": model.means_[k, 0], "Média x₂": model.means_[k, 1],
            "Var. x₁": model.covariances_[k, 0, 0],
            "Covariância": model.covariances_[k, 0, 1],
            "Var. x₂": model.covariances_[k, 1, 1],
        }
        for k in range(model.n_components)
    ]), hide_index=True, width="stretch")
