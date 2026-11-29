import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import generate_dataset
from gmm import GMM, INIT_METHODS


st.set_page_config(page_title="GMM Interactive Lab", layout="wide")
st.title("GMM Interactive Lab")

with st.sidebar:
    st.header("Dados")
    points = st.number_input("Pontos", 2, 100_000, 600)
    groups = st.number_input("Grupos", 1, 1_000, 3)
    center_range = st.number_input("Alcance dos centros", 0.01, 1_000.0, 6.0)
    min_scale = st.number_input("Escala mínima", 0.001, 100.0, 0.45)
    max_scale = st.number_input("Escala máxima", 0.001, 100.0, 1.5)
    rotation = st.number_input("Rotação máxima", 0.0, 180.0, 180.0)
    data_seed = st.number_input("Semente dos dados", 0, 2**32 - 1, 42)

    st.header("GMM / EM")
    components = st.number_input("Componentes", 1, 1_000, 3)
    method = st.selectbox("Inicialização", INIT_METHODS)
    regularization = st.number_input("Regularização", 1e-12, 1.0, 1e-6, format="%.1e")
    tolerance = st.number_input("Tolerância", 1e-12, 1.0, 1e-4, format="%.1e")
    max_iterations = st.number_input("Máximo de iterações", 1, 100_000, 200)
    model_seed = st.number_input("Semente do modelo", 0, 2**32 - 1, 42)
    steps = st.number_input("Passos por execução", 1, max_iterations, 1)

    st.header("Gráficos")
    sigmas = (
        st.number_input("Elipse 1 (σ)", 0.1, 20.0, 1.0),
        st.number_input("Elipse 2 (σ)", 0.1, 20.0, 2.0),
    )

if groups > points or components > points or max_scale < min_scale:
    st.error("Ajuste os pontos, grupos, componentes e escalas para continuar.")
    st.stop()

settings = (points, groups, center_range, min_scale, max_scale, rotation,
            data_seed, components, method, regularization, tolerance,
            max_iterations, model_seed)
if st.session_state.get("settings") != settings:
    data = generate_dataset(points, groups, data_seed, center_range, min_scale,
                            max_scale, rotation)
    st.session_state["model"] = GMM(
        components, method, regularization, tolerance, max_iterations, model_seed
    ).initialize(data)
    st.session_state["settings"] = settings

model = st.session_state["model"]
buttons = st.columns(4)
actions = [
    buttons[0].button("Uma iteração", disabled=model.n_iter_ >= max_iterations),
    buttons[1].button(f"Executar {steps}", disabled=model.n_iter_ >= max_iterations),
    buttons[2].button("Até convergir",
                      disabled=model.converged_ or model.n_iter_ >= max_iterations),
    buttons[3].button("Reiniciar"),
]
if actions[0]:
    model.run(1)
elif actions[1]:
    model.run(steps)
elif actions[2]:
    model.run_until_convergence()
elif actions[3]:
    model.reset()

if model.last_error:
    st.warning(model.last_error)
elif model.converged_:
    st.success(f"Convergiu em {model.n_iter_} iterações.")

metrics = st.columns(4)
metrics[0].metric("Iteração", f"{model.n_iter_}/{max_iterations}")
metrics[1].metric("Log-verossimilhança", f"{model.log_likelihood:,.3f}")
metrics[2].metric("Componentes", model.n_components)
metrics[3].metric("Convergiu", "Sim" if model.converged_ else "Não")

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
    for i, sigma in enumerate(sigmas):
        figure.add_trace(go.Scatter(
            x=model.means_[k, 0] + sigma * ellipse[0],
            y=model.means_[k, 1] + sigma * ellipse[1], mode="lines",
            name=f"{sigma:g}σ — comp. {k + 1}", legendgroup=f"ellipse-{k}",
            showlegend=i == 0,
            line={"color": color, "dash": "solid" if i == 0 else "dash"},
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

left, right = st.columns([1.7, 1])
left.subheader("Distribuição e ajuste")
left.plotly_chart(figure, width="stretch")
right.subheader("Log-verossimilhança")
history = go.Figure(go.Scatter(
    x=list(range(len(model.loglik_history))), y=model.loglik_history,
    mode="lines+markers",
))
history.update_layout(template="plotly_white", height=280,
                      xaxis_title="Iteração", yaxis_title="Log-verossimilhança")
right.plotly_chart(history, width="stretch")

st.subheader("Parâmetros estimados")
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
