from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import get_default_inputs, predict_risk


ROOT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
METRICS_PATH = OUTPUTS_DIR / "metrics_comparison.csv"
CONFUSION_MATRIX_XGB_PATH = OUTPUTS_DIR / "confusion_matrix_xgboost.png"
FEATURE_IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance_xgboost.png"
SHAP_SUMMARY_PATH = OUTPUTS_DIR / "shap_summary.png"

OBJECT_TYPES = [
    "DEBRIS",
    "ROCKET_BODY",
    "INACTIVE_SATELLITE",
    "ACTIVE_SATELLITE",
    "UNKNOWN_OBJECT",
]
SENSOR_HEALTH_OPTIONS = ["NOMINAL", "DEGRADED", "CRITICAL"]

SCENARIO_PRESETS = {
    "Personalizado": get_default_inputs(),
    "Cenário seguro": {
        "object_type": "ACTIVE_SATELLITE",
        "distance_km": 620.0,
        "relative_velocity_kms": 5.1,
        "object_size_m": 1.2,
        "altitude_km": 690.0,
        "inclination_deg": 48.0,
        "orbit_density": 0.22,
        "battery_level": 82.0,
        "internal_temperature": 26.0,
        "signal_strength": 86.0,
        "cpu_usage": 38.0,
        "time_since_last_contact_min": 35.0,
        "sensor_health": "NOMINAL",
        "fuel_level": 78.0,
        "maneuver_capacity": 74.0,
        "collision_probability": 0.08,
    },
    "Cenário moderado": {
        "object_type": "DEBRIS",
        "distance_km": 180.0,
        "relative_velocity_kms": 11.4,
        "object_size_m": 2.4,
        "altitude_km": 760.0,
        "inclination_deg": 67.0,
        "orbit_density": 0.58,
        "battery_level": 58.0,
        "internal_temperature": 42.0,
        "signal_strength": 63.0,
        "cpu_usage": 66.0,
        "time_since_last_contact_min": 150.0,
        "sensor_health": "DEGRADED",
        "fuel_level": 49.0,
        "maneuver_capacity": 41.0,
        "collision_probability": 0.34,
    },
    "Cenário crítico": {
        "object_type": "DEBRIS",
        "distance_km": 45.0,
        "relative_velocity_kms": 15.8,
        "object_size_m": 5.4,
        "altitude_km": 805.0,
        "inclination_deg": 96.0,
        "orbit_density": 0.82,
        "battery_level": 24.0,
        "internal_temperature": 67.0,
        "signal_strength": 28.0,
        "cpu_usage": 88.0,
        "time_since_last_contact_min": 340.0,
        "sensor_health": "CRITICAL",
        "fuel_level": 18.0,
        "maneuver_capacity": 12.0,
        "collision_probability": 0.81,
    },
}


def load_metrics() -> pd.DataFrame | None:
    if not METRICS_PATH.exists():
        return None
    return pd.read_csv(METRICS_PATH)


def render_prediction_result(payload: dict[str, float | str]) -> None:
    try:
        result = predict_risk(payload)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    predicted_label = result["predicted_label"]
    if predicted_label == "LOW":
        st.success(f"Risco previsto: {predicted_label}")
    elif predicted_label == "MEDIUM":
        st.warning(f"Risco previsto: {predicted_label}")
    else:
        st.error(f"Risco previsto: {predicted_label}")

    st.caption(f"Modelo em uso: {result['best_model_name']}")
    st.write(result["explanation"])

    probability_df = pd.DataFrame(
        {
            "risk_level": list(result["probabilities"].keys()),
            "probability": list(result["probabilities"].values()),
        }
    )
    st.subheader("Probabilidades por classe")
    st.bar_chart(probability_df.set_index("risk_level"))

    st.subheader("Dados informados")
    st.dataframe(pd.DataFrame([payload]), use_container_width=True)


st.set_page_config(page_title="OrbitShield Risk AI", layout="wide")

st.title("OrbitShield Risk AI")
st.markdown(
    """
    Plataforma de classificação multiclasse para risco orbital de nanossatélites.
    A aplicação estima se uma aproximação com outro objeto espacial indica risco `LOW`,
    `MEDIUM` ou `HIGH` com base em parâmetros orbitais, telemetria e capacidade de resposta.
    """
)

metrics_df = load_metrics()

with st.sidebar:
    st.header("Contexto")
    st.write(
        "Esta entrega demonstra o deploy do melhor modelo do pipeline GAIE em uma interface "
        "voltada a teste rápido, interpretabilidade e consulta de métricas."
    )
    st.write("Melhor modelo: `XGBClassifier`")
    st.write("F1 macro atual: `0.8757`")
    st.write("Dataset: `2.400 linhas x 19 colunas`")

tab_predicao, tab_metricas, tab_interpretabilidade, tab_sobre = st.tabs(
    ["Predição", "Métricas", "Interpretabilidade", "Sobre o projeto"]
)

with tab_predicao:
    st.subheader("Predição manual com cenários de teste")
    selected_scenario = st.selectbox(
        "Escolha um cenário para preencher rapidamente os campos",
        options=list(SCENARIO_PRESETS.keys()),
        index=0,
        help="Selecione um cenário pronto para testar o modelo sem preencher todos os campos manualmente.",
    )
    scenario_defaults = SCENARIO_PRESETS[selected_scenario]
    st.caption(
        "Os valores abaixo são carregados a partir do cenário selecionado. "
        "Você ainda pode ajustar qualquer campo antes de executar a previsão."
    )

    with st.expander("Ver valores sugeridos do cenário selecionado", expanded=selected_scenario != "Personalizado"):
        st.dataframe(pd.DataFrame([scenario_defaults]), use_container_width=True)

    with st.form("orbitshield_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            object_type = st.selectbox(
                "Tipo do objeto",
                options=OBJECT_TYPES,
                index=OBJECT_TYPES.index(str(scenario_defaults["object_type"])),
            )
            distance_km = st.number_input(
                "Distância do objeto (km)",
                min_value=0.8,
                max_value=2000.0,
                value=float(scenario_defaults["distance_km"]),
                step=1.0,
            )
            relative_velocity_kms = st.number_input(
                "Velocidade relativa (km/s)",
                min_value=0.25,
                max_value=19.5,
                value=float(scenario_defaults["relative_velocity_kms"]),
                step=0.1,
            )
            object_size_m = st.number_input(
                "Tamanho do objeto (m)",
                min_value=0.08,
                max_value=18.0,
                value=float(scenario_defaults["object_size_m"]),
                step=0.1,
            )
            collision_probability = st.slider(
                "Probabilidade de colisão",
                min_value=0.001,
                max_value=0.985,
                value=float(scenario_defaults["collision_probability"]),
                step=0.001,
            )
            altitude_km = st.number_input(
                "Altitude orbital (km)",
                min_value=350.0,
                max_value=1200.0,
                value=float(scenario_defaults["altitude_km"]),
                step=1.0,
            )

        with col2:
            inclination_deg = st.number_input(
                "Inclinação orbital (graus)",
                min_value=0.0,
                max_value=98.5,
                value=float(scenario_defaults["inclination_deg"]),
                step=0.1,
            )
            orbit_density = st.slider(
                "Densidade orbital",
                min_value=0.05,
                max_value=1.0,
                value=float(scenario_defaults["orbit_density"]),
                step=0.01,
            )
            battery_level = st.slider(
                "Nivel de bateria",
                min_value=5.0,
                max_value=100.0,
                value=float(scenario_defaults["battery_level"]),
                step=1.0,
            )
            fuel_level = st.slider(
                "Nível de combustível",
                min_value=2.0,
                max_value=100.0,
                value=float(scenario_defaults["fuel_level"]),
                step=1.0,
            )
            maneuver_capacity = st.slider(
                "Capacidade de manobra",
                min_value=0.0,
                max_value=100.0,
                value=float(scenario_defaults["maneuver_capacity"]),
                step=1.0,
            )
            sensor_health = st.selectbox(
                "Saúde dos sensores",
                options=SENSOR_HEALTH_OPTIONS,
                index=SENSOR_HEALTH_OPTIONS.index(str(scenario_defaults["sensor_health"])),
            )

        with col3:
            internal_temperature = st.number_input(
                "Temperatura interna (C)",
                min_value=-15.0,
                max_value=95.0,
                value=float(scenario_defaults["internal_temperature"]),
                step=0.5,
            )
            signal_strength = st.slider(
                "Força do sinal",
                min_value=5.0,
                max_value=100.0,
                value=float(scenario_defaults["signal_strength"]),
                step=1.0,
            )
            cpu_usage = st.slider(
                "Uso de CPU",
                min_value=5.0,
                max_value=100.0,
                value=float(scenario_defaults["cpu_usage"]),
                step=1.0,
            )
            time_since_last_contact_min = st.number_input(
                "Tempo desde o último contato (min)",
                min_value=1.0,
                max_value=720.0,
                value=float(scenario_defaults["time_since_last_contact_min"]),
                step=1.0,
            )

        submitted = st.form_submit_button("Prever risco orbital")

    if submitted:
        payload = {
            "object_type": object_type,
            "distance_km": distance_km,
            "relative_velocity_kms": relative_velocity_kms,
            "object_size_m": object_size_m,
            "altitude_km": altitude_km,
            "inclination_deg": inclination_deg,
            "orbit_density": orbit_density,
            "battery_level": battery_level,
            "internal_temperature": internal_temperature,
            "signal_strength": signal_strength,
            "cpu_usage": cpu_usage,
            "time_since_last_contact_min": time_since_last_contact_min,
            "sensor_health": sensor_health,
            "fuel_level": fuel_level,
            "maneuver_capacity": maneuver_capacity,
            "collision_probability": collision_probability,
        }
        render_prediction_result(payload)

with tab_metricas:
    st.subheader("Métricas do pipeline")
    st.write(
        "O `XGBClassifier` foi escolhido como melhor modelo por apresentar o maior valor de `f1_macro`, "
        "equilibrando melhor o desempenho entre as classes `LOW`, `MEDIUM` e `HIGH`."
    )

    if metrics_df is not None:
        display_metrics = metrics_df.copy()
        numeric_cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
        display_metrics[numeric_cols] = display_metrics[numeric_cols].round(4)
        st.dataframe(display_metrics, use_container_width=True)
    else:
        st.info("Arquivo `outputs/metrics_comparison.csv` não encontrado.")

    st.subheader("Matriz de confusão do XGBoost")
    if CONFUSION_MATRIX_XGB_PATH.exists():
        st.image(
            str(CONFUSION_MATRIX_XGB_PATH),
            caption="Matriz de confusão do melhor modelo selecionado",
            use_container_width=True,
        )
    else:
        st.info("Imagem `outputs/confusion_matrix_xgboost.png` não encontrada.")

with tab_interpretabilidade:
    st.subheader("Interpretabilidade do modelo")
    st.write(
        "O SHAP foi utilizado para identificar quais variáveis mais influenciaram as previsões do modelo."
    )

    col1, col2 = st.columns(2)
    with col1:
        if FEATURE_IMPORTANCE_PATH.exists():
            st.image(
                str(FEATURE_IMPORTANCE_PATH),
                caption="Importância das features no XGBoost",
                use_container_width=True,
            )
        else:
            st.info("Imagem `outputs/feature_importance_xgboost.png` não encontrada.")

    with col2:
        if SHAP_SUMMARY_PATH.exists():
            st.image(
                str(SHAP_SUMMARY_PATH),
                caption="Resumo SHAP do modelo XGBoost",
                use_container_width=True,
            )
        else:
            st.info("Imagem `outputs/shap_summary.png` não encontrada.")

with tab_sobre:
    st.subheader("Sobre o OrbitShield Risk AI")
    st.markdown(
        """
        **O que é o OrbitShield**

        O OrbitShield é um módulo acadêmico voltado ao monitoramento de risco orbital para nanossatélites,
        considerando proximidade com objetos espaciais, estado operacional e sinais de telemetria.

        **Problema resolvido**

        A solução classifica o risco orbital em `LOW`, `MEDIUM` ou `HIGH`, apoiando a priorização de alertas
        e a análise de cenários de aproximação com detritos espaciais e outros objetos em órbita.

        **Conexão com a indústria espacial**

        O contexto representa desafios reais de operação espacial, como tráfego orbital crescente, risco de colisão,
        necessidade de monitoramento contínuo e restrições de combustível, sensores e comunicação.

        **Dataset sintético**

        O dataset possui 2.400 linhas e 19 colunas. Ele é sintético, reproduzível por `src/generate_dataset.py`
        e simula risco orbital, telemetria de nanossatélite e interação com detritos espaciais.

        **Modelos testados**

        Foram avaliados `LogisticRegression`, `MLPClassifier` e `XGBClassifier`.

        **Melhor resultado**

        O melhor resultado atual foi obtido pelo `XGBClassifier`, com `f1_macro = 0.8757`.

        **Como a aplicação demonstra o deploy**

        O app em Streamlit conecta os artefatos gerados no pipeline de ML a uma interface interativa que permite
        executar previsões manuais, testar cenários prontos, consultar métricas e visualizar interpretabilidade.
        """
    )
