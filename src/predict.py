from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "data" / "orbitshield_orbital_risk_dataset.csv"
BEST_MODEL_PATH = ROOT_DIR / "models" / "best_model.pkl"
LABEL_ENCODER_PATH = ROOT_DIR / "models" / "label_encoder.pkl"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"


def _load_metadata() -> dict[str, Any]:
    if not METADATA_PATH.exists():
        raise FileNotFoundError("Model metadata not found. Run 'python src/train_models.py' first.")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_prediction_assets() -> tuple[Any, Any, dict[str, Any]]:
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError("Best model not found. Run 'python src/train_models.py' first.")
    if not LABEL_ENCODER_PATH.exists():
        raise FileNotFoundError("Label encoder not found. Run 'python src/train_models.py' first.")

    model = joblib.load(BEST_MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    metadata = _load_metadata()
    return model, label_encoder, metadata


def get_default_inputs() -> dict[str, Any]:
    if DATASET_PATH.exists():
        df = pd.read_csv(DATASET_PATH)
        return {
            "object_type": str(df["object_type"].mode().iloc[0]),
            "distance_km": float(df["distance_km"].median()),
            "relative_velocity_kms": float(df["relative_velocity_kms"].median()),
            "object_size_m": float(df["object_size_m"].median()),
            "altitude_km": float(df["altitude_km"].median()),
            "inclination_deg": float(df["inclination_deg"].median()),
            "orbit_density": float(df["orbit_density"].median()),
            "battery_level": float(df["battery_level"].median()),
            "internal_temperature": float(df["internal_temperature"].median()),
            "signal_strength": float(df["signal_strength"].median()),
            "cpu_usage": float(df["cpu_usage"].median()),
            "time_since_last_contact_min": float(df["time_since_last_contact_min"].median()),
            "sensor_health": str(df["sensor_health"].mode().iloc[0]),
            "fuel_level": float(df["fuel_level"].median()),
            "maneuver_capacity": float(df["maneuver_capacity"].median()),
            "collision_probability": float(df["collision_probability"].median()),
        }

    return {
        "object_type": "DEBRIS",
        "distance_km": 180.0,
        "relative_velocity_kms": 9.5,
        "object_size_m": 2.1,
        "altitude_km": 780.0,
        "inclination_deg": 70.0,
        "orbit_density": 0.42,
        "battery_level": 64.0,
        "internal_temperature": 37.0,
        "signal_strength": 71.0,
        "cpu_usage": 58.0,
        "time_since_last_contact_min": 120.0,
        "sensor_health": "NOMINAL",
        "fuel_level": 63.0,
        "maneuver_capacity": 54.0,
        "collision_probability": 0.31,
    }


def prepare_input_dataframe(payload: dict[str, Any], metadata: dict[str, Any] | None = None) -> pd.DataFrame:
    _, _, loaded_metadata = load_prediction_assets()
    metadata = metadata or loaded_metadata
    feature_columns = metadata["feature_columns"]

    record = {column: payload[column] for column in feature_columns}
    return pd.DataFrame([record], columns=feature_columns)


def build_risk_explanation(payload: dict[str, Any], predicted_label: str) -> str:
    signals: list[str] = []

    if payload["distance_km"] < 80:
        signals.append("distância muito curta em relação ao objeto detectado")
    if payload["relative_velocity_kms"] > 12:
        signals.append("velocidade relativa elevada")
    if payload["collision_probability"] > 0.55:
        signals.append("probabilidade de colisão elevada")
    if payload["orbit_density"] > 0.65:
        signals.append("órbita em região com alta densidade de objetos")
    if payload["battery_level"] < 35:
        signals.append("bateria abaixo do ideal")
    if payload["signal_strength"] < 40:
        signals.append("sinal de telemetria fraco")
    if payload["cpu_usage"] > 82:
        signals.append("carga computacional acima do normal")
    if payload["time_since_last_contact_min"] > 260:
        signals.append("tempo excessivo desde o último contato")
    if payload["sensor_health"] == "CRITICAL":
        signals.append("saúde dos sensores em estado crítico")
    elif payload["sensor_health"] == "DEGRADED":
        signals.append("saúde dos sensores degradada")
    if payload["fuel_level"] < 30:
        signals.append("nível de combustível reduzido")
    if payload["maneuver_capacity"] < 35:
        signals.append("capacidade de manobra limitada")

    if predicted_label == "LOW":
        prefix = "O satélite apresenta risco baixo, com indicadores operacionais relativamente estáveis."
    elif predicted_label == "MEDIUM":
        prefix = "O satélite apresenta risco moderado e requer monitoramento reforçado."
    else:
        prefix = "O satélite apresenta risco alto e demanda resposta operacional imediata."

    if not signals:
        return prefix + " Nenhum fator crítico adicional foi identificado na entrada informada."

    return prefix + " Principais fatores observados: " + "; ".join(signals[:4]) + "."


def predict_risk(payload: dict[str, Any]) -> dict[str, Any]:
    model, label_encoder, metadata = load_prediction_assets()
    input_df = prepare_input_dataframe(payload, metadata)

    predicted_encoded = model.predict(input_df)[0]
    predicted_label = str(label_encoder.inverse_transform(np.array([predicted_encoded]))[0])

    probability_output: dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        predicted_proba = model.predict_proba(input_df)[0]
        class_labels = label_encoder.inverse_transform(np.arange(len(predicted_proba)))
        probability_output = {
            str(label): float(probability)
            for label, probability in zip(class_labels, predicted_proba, strict=True)
        }

    ordered_probability_output = {
        label: probability_output.get(label, 0.0)
        for label in ["LOW", "MEDIUM", "HIGH"]
    }

    return {
        "predicted_label": predicted_label,
        "probabilities": ordered_probability_output,
        "explanation": build_risk_explanation(payload, predicted_label),
        "best_model_name": metadata["best_model_name"],
    }


def format_example_prediction_output(payload: dict[str, Any], result: dict[str, Any]) -> str:
    probability_lines = [
        f"  - {label}: {probability:.4f}"
        for label, probability in result["probabilities"].items()
    ]

    return "\n".join(
        [
            "Predição exemplo - OrbitShield Risk AI",
            "",
            "Dados de entrada usados:",
            json.dumps(payload, indent=2, ensure_ascii=False),
            "",
            f"Classe prevista: {result['predicted_label']}",
            f"Modelo utilizado: {result['best_model_name']}",
            "",
            "Probabilidades por classe:",
            *probability_lines,
            "",
            f"Mensagem explicativa: {result['explanation']}",
        ]
    )


def main() -> None:
    payload = get_default_inputs()
    result = predict_risk(payload)
    print(format_example_prediction_output(payload, result))


if __name__ == "__main__":
    main()
