from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "orbitshield_orbital_risk_dataset.csv"
RANDOM_STATE = 42
N_SAMPLES = 2400

OBJECT_TYPES = [
    "DEBRIS",
    "ROCKET_BODY",
    "INACTIVE_SATELLITE",
    "ACTIVE_SATELLITE",
    "UNKNOWN_OBJECT",
]

SENSOR_HEALTH_LEVELS = ["NOMINAL", "DEGRADED", "CRITICAL"]


def _clip(series: np.ndarray, lower: float, upper: float) -> np.ndarray:
    return np.clip(series, lower, upper)


def _sigmoid(values: np.ndarray, midpoint: float, steepness: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(values - midpoint) / steepness))


def generate_orbital_risk_dataset(
    n_samples: int = N_SAMPLES,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    object_type = rng.choice(
        OBJECT_TYPES,
        size=n_samples,
        p=[0.36, 0.14, 0.16, 0.20, 0.14],
    )

    altitude_km = _clip(rng.normal(720, 170, n_samples), 350, 1200)
    inclination_deg = _clip(rng.normal(62, 19, n_samples), 0, 98.5)

    altitude_crowding = np.exp(-((altitude_km - 780) ** 2) / (2 * 155**2))
    inclination_crowding = np.exp(-((inclination_deg - 97) ** 2) / (2 * 7.5**2))
    orbit_density = _clip(
        0.12
        + 0.58 * altitude_crowding
        + 0.12 * inclination_crowding
        + rng.normal(0, 0.08, n_samples),
        0.05,
        1.0,
    )

    object_distance_shift = {
        "DEBRIS": -35,
        "ROCKET_BODY": -15,
        "INACTIVE_SATELLITE": -5,
        "ACTIVE_SATELLITE": 85,
        "UNKNOWN_OBJECT": 0,
    }
    distance_km = _clip(
        rng.exponential(scale=240, size=n_samples)
        + rng.normal(45, 30, n_samples)
        + np.vectorize(object_distance_shift.get)(object_type)
        + 40 * (1 - orbit_density),
        0.8,
        2000,
    )

    velocity_base = {
        "DEBRIS": 12.0,
        "ROCKET_BODY": 10.0,
        "INACTIVE_SATELLITE": 8.5,
        "ACTIVE_SATELLITE": 6.5,
        "UNKNOWN_OBJECT": 9.0,
    }
    relative_velocity_kms = _clip(
        rng.normal(0, 2.2, n_samples)
        + np.vectorize(velocity_base.get)(object_type)
        + 2.4 * orbit_density
        + 0.015 * np.abs(inclination_deg - 45),
        0.25,
        19.5,
    )

    size_base = {
        "DEBRIS": 0.8,
        "ROCKET_BODY": 5.2,
        "INACTIVE_SATELLITE": 2.8,
        "ACTIVE_SATELLITE": 1.9,
        "UNKNOWN_OBJECT": 3.2,
    }
    object_size_m = _clip(
        np.vectorize(size_base.get)(object_type)
        * rng.lognormal(mean=-0.05, sigma=0.45, size=n_samples),
        0.08,
        18.0,
    )

    cpu_usage = _clip(rng.normal(56, 18, n_samples) + 12 * orbit_density, 5, 100)
    battery_level = _clip(
        rng.normal(69, 18, n_samples) - 7 * orbit_density - 0.08 * cpu_usage,
        5,
        100,
    )
    time_since_last_contact_min = _clip(
        rng.gamma(shape=2.6, scale=53, size=n_samples) + 35 * orbit_density,
        1,
        720,
    )
    signal_strength = _clip(
        rng.normal(80, 10, n_samples)
        - 18 * orbit_density
        - 0.036 * time_since_last_contact_min
        + rng.normal(0, 4, n_samples),
        5,
        100,
    )
    internal_temperature = _clip(
        rng.normal(14, 7, n_samples)
        + 0.42 * cpu_usage
        + 8.5 * orbit_density
        - 0.05 * signal_strength,
        -15,
        95,
    )
    fuel_level = _clip(
        rng.normal(63, 20, n_samples)
        - 10 * orbit_density
        - 0.03 * time_since_last_contact_min
        + rng.normal(0, 5, n_samples),
        2,
        100,
    )
    maneuver_capacity = _clip(
        0.62 * fuel_level + 0.22 * battery_level - 0.12 * cpu_usage + rng.normal(0, 8, n_samples),
        0,
        100,
    )

    health_score = (
        (100 - battery_level) * 0.30
        + np.maximum(internal_temperature - 55, 0) * 0.65
        + (100 - signal_strength) * 0.20
        + np.maximum(time_since_last_contact_min - 180, 0) * 0.08
    )
    sensor_health = np.select(
        [health_score < 18, health_score < 38],
        ["NOMINAL", "DEGRADED"],
        default="CRITICAL",
    )

    object_type_risk = {
        "DEBRIS": 1.0,
        "ROCKET_BODY": 0.86,
        "INACTIVE_SATELLITE": 0.92,
        "ACTIVE_SATELLITE": 0.48,
        "UNKNOWN_OBJECT": 0.77,
    }
    sensor_health_risk = {
        "NOMINAL": 0.0,
        "DEGRADED": 0.55,
        "CRITICAL": 1.0,
    }

    distance_emergency = _sigmoid(140 - distance_km, midpoint=0, steepness=34)
    dist_risk = np.power(distance_emergency, 1.15)
    vel_risk = np.power(_clip((relative_velocity_kms - 0.25) / (19.5 - 0.25), 0, 1), 1.25)
    velocity_spike = _sigmoid(relative_velocity_kms, midpoint=12.3, steepness=1.15)
    size_risk = np.power(_clip((object_size_m - 0.08) / (18.0 - 0.08), 0, 1), 1.05)
    orbit_density_risk = np.power(orbit_density, 1.28)
    battery_risk = np.power(1 - battery_level / 100, 1.05)
    temp_risk = np.power(_clip((internal_temperature + 15) / 110, 0, 1), 1.15)
    signal_risk = np.power(1 - signal_strength / 100, 1.35)
    cpu_risk = np.power(cpu_usage / 100, 1.1)
    contact_risk = np.power(time_since_last_contact_min / 720, 1.05)
    fuel_risk = np.power(1 - fuel_level / 100, 1.2)
    maneuver_risk = np.power(1 - maneuver_capacity / 100, 1.22)
    altitude_risk = altitude_crowding

    close_fast_approach = ((distance_km < 95) & (relative_velocity_kms > 12.8)).astype(float)
    dense_large_object = ((object_size_m > 3.8) & (orbit_density > 0.68)).astype(float)
    limited_escape = ((maneuver_capacity < 32) & (fuel_level < 34)).astype(float)
    sensor_blackout = ((sensor_health == "CRITICAL") & (signal_strength < 42)).astype(float)
    degraded_contact_window = ((sensor_health != "NOMINAL") & (time_since_last_contact_min > 210)).astype(float)

    close_fast_intensity = distance_emergency * velocity_spike
    dense_large_pressure = np.sqrt(size_risk * orbit_density_risk)
    maneuver_fuel_deficit = np.sqrt(maneuver_risk * fuel_risk)
    sensor_signal_failure = np.sqrt(np.vectorize(sensor_health_risk.get)(sensor_health) * signal_risk)
    cpu_temp_stress = np.sqrt(cpu_risk * temp_risk)

    collision_probability = _clip(
        0.27 * dist_risk
        + 0.12 * vel_risk
        + 0.08 * size_risk
        + 0.12 * orbit_density_risk
        + 0.07 * np.vectorize(object_type_risk.get)(object_type)
        + 0.04 * altitude_risk
        + 0.14 * close_fast_intensity
        + 0.07 * dense_large_pressure
        + 0.05 * sensor_signal_failure
        + 0.04 * maneuver_fuel_deficit
        + 0.06 * close_fast_approach
        + 0.05 * dense_large_object
        + rng.normal(0, 0.022, n_samples),
        0.001,
        0.985,
    )

    risk_score = (
        100
        * (
            0.17 * dist_risk
            + 0.11 * vel_risk
            + 0.05 * size_risk
            + 0.09 * orbit_density_risk
            + 0.03 * battery_risk
            + 0.04 * temp_risk
            + 0.08 * signal_risk
            + 0.03 * cpu_risk
            + 0.04 * contact_risk
            + 0.10 * np.vectorize(sensor_health_risk.get)(sensor_health)
            + 0.08 * fuel_risk
            + 0.10 * maneuver_risk
            + 0.17 * collision_probability
            + 0.03 * np.vectorize(object_type_risk.get)(object_type)
            + 0.02 * altitude_risk
            + 0.13 * close_fast_intensity
            + 0.08 * dense_large_pressure
            + 0.09 * maneuver_fuel_deficit
            + 0.09 * sensor_signal_failure
            + 0.05 * cpu_temp_stress
            + 0.05 * close_fast_approach
            + 0.04 * dense_large_object
            + 0.05 * limited_escape
            + 0.05 * sensor_blackout
            + 0.03 * degraded_contact_window
        )
        + rng.normal(0, 2.15, n_samples)
    )
    risk_score = _clip(risk_score, 0, 100)

    satellite_id = [f"SAT-{index:05d}" for index in range(1, n_samples + 1)]

    df = pd.DataFrame(
        {
            "satellite_id": satellite_id,
            "object_type": object_type,
            "distance_km": np.round(distance_km, 3),
            "relative_velocity_kms": np.round(relative_velocity_kms, 3),
            "object_size_m": np.round(object_size_m, 3),
            "altitude_km": np.round(altitude_km, 3),
            "inclination_deg": np.round(inclination_deg, 3),
            "orbit_density": np.round(orbit_density, 4),
            "battery_level": np.round(battery_level, 2),
            "internal_temperature": np.round(internal_temperature, 2),
            "signal_strength": np.round(signal_strength, 2),
            "cpu_usage": np.round(cpu_usage, 2),
            "time_since_last_contact_min": np.round(time_since_last_contact_min, 2),
            "sensor_health": pd.Categorical(sensor_health, categories=SENSOR_HEALTH_LEVELS),
            "fuel_level": np.round(fuel_level, 2),
            "maneuver_capacity": np.round(maneuver_capacity, 2),
            "collision_probability": np.round(collision_probability, 4),
            "risk_score": np.round(risk_score, 4),
        }
    )

    df["risk_level"] = pd.qcut(
        df["risk_score"],
        q=3,
        labels=["LOW", "MEDIUM", "HIGH"],
    )

    return df


def save_dataset(df: pd.DataFrame, output_path: Path = DATA_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    df = generate_orbital_risk_dataset()
    save_path = save_dataset(df)

    print(f"Dataset saved to: {save_path}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Risk level distribution:")
    print(df["risk_level"].value_counts().sort_index())
    print("\nSample rows:")
    print(df.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
