from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parents[1]

if __package__ in {None, ""}:
    import sys

    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    from src.generate_dataset import DATA_PATH, generate_orbital_risk_dataset, save_dataset
else:
    from .generate_dataset import DATA_PATH, generate_orbital_risk_dataset, save_dataset


matplotlib.use("Agg")
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")

OUTPUTS_DIR = ROOT_DIR / "outputs"
MODELS_DIR = ROOT_DIR / "models"
DATASET_PATH = DATA_PATH
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
METRICS_PATH = OUTPUTS_DIR / "metrics_comparison.csv"

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "mlp": "MLPClassifier",
    "xgboost": "XGBClassifier",
}


def ensure_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    if dataset_path.exists():
        return pd.read_csv(dataset_path)

    df = generate_orbital_risk_dataset()
    save_dataset(df, dataset_path)
    return df


def get_feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    target_col = "risk_level"
    drop_cols = {"risk_level", "risk_score", "satellite_id"}
    feature_cols = [column for column in df.columns if column not in drop_cols]

    categorical_cols = ["object_type", "sensor_health"]
    numeric_cols = [column for column in feature_cols if column not in categorical_cols]

    if target_col not in df.columns:
        raise ValueError("Target column 'risk_level' not found in dataset.")

    return feature_cols, numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        verbose_feature_names_out=False,
    )


def build_model_pipelines(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
                ("model", LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42)),
            ]
        ),
        "mlp": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(96, 48),
                        activation="relu",
                        alpha=0.0007,
                        batch_size=64,
                        learning_rate_init=0.0008,
                        max_iter=650,
                        early_stopping=True,
                        n_iter_no_change=25,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
                (
                    "model",
                    XGBClassifier(
                        objective="multi:softprob",
                        num_class=3,
                        n_estimators=475,
                        max_depth=6,
                        learning_rate=0.055,
                        subsample=0.92,
                        colsample_bytree=0.94,
                        reg_lambda=1.0,
                        min_child_weight=2,
                        eval_metric="mlogloss",
                        tree_method="hist",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def plot_risk_distribution(df: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    order = ["LOW", "MEDIUM", "HIGH"]
    sns.countplot(
        data=df,
        x="risk_level",
        order=order,
        hue="risk_level",
        hue_order=order,
        palette="viridis",
        legend=False,
        ax=axis,
    )
    axis.set_title("Distribuicao das Classes de Risco")
    axis.set_xlabel("Nivel de Risco")
    axis.set_ylabel("Quantidade")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "risk_level_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_confusion_matrix(
    y_true_labels: np.ndarray,
    y_pred_labels: np.ndarray,
    model_name: str,
    output_name: str,
) -> None:
    labels = ["LOW", "MEDIUM", "HIGH"]
    matrix = confusion_matrix(y_true_labels, y_pred_labels, labels=labels)
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        ax=axis,
    )
    axis.set_title(f"Matriz de Confusao - {model_name}")
    axis.set_xlabel("Previsto")
    axis.set_ylabel("Real")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / output_name, dpi=300, bbox_inches="tight")
    plt.close(figure)


def evaluate_models(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, dict[str, Any]]]:
    metrics_rows: list[dict[str, Any]] = []
    reports: dict[str, dict[str, Any]] = {}

    for model_key, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        y_test_labels = label_encoder.inverse_transform(y_test)
        y_pred_labels = label_encoder.inverse_transform(y_pred)

        metrics = {
            "model": MODEL_LABELS[model_key],
            "model_key": model_key,
            "accuracy": accuracy_score(y_test_labels, y_pred_labels),
            "precision_macro": precision_score(
                y_test_labels,
                y_pred_labels,
                average="macro",
                zero_division=0,
            ),
            "recall_macro": recall_score(
                y_test_labels,
                y_pred_labels,
                average="macro",
                zero_division=0,
            ),
            "f1_macro": f1_score(
                y_test_labels,
                y_pred_labels,
                average="macro",
                zero_division=0,
            ),
        }
        metrics_rows.append(metrics)

        report = classification_report(
            y_test_labels,
            y_pred_labels,
            output_dict=True,
            zero_division=0,
        )
        reports[model_key] = {
            "classification_report": report,
            "classification_report_text": classification_report(
                y_test_labels,
                y_pred_labels,
                zero_division=0,
            ),
        }

        output_name = {
            "logistic_regression": "confusion_matrix_logistic_regression.png",
            "mlp": "confusion_matrix_mlp.png",
            "xgboost": "confusion_matrix_xgboost.png",
        }[model_key]
        plot_confusion_matrix(y_test_labels, y_pred_labels, MODEL_LABELS[model_key], output_name)

    metrics_df = pd.DataFrame(metrics_rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(METRICS_PATH, index=False)
    return metrics_df, pipelines, reports


def plot_feature_importance_xgboost(xgb_pipeline: Pipeline) -> list[str]:
    preprocessor = xgb_pipeline.named_steps["preprocessor"]
    model = xgb_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out().tolist()

    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .head(15)
    )

    figure, axis = plt.subplots(figsize=(10, 7))
    sns.barplot(
        data=importance_df,
        x="importance",
        y="feature",
        hue="feature",
        palette="crest",
        legend=False,
        ax=axis,
    )
    axis.set_title("Top 15 Features - XGBoost")
    axis.set_xlabel("Importancia")
    axis.set_ylabel("Feature")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "feature_importance_xgboost.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    return feature_names


def plot_shap_summary(
    xgb_pipeline: Pipeline,
    X_reference: pd.DataFrame,
    max_samples: int = 400,
) -> None:
    import shap

    preprocessor = xgb_pipeline.named_steps["preprocessor"]
    model = xgb_pipeline.named_steps["model"]

    transformed = preprocessor.transform(X_reference)
    feature_names = preprocessor.get_feature_names_out()

    sample_size = min(max_samples, transformed.shape[0])
    transformed_sample = transformed[:sample_size]
    sample_frame = pd.DataFrame(transformed_sample, columns=feature_names)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample_frame)

    if isinstance(shap_values, list):
        shap_values_for_plot = np.mean(np.abs(np.stack(shap_values, axis=-1)), axis=-1)
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values_for_plot = np.mean(np.abs(shap_values), axis=2)
    else:
        shap_values_for_plot = shap_values

    plt.figure(figsize=(11, 7))
    shap.summary_plot(
        shap_values_for_plot,
        sample_frame,
        feature_names=feature_names,
        show=False,
    )
    plt.title("SHAP Summary - XGBoost")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_pca_risk_classes(
    best_pipeline: Pipeline,
    X_full: pd.DataFrame,
    y_full_labels: np.ndarray,
) -> None:
    transformed = best_pipeline.named_steps["preprocessor"].transform(X_full)
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(transformed)

    pca_df = pd.DataFrame(
        {
            "PC1": components[:, 0],
            "PC2": components[:, 1],
            "risk_level": y_full_labels,
        }
    )

    figure, axis = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="risk_level",
        hue_order=["LOW", "MEDIUM", "HIGH"],
        palette={"LOW": "#2a9d8f", "MEDIUM": "#e9c46a", "HIGH": "#e76f51"},
        alpha=0.75,
        s=42,
        ax=axis,
    )
    axis.set_title("PCA das Classes de Risco Orbital")
    axis.set_xlabel("Componente Principal 1")
    axis.set_ylabel("Componente Principal 2")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "pca_risk_classes.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def persist_artifacts(
    best_model_key: str,
    best_pipeline: Pipeline,
    label_encoder: LabelEncoder,
    metrics_df: pd.DataFrame,
    reports: dict[str, dict[str, Any]],
    feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    best_metrics_row = metrics_df.loc[metrics_df["model_key"] == best_model_key].iloc[0].to_dict()

    metadata = {
        "project": "OrbitShield Risk AI",
        "best_model_key": best_model_key,
        "best_model_name": MODEL_LABELS[best_model_key],
        "target_classes": label_encoder.classes_.tolist(),
        "feature_columns": feature_cols,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "dropped_columns": ["satellite_id", "risk_score"],
        "selection_metric": "f1_macro",
        "best_model_metrics": best_metrics_row,
        "all_model_metrics": metrics_df.to_dict(orient="records"),
        "classification_reports": reports,
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train() -> dict[str, Any]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = ensure_dataset()
    plot_risk_distribution(df)

    feature_cols, numeric_cols, categorical_cols = get_feature_lists(df)
    X = df[feature_cols]
    y = df["risk_level"].astype(str)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.3,
        random_state=42,
        stratify=y_encoded,
    )

    pipelines = build_model_pipelines(numeric_cols, categorical_cols)
    metrics_df, fitted_pipelines, reports = evaluate_models(
        pipelines,
        X_train,
        X_test,
        y_train,
        y_test,
        label_encoder,
    )

    best_row = metrics_df.iloc[0]
    best_model_key = str(best_row["model_key"])
    best_pipeline = fitted_pipelines[best_model_key]

    feature_names = plot_feature_importance_xgboost(fitted_pipelines["xgboost"])
    plot_shap_summary(fitted_pipelines["xgboost"], X_test.reset_index(drop=True))
    plot_pca_risk_classes(best_pipeline, X.reset_index(drop=True), y.to_numpy())
    persist_artifacts(
        best_model_key,
        best_pipeline,
        label_encoder,
        metrics_df,
        reports,
        feature_cols,
        numeric_cols,
        categorical_cols,
    )

    return {
        "metrics_df": metrics_df,
        "best_model_key": best_model_key,
        "best_model_name": MODEL_LABELS[best_model_key],
        "feature_names": feature_names,
        "reports": reports,
    }


def main() -> None:
    results = train()

    print("Metrics comparison:")
    print(results["metrics_df"].to_string(index=False))
    print(f"\nBest model: {results['best_model_name']} ({results['best_model_key']})")
    print("\nClassification reports:")
    for model_key, report_data in results["reports"].items():
        print(f"\n=== {MODEL_LABELS[model_key]} ===")
        print(report_data["classification_report_text"])


if __name__ == "__main__":
    main()
