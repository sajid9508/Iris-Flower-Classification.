"""
Iris Flower Classification - Training & Evaluation Script

Loads the Scikit-learn Iris dataset, performs exploratory data analysis,
generates visualizations, trains Logistic Regression and K-Nearest Neighbors
models with feature scaling, evaluates them on a stratified 80/20 test split,
and saves all plots to the outputs/ directory.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.feature_selection import f_classif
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_output_dir() -> Path:
    """Return the outputs directory path relative to the Task 1 project root."""
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_data() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load the Iris dataset and return a DataFrame, feature names, and target names."""
    iris = load_iris()
    feature_names = list(iris.feature_names)
    target_names = list(iris.target_names)

    df = pd.DataFrame(iris.data, columns=feature_names)
    df["target"] = iris.target
    df["species"] = df["target"].map(dict(enumerate(target_names)))
    return df, feature_names, target_names


def run_eda(df: pd.DataFrame, feature_names: list[str]) -> None:
    """Print dataset shape, data types, missing values, summary stats, and class counts."""
    print("=== 1. Dataset Overview ===")
    print(f"Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDescriptive Statistics:")
    print(df[feature_names].describe().round(3))

    print("\nClass Distribution:")
    print(df["species"].value_counts())


def create_visualizations(
    df: pd.DataFrame, feature_names: list[str], output_dir: Path
) -> None:
    """Generate and save pairplot and feature boxplots grouped by species."""
    sns.set_theme(style="whitegrid", palette="Set2")

    # Pairplot
    pair_grid = sns.pairplot(
        df[feature_names + ["species"]],
        hue="species",
        diag_kind="kde",
        corner=False,
        plot_kws={"alpha": 0.8, "s": 45},
    )
    pair_grid.figure.suptitle(
        "Iris Dataset Feature Pairplot by Species", y=1.02, fontsize=14, fontweight="bold"
    )
    pair_grid.savefig(output_dir / "pairplot.png", dpi=300, bbox_inches="tight")
    plt.close(pair_grid.figure)

    # Boxplots for all four features
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()
    for idx, feature in enumerate(feature_names):
        sns.boxplot(
            data=df,
            x="species",
            y=feature,
            hue="species",
            ax=axes[idx],
            legend=False,
        )
        axes[idx].set_title(f"{feature.title()} by Species", fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Species")
        axes[idx].set_ylabel(feature)

    fig.suptitle(
        "Distribution of Iris Physical Measurements by Species",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    fig.savefig(output_dir / "boxplots.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_features(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Compute ANOVA F-scores to quantify how well each feature separates species."""
    X = df[feature_names]
    y = df["target"]
    f_scores, p_values = f_classif(X, y)

    importance_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "ANOVA_F_Score": np.round(f_scores, 2),
            "p_value": p_values,
        }
    ).sort_values(by="ANOVA_F_Score", ascending=False)

    print("\n=== 2. Feature Importance (ANOVA F-Test) ===")
    print(importance_df.to_string(index=False))
    return importance_df


def plot_confusion_matrix(
    cm: np.ndarray,
    target_names: list[str],
    model_name: str,
    save_path: Path,
) -> None:
    """Plot and save a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar=False,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("Actual Species")
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(
    df: pd.DataFrame,
    feature_names: list[str],
    target_names: list[str],
    output_dir: Path,
) -> pd.DataFrame:
    """Split data, train Logistic Regression and KNN, evaluate, and save plots."""
    X = df[feature_names]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n=== 3. Train-Test Split ===")
    print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "K-Nearest Neighbors (KNN)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }

    cm_filenames = {
        "Logistic Regression": "confusion_matrix_logistic.png",
        "K-Nearest Neighbors (KNN)": "confusion_matrix_knn.png",
    }

    results = []
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted")
        rec = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")
        cm = confusion_matrix(y_test, y_pred)

        print(f"\n=== Model Evaluation: {name} ===")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=target_names))

        plot_confusion_matrix(cm, target_names, name, output_dir / cm_filenames[name])

        results.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Precision (Weighted)": prec,
                "Recall (Weighted)": rec,
                "F1-Score (Weighted)": f1,
            }
        )

    comparison_df = pd.DataFrame(results)
    print("\n=== 4. Model Comparison ===")
    print(comparison_df.to_string(index=False))

    # Model accuracy comparison bar chart
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = sns.barplot(
        data=comparison_df,
        x="Model",
        y="Accuracy",
        hue="Model",
        palette=["#2b6cb0", "#38a169"],
        legend=False,
        ax=ax,
    )
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Accuracy Comparison (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Classification Model")
    ax.set_ylabel("Accuracy")

    for container in bars.containers:
        ax.bar_label(container, fmt="%.4f", padding=4, fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return comparison_df


def main() -> None:
    """Run the full Iris classification pipeline."""
    output_dir = get_output_dir()
    df, feature_names, target_names = load_data()
    run_eda(df, feature_names)
    create_visualizations(df, feature_names, output_dir)
    analyze_features(df, feature_names)
    train_and_evaluate(df, feature_names, target_names, output_dir)
    print(f"\nAll visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
