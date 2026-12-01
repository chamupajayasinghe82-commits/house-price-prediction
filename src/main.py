
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from src.config.config import (
    DATA_PATH, INFERENCE_PATH, PROCESSED_PATH,
    MODEL_PATH, OUTPUT_DIR, FEATURES, TARGET,
    RANDOM_STATE, TEST_SIZE
)

from src.data_preprocessing import load_data
from src.train_model import train_model
from src.evaluate_model import evaluate_model
from src.predict import predict_houses
from src.utils.io_utils import save_model, save_metrics
from src.utils.logger import get_logger


def main():
    log = get_logger()

    # Load and preprocess data
    df = load_data(DATA_PATH)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Loaded %s housing records", len(df))

    # Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES],
        df[TARGET],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    # Train both models
    models = {
        "Linear Regression": train_model(
            X_train, y_train, "linear"
        ),
        "Random Forest": train_model(
            X_train, y_train, "random_forest"
        )
    }

    results = {}

    # Evaluate and save both models
    for name, model in models.items():

        metrics = evaluate_model(model, X_test, y_test)
        results[name] = metrics

        print(f"\n{name}")
        print("-" * 40)

        for metric, value in metrics.items():
            print(f"{metric}: {value:,.4f}")

        filename = name.lower().replace(" ", "_")

        save_model(
            model,
            MODEL_PATH.parent / f"{filename}.joblib"
        )

        predictions = predict_houses(model, INFERENCE_PATH)

        predictions.to_csv(
            OUTPUT_DIR / f"{filename}_predictions.csv",
            index=False
        )

    # Save model comparison
    comparison = pd.DataFrame(results).T

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv"
    )

    save_metrics(results, OUTPUT_DIR / "metrics.json")

    # Generate comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    comparison["RMSE"].plot(
        kind="bar",
        ax=axes[0],
        color=["steelblue", "seagreen"]
    )

    axes[0].set_title("RMSE Comparison")
    axes[0].set_ylabel("Prediction Error")
    axes[0].tick_params(axis="x", rotation=0)

    comparison["R2"].plot(
        kind="bar",
        ax=axes[1],
        color=["steelblue", "seagreen"]
    )

    axes[1].set_title("R2 Score Comparison")
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "model_comparison.png",
        dpi=300
    )

    plt.close(fig)

    print("\nModel Comparison:")
    print(comparison)

    log.info("Pipeline completed successfully")

    return results
