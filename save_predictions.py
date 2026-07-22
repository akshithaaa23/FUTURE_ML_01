import pandas as pd

from config import PREDICTION_PATH


def save_predictions(y_test, predictions):
    """
    Save actual and predicted sales.
    """

    results = pd.DataFrame({
        "Actual Sales": y_test,
        "Predicted Sales": predictions
    })

    results.to_csv(PREDICTION_PATH, index=False)

    print(f"Predictions saved to {PREDICTION_PATH}")