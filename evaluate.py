from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model.
    """

    print("\n----- Model Evaluation -----")

    # Predict on test data
    predictions = model.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"MAE Score : {mae:.2f}")
    print(f"MSE Score : {mse:.2f}")
    print(f"R2 Score  : {r2:.4f}")

    return predictions