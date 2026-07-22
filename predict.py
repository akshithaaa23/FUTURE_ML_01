import joblib
import pandas as pd

from config import MODEL_PATH


def predict_sales(input_data):
    """
    Predict sales using the saved model.
    """

    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Convert input into DataFrame
    input_df = pd.DataFrame([input_data])

    # Predict
    prediction = model.predict(input_df)

    return prediction[0]