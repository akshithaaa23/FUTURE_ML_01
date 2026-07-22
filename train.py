from sklearn.model_selection import train_test_split
import joblib
from config import MODEL_PATH
from sklearn.ensemble import RandomForestRegressor

from config import TEST_SIZE, RANDOM_STATE


def train_model(df):
    """
    Train the Random Forest model.
    """

    print("\n----- Model Training -----")

    # Features
    X = df.drop(
    columns=[
        "Sales",
        "Order Date",
        "Ship Date",
        "Order ID",
        "Customer ID",
        "Customer Name",
        "Product ID",
        "Product Name",
        "Row ID",
        "Country",
        "City",
        "State",
        "Postal Code",
        "Segment"
    ],
    errors="ignore",
)

    y = df["Sales"]
    # Target
    
    print("\nFeatures used for training:")
    print(X.columns.tolist())

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    # Create model
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE
    )

    # Train model
    model.fit(X_train, y_train)
    # Save the trained model
    joblib.dump(model, MODEL_PATH)
    joblib.dump(X.columns.tolist(), "models/features.pkl")

    print(f"Model saved to {MODEL_PATH}")

    print("Model Trained Successfully!")

    return model, X_test, y_test