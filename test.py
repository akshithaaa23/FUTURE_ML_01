from src.save_predictions import save_predictions 
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.feature_engineering import create_features
from src.train import train_model
from src.evaluate import evaluate_model

# Load data
df = load_data()

# Preprocess
df = preprocess_data(df)

# Feature Engineering
df = create_features(df)
print(df.columns.tolist())

# Train model
model, X_test, y_test = train_model(df)

# Evaluate model
predictions = evaluate_model(model, X_test, y_test)

save_predictions(y_test, predictions)

print("\nProject executed successfully!")