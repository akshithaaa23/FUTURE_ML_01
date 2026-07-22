import pandas as pd


def create_features(df):
    """
    Create features for machine learning.
    """

    print("\n----- Feature Engineering -----")

    # Date features
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Day"] = df["Order Date"].dt.day

    # Convert categorical columns into numerical columns
    categorical_columns = [
    "Category",
    "Sub-Category",
    "Region",
    "Ship Mode",
    "Segment"

    ]

    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        drop_first=True
    )

    print("Feature Engineering Completed!")

    return df