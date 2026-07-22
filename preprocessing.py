import pandas as pd


def preprocess_data(df):
    """
    Clean and preprocess the dataset.
    """

    print("\n----- Preprocessing Data -----")

    # Check missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Convert Order Date to datetime
    df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    dayfirst=True,
    errors="coerce"


)
    print("\nData Types:")
    print(df.dtypes)

    print("\nPreprocessing Completed Successfully!")

    return df