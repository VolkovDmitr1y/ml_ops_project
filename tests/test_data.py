import pandas as pd
from sklearn.model_selection import train_test_split


def make_small_df():
    return pd.DataFrame({
        "latitude": [51.4, 51.5, 51.6, 51.7],
        "longitude": [-0.1, -0.2, 0.1, 0.2],
        "accommodates": [2, 3, 4, 5],
        "bathrooms": [1.0, 1.0, 2.0, 2.0],
        "bedrooms": [1.0, 2.0, 2.0, 3.0],
        "beds": [1.0, 2.0, 2.0, 3.0],
        "minimum_nights": [1.0, 2.0, 1.0, 2.0],
        "neighbourhood_cleansed": ["Wandsworth", "Westminster", "Croydon", "Croydon"],
        "property_type": ["Entire rental unit", "Entire condo", "Entire place", "Private room in home"],
        "room_type": ["Entire home/apt", "Entire home/apt", "Entire home/apt", "Private room"],
        "price": [130.0, 232.0, 216.0, 86.0],
    })


def test_split_and_columns():
    df = make_small_df()
    X = df.drop(columns=["price"])
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    assert len(X_train) == 3
    assert len(X_test) == 1
    assert "price" not in X.columns
    assert y.name == "price"
