import pickle
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

from tests.test_data import make_small_df


def build_model():
    numeric_features = ["latitude", "longitude", "accommodates", "bathrooms",
                        "bedrooms", "beds", "minimum_nights"]
    categorical_features = ["neighbourhood_cleansed", "property_type", "room_type"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=5, random_state=42)),
    ])


def test_pipeline_fit_predict_and_shape():
    df = make_small_df()
    X = df.drop(columns=["price"])
    y = df["price"]

    model = build_model()
    model.fit(X, y)

    preds = model.predict(X)

    assert preds.shape == (len(X),)
    assert not np.isnan(preds).any()


def test_pipeline_save_load(tmp_path):
    df = make_small_df()
    X = df.drop(columns=["price"])
    y = df["price"]

    model = build_model()
    model.fit(X, y)

    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)

    with open(path, "rb") as f:
        loaded = pickle.load(f)

    preds1 = model.predict(X)
    preds2 = loaded.predict(X)

    assert np.allclose(preds1, preds2)
