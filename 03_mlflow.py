import os
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from io import BytesIO
import boto3

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

env_vars = {}
with open(".env", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            env_vars[key.strip()] = value.strip()

s3_client = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=env_vars.get("access_key"),
    aws_secret_access_key=env_vars.get("secret_key"),
    region_name="ru-central1",
)

response = s3_client.get_object(
    Bucket=env_vars.get("S3_BUCKET"),
    Key=env_vars.get("S3_KEY"),
)
df = pd.read_csv(BytesIO(response["Body"].read()))
df = df.drop(columns=["listing_id", "snapshot_date"], errors="ignore")

X = df.drop(columns=["price"])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

numeric_features = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights"
]
categorical_features = [
    "neighbourhood_cleansed", "property_type", "room_type"
]

def build_pipeline(n_estimators, max_depth):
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
        ("regressor", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
        )),
    ])

mlflow.set_experiment("airbnb_price")

runs = [
    {"n_estimators": 50, "max_depth": 10},
    {"n_estimators": 100, "max_depth": 20},
]

for params in runs:
    with mlflow.start_run():
        mlflow.log_params(params)

        model = build_pipeline(**params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)

        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )

        print(f"params={params}, RMSE={rmse:.2f}, MAE={mae:.2f}")

runs_df = mlflow.search_runs(experiment_names=["airbnb_price"])
print(runs_df[["run_id", "params.n_estimators", "params.max_depth", "metrics.rmse", "metrics.mae"]])
