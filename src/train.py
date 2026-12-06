import os
import boto3
import pandas as pd
from io import BytesIO
import pickle
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def main():
    # 1. Читаем переменные окружения (в Docker они будут передаваться извне)
    aws_key = os.environ.get('ACCESS_KEY')
    aws_secret = os.environ.get('SECRET_KEY')
    bucket = os.environ.get('S3_BUCKET')
    file_key = os.environ.get('S3_KEY')
    
    print(f"Загрузка данных из s3://{bucket}/{file_key}...")
    
    # 2. Подключаемся к S3
    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        aws_access_key_id=aws_key,
        aws_secret_access_key=aws_secret,
        region_name="ru-central1"
    )
    
    response = s3.get_object(Bucket=bucket, Key=file_key)
    df = pd.read_csv(BytesIO(response['Body'].read()))
    print(f"Данные загружены. Размер: {df.shape}")
    
    # 3. Подготовка данных
    cols_to_drop = ['listing_id', 'snapshot_date']
    df_clean = df.drop(columns=cols_to_drop, errors='ignore')
    
    X = df_clean.drop(columns=['price'])
    y = df_clean['price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Pipeline
    numeric_features = ['latitude', 'longitude', 'accommodates', 'bathrooms', 
                        'bedrooms', 'beds', 'minimum_nights']
    categorical_features = ['neighbourhood_cleansed', 'property_type', 'room_type']
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    
    # 5. Обучение и оценка
    print("Обучение модели...")
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"RMSE на тесте: {rmse:.2f}")
    
    # 6. Сохранение модели
    # Важно: сохраняем в папку /app/model (её мы привяжем к volume в Docker Compose)
    os.makedirs('/app/model', exist_ok=True)
    with open('/app/model/model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    print("Модель сохранена в /app/model/model.pkl")

if __name__ == "__main__":
    main()
