import os
import pandas as pd
import numpy as np
import cloudpickle
from sklearn import set_config
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
import warnings

warnings.filterwarnings("ignore")
set_config(transform_output="pandas")

def get_X_y():
    # Carga de datos
    bookings = pd.read_csv(os.getenv("TRAIN_DATA_PATH", "bookings_train.csv"))
    hotels = pd.read_csv("hotels.csv")

    # Transformaciones de fechas
    bookings['arrival_date'] = pd.to_datetime(bookings['arrival_date'])
    bookings['booking_date'] = pd.to_datetime(bookings['booking_date'])
    bookings['reservation_status_date'] = pd.to_datetime(bookings['reservation_status_date'])

    # Creación de variable target
    bookings = bookings[bookings['reservation_status'] != 'Booked'].copy()
    bookings['target_cancelacion_30dias'] = 0
    dias = (bookings['arrival_date'] - bookings['reservation_status_date']).dt.days
    bookings.loc[(bookings['reservation_status'] == 'Canceled') & (dias <= 30), 'target_cancelacion_30dias'] = 1
    bookings['target_cancelacion_30dias'] = bookings['target_cancelacion_30dias'].astype(int)

    # Unión de datasets
    df = bookings.merge(hotels, how='left', on='hotel_id')
    df.rename(columns={'country_x': 'country_cliente', 'country_y': 'country_hotel'}, inplace=True)

    # Feature Engineering
    df['dias_anticipacion'] = (df['arrival_date'] - df['booking_date']).dt.days
    df['mes_llegada'] = df['arrival_date'].dt.month
    df['es_fin_de_semana'] = df['arrival_date'].dt.weekday.isin([4, 5, 6]).astype(int)
    df['viaje_en_grupo'] = (df['total_guests'] > 2).astype(int)
    df['precio_por_persona_noche'] = df['rate'] / (df['stay_nights'] * df['total_guests'])
    df['precio_por_persona_noche'] = df['precio_por_persona_noche'].replace([np.inf, -np.inf], np.nan)
    df['es_ultima_hora'] = (df['dias_anticipacion'] < 3).astype(int)
    df['estancia_larga'] = (df['stay_nights'] > 5).astype(int)

    def categorizar_precio(valor):
        if valor < 25:
            return 'bajo'
        elif valor < 50:
            return 'medio'
        else:
            return 'alto'

    df['precio_categoria'] = df['precio_por_persona_noche'].apply(categorizar_precio).astype(str)
    df['required_car_parking_spaces'] = df['required_car_parking_spaces'].fillna(0)

    # Definición de X e y
    y = df['target_cancelacion_30dias']
    X = df.drop(columns=['target_cancelacion_30dias', 'arrival_date', 'booking_date', 'reservation_status_date', 'hotel_id',
                         'reservation_status'])  # el estado final revela la respuesta: no puede ser una variable

    return X, y

def get_pipeline():
    X, _ = get_X_y()
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = [col for col in X.columns if col not in num_cols]

    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols)
    ])

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(objective='binary:logistic', eval_metric='logloss', random_state=42))
    ])

    return pipeline

def save_pipeline(pipe):
    with open(os.getenv("MODEL_PATH", "pipeline_xgb.cloudpkl"), mode="wb") as f:
        cloudpickle.dump(pipe, f)

if __name__ == "__main__":
    X, y = get_X_y()
    pipe = get_pipeline()
    pipe.fit(X, y)
    save_pipeline(pipe)
