import os
import cloudpickle
import pandas as pd
import numpy as np
from sklearn import set_config
import warnings

warnings.filterwarnings("ignore", message="Found unknown categories.*")
set_config(transform_output="pandas")

# ---------------------- FUNCIONES DE ESTRATEGIAS ---------------------- #

def tasa_reposicion(row):
    factor_tiempo = 0.5 if row['es_fin_de_semana'] == 1 and row['stay_nights'] <= 3 else 0.35
    factor_hotel = 0.7 if row['hotel_type'] == 'City Hotel' else 0.55
    factor_review = min(1.0, (20 * row['avg_review']) / 100)
    return factor_tiempo * factor_hotel * factor_review

def exito_A(row):
    return min(1.0, (np.sqrt(row["total_guests"] * row["stay_nights"]) / 2))

def exito_B(row):
    return 0.8 if row["hotel_type"] == "City Hotel" else 0.65

def exito_C(row):
    return 0.5

def exito_D(row):
    return 0.7 if row["hotel_type"] == "Resort Hotel" else 0.55

def calcular_beneficio_roi(row, premio):
    ingresos = row['rate']
    tasa_repo = tasa_reposicion(row)

    if premio == "A":
        if row["board"] in ["BB", "FB", "HB"] or not row["restaurant"]:
            return np.nan
        exito = exito_A(row)
        coste = 4 * row["total_guests"] * row["stay_nights"] + 5

    elif premio == "B":
        if row["total_rooms"] <= 80:
            return np.nan
        exito = exito_B(row)
        coste = 0.09 * ingresos + 5

    elif premio == "C":
        if not row["parking"]:
            return np.nan
        exito = exito_C(row)
        coste = 7 * row["stay_nights"] + 5

    elif premio == "D":
        if not row["pool_and_spa"]:
            return np.nan
        exito = exito_D(row)
        coste = 9 * row["total_guests"] + 5

    else:
        return np.nan

    beneficio = exito * ingresos - (1 - exito) * tasa_repo * ingresos - coste
    return beneficio if beneficio > 0 else np.nan

def asignar_mejor_premio(row):
    beneficios = {
        letra: calcular_beneficio_roi(row, letra)
        for letra in ["A", "B", "C", "D"]
    }
    mejor = max(beneficios.items(), key=lambda x: x[1] if pd.notna(x[1]) else -np.inf)
    return mejor[0] if pd.notna(mejor[1]) else np.nan

# ---------------------- CARGA Y TRANSFORMACIÓN ---------------------- #

def get_X():
    df = pd.read_csv(os.getenv("INFERENCE_DATA_PATH", "bookings_test.csv"))
    hotels = pd.read_csv("hotels.csv")

    for col in ['arrival_date', 'booking_date', 'reservation_status_date']:
        df[col] = pd.to_datetime(df[col])

    df = df.merge(hotels, how="left", on="hotel_id")
    df.rename(columns={'country_x': 'country_cliente', 'country_y': 'country_hotel'}, inplace=True)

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

    df_original = df.copy()

    X = df.drop(columns=['arrival_date', 'booking_date', 'reservation_status_date', 'reservation_status'])
    return X, df_original

def get_pipeline():
    with open(os.getenv("MODEL_PATH", "pipeline_xgb.cloudpkl"), mode="rb") as f:
        pipe = cloudpickle.load(f)
    return pipe

# ---------------------- EJECUCIÓN PRINCIPAL ---------------------- #

if __name__ == "__main__":
    X, df_original = get_X()
    pipe = get_pipeline()

    probas = pipe.predict_proba(X)[:, 1]
    df_original["prob_cancel"] = probas

    # Filtrar reservas con riesgo de cancelación
    df_riesgo = df_original[df_original["prob_cancel"] >= 0.3].copy()

    # Imputaciones mínimas
    df_riesgo["stay_nights"] = df_riesgo.get("stay_nights", 2).fillna(2)
    df_riesgo["total_guests"] = df_riesgo.get("total_guests", 2).fillna(2)
    df_riesgo["rate"] = df_riesgo.get("rate", 250).fillna(250)
    df_riesgo["board"] = df_riesgo.get("board", "SC").fillna("SC")

    # Asignar mejor premio
    df_riesgo["premio"] = df_riesgo.apply(asignar_mejor_premio, axis=1)

    # Crear archivo de salida
    df_entrega = pd.DataFrame(index=df_original.index)
    df_entrega["premio"] = pd.Series(dtype="object")
    df_entrega.loc[df_riesgo.index, "premio"] = df_riesgo["premio"]

    df_entrega.to_csv("output_predictions.csv", index=False)
    print("✅ Archivo output_predictions.csv generado con columna 'premio'")
    print(df_entrega["premio"].value_counts(dropna=False).to_string())
