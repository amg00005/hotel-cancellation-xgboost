<p align="center"><img src="assets/cabecera.svg" alt="Hotel con ventanas que se apagan" width="100%"></p>

# Predicción de cancelaciones de hotel

Modelo que calcula qué reservas se van a cancelar en los 30 días previos a la llegada y propone un regalo para retener a cada cliente. Trabajo final de Aprendizaje Automático (UAX).

**Autora:** Amaia Martín Grande

## Cómo funciona

1. `train.py` prepara las reservas, crea variables (antelación, precio por persona y noche, fin de semana...) y entrena un XGBoost.
2. `inference.py` calcula el riesgo de cada reserva. Si llega a 0,3, compara cuatro regalos y elige el que deja más beneficio, si alguno lo deja.
3. `evaluate.py` mide el modelo con un 20 % de reservas que no ha visto.

| Regalo | Condición | Coste |
|---|---|---|
| A. Desayuno | Hotel con restaurante y reserva sin desayuno | 4 por persona y noche + 5 |
| B. Mejor habitación | Hotel con más de 80 habitaciones | 9 % de la tarifa + 5 |
| C. Parking | Hotel con parking | 7 por noche + 5 |
| D. Spa | Hotel con piscina y spa | 9 por persona + 5 |

## Resultados

Con las reservas de prueba y umbral de 0,3:

| Métrica | Valor |
|---|---|
| AUC | 0,906 |
| Precisión en cancelaciones | 0,61 |
| Recall en cancelaciones | 0,71 |

El modelo detecta 7 de cada 10 cancelaciones, y 6 de cada 10 avisos son correctos. La probabilidad de que cada regalo funcione es un supuesto del enunciado, no un dato medido.

La primera versión usaba `reservation_status` como variable. Esa columna ya dice si la reserva se canceló, así que inflaba el AUC hasta 0,998. Aquí está corregido.

## Cómo ejecutarlo

Los datos de reservas son material de la asignatura y no se incluyen. Guarda `bookings_train.csv` y `bookings_test.csv` en la raíz.

```bash
pip install -r requirements.txt
python evaluate.py
python train.py
python inference.py
```

Con Docker:

```bash
docker build -t hotel-xgb-model .
docker run -v $(pwd):/app -e SCRIPT_TO_RUN=train hotel-xgb-model
docker run -v $(pwd):/app -e SCRIPT_TO_RUN=inference hotel-xgb-model
```
