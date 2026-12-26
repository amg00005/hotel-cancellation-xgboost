FROM python:3.12-slim

# Variable para elegir si se ejecuta entrenamiento o inferencia
ENV SCRIPT_TO_RUN=train

# Establece el directorio de trabajo
WORKDIR /app

# Copia todos los archivos al contenedor
COPY . /app

# Instala las dependencias necesarias
RUN pip install -r requirements.txt

# Variables de entorno para rutas
ENV INFERENCE_DATA_PATH=/app/bookings_test.csv
ENV TRAIN_DATA_PATH=/app/bookings_train.csv
ENV MODEL_PATH=/app/pipeline_xgb.cloudpkl

# === INSTRUCCIONES DE USO ===
# Para construir la imagen:
# docker build -t hotel-xgb-model .

# Para entrenar el modelo:
# docker run -v $(pwd):/app -e SCRIPT_TO_RUN=train hotel-xgb-model

# Para realizar inferencia:
# docker run -v $(pwd):/app -e SCRIPT_TO_RUN=inference hotel-xgb-model

CMD ["sh", "-c", "python -m $SCRIPT_TO_RUN"]