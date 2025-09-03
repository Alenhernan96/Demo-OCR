# Usar una imagen base de Python oficial
FROM python:3.11-slim

# Instalar la librería de sistema para pyzbar
RUN apt-get update && apt-get install -y libzbar0

# Establecer el directorio de trabajo
WORKDIR /app

# Copiar el archivo de requerimientos
COPY requirements.txt .

# Instalar las librerías de Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el resto de los archivos de tu aplicación
COPY . .

# Comando para iniciar el servidor web
CMD ["gunicorn", "--bind", "0.0.0.0:10000", "app:app"]