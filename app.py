from flask import Flask, render_template, request, jsonify
import os
import uuid
from pathlib import Path
from ocr_receta import procesar_receta, formatear_resultados_esteticos

# --- CONFIGURACIÓN DE LA APLICACIÓN ---
app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# --- RUTAS DE LA APLICACIÓN ---


@app.route("/")
def index():
    """Muestra la página principal (index.html)."""
    return render_template("index.html")


@app.route("/procesar", methods=["POST"])
def procesar_imagen():
    """Recibe una imagen, la procesa y devuelve el resultado."""
    if "file" not in request.files:
        return jsonify({"error": "No se encontró el archivo"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No se seleccionó ningún archivo"}), 400

    if file:
        filename = str(uuid.uuid4()) + Path(file.filename).suffix
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        try:
            # 1. Procesar la receta para obtener el JSON
            resultados_json = procesar_receta(filepath)

            # 2. Llamar a la función para formatear el resultado
            texto_formateado = formatear_resultados_esteticos(resultados_json)

            # 3. Enviar el texto formateado a la página web
            return jsonify({"reporte_texto": texto_formateado})

        except Exception as e:
            print(f"Error al procesar: {e}")
            return (
                jsonify({"error": f"Ocurrió un error al procesar la imagen: {e}"}),
                500,
            )
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)


# --- BLOQUE PARA INICIAR EL SERVIDOR (LA PARTE QUE FALTABA) ---
if __name__ == "__main__":
    # Esto le dice a Flask que inicie el servidor de desarrollo.
    # debug=True hace que se reinicie automáticamente si haces cambios en el código.
    print("🚀 Iniciando servidor Flask en http://127.0.0.1:5000")
    app.run(debug=True)
