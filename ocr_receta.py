import easyocr
import re
import pandas as pd
from pathlib import Path
import cv2
from pyzbar.pyzbar import decode
from rapidfuzz import fuzz
from datetime import datetime

# ==============================================================================
# ⚙️ INICIALIZACIÓN DE MODELOS (se hace una sola vez cuando arranca el servidor)
# ==============================================================================
print("🧠 Inicializando EasyOCR... (Esto puede tardar al iniciar el servidor)")
reader = easyocr.Reader(["es"], gpu=False)
print("✅ EasyOCR listo.")

# ==============================================================================
# 📚 FUNCIONES AUXILIARES Y DE EXTRACCIÓN
# ==============================================================================


def buscar_en_vademecum(df_vademecum, troquel):
    """Busca un troquel en el DataFrame del vademécum."""
    try:
        fila = df_vademecum.loc[df_vademecum["ean"] == int(troquel)]
        if not fila.empty:
            return (
                str(fila.iloc[0]["marca"]).strip(),
                str(fila.iloc[0]["monodroga"]).strip(),
            )
    except (ValueError, KeyError):
        return None, None
    return None, None


def obtener_medicamentos_por_troquel(image_path, df_vademecum):
    """Usa Pyzbar para leer códigos de barras y los busca en el Vademécum."""
    medicamentos = []
    try:
        img = cv2.imread(str(image_path))
        codigos_detectados = decode(img)
        troqueles = [
            c.data.decode("utf-8")
            for c in codigos_detectados
            if c.data.decode("utf-8").isdigit()
            and len(c.data.decode("utf-8")) == 13
            and c.data.decode("utf-8").startswith("77")
        ]
        for troquel in set(troqueles):
            nombre_completo, monodroga = buscar_en_vademecum(df_vademecum, troquel)
            if nombre_completo:
                medicamentos.append(
                    {
                        "troquel": troquel,
                        "nombre_vademecum": nombre_completo,
                        "monodroga": monodroga,
                    }
                )
        return medicamentos
    except Exception as e:
        print(f"⚠️ Ocurrió un error al leer los códigos de barras: {e}")
        return []


def extraer_lineas_de_prescripcion(ocr_result):
    """Reconstruye las líneas de la receta basándose en la posición de las palabras."""
    y_start, y_end = 0, float("inf")
    for bbox, text, _ in ocr_result:
        if "rp:" in text.lower() or "rp/" in text.lower():
            y_start = bbox[2][1]
        if "diagnóstico:" in text.lower():
            y_end = bbox[0][1]
    if y_start == 0:
        return []
    cajas_de_texto_rp = [
        {"text": text, "x": bbox[0][0], "y": bbox[0][1]}
        for bbox, text, _ in ocr_result
        if y_start < ((bbox[0][1] + bbox[2][1]) / 2) < y_end
    ]
    if not cajas_de_texto_rp:
        return []
    lineas = {}
    for caja in sorted(cajas_de_texto_rp, key=lambda c: c["y"]):
        y_agrupada = next((y for y in lineas if abs(y - caja["y"]) < 20), caja["y"])
        if y_agrupada not in lineas:
            lineas[y_agrupada] = []
        lineas[y_agrupada].append(caja)
    lineas_finales = [
        " ".join([c["text"] for c in sorted(lineas[y], key=lambda c: c["x"])])
        for y in sorted(lineas.keys())
    ]
    return lineas_finales


def detectar_obra_social(texto_ocr, df_normativas):
    """Detecta la obra social en el texto de la receta."""
    columna_os = "OBRA SOCIAL"
    if columna_os not in df_normativas.columns:
        return None
    lista_obras_sociales = df_normativas[columna_os].dropna().unique()
    for os in lista_obras_sociales:
        os_str = str(os)
        if re.search(r"\b" + re.escape(os_str) + r"\b", texto_ocr, re.IGNORECASE):
            return os_str
    return None


def extraer_fecha_receta(texto_completo):
    """Encuentra todas las fechas y elige la de emisión (no la de nacimiento)."""
    posibles_fechas = re.findall(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b", texto_completo)
    if not posibles_fechas:
        return None
    for fecha_str in reversed(posibles_fechas):
        try:
            contexto_idx = texto_completo.find(fecha_str)
            contexto = texto_completo[max(0, contexto_idx - 40) : contexto_idx + 40]
            if "nacimiento" in contexto.lower():
                continue
            return fecha_str
        except (ValueError, IndexError):
            continue
    return None


def extraer_datos_paciente(full_text):
    """Extrae los datos principales usando un set de reglas flexibles."""
    extracted_data = {}
    patterns = {
        "paciente": r"Paciente:\s*([\w\s]+?)(?=\s*Sexo:|DNI:|$)",
        "dni": r"DNI:\s*([\d\.]+)",
        "credencial": r"(?:N\"?\s*)?Credencial:\s*([\d\s]+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, full_text, re.IGNORECASE | re.DOTALL)
        if match:
            extracted_data[key] = match.group(1).strip()

    if extracted_data.get("dni"):
        extracted_data["dni"] = re.sub(r"\D", "", extracted_data["dni"])
    if extracted_data.get("credencial"):
        extracted_data["credencial"] = re.sub(r"\D", "", extracted_data["credencial"])
    return extracted_data


def extraer_diagnostico_inteligente(texto_con_saltos_de_linea):
    """Encuentra todos los diagnósticos y elige el más probable y limpio."""
    candidatos = re.findall(
        r"Diagnóstico[:;]\s*([^\n]+)", texto_con_saltos_de_linea, re.IGNORECASE
    )
    if not candidatos:
        return None
    for candidato in reversed(candidatos):
        candidato_limpio = candidato.strip()
        if (
            "clexane" not in candidato_limpio.lower()
            and "esta receta" not in candidato_limpio.lower()
        ):
            return candidato_limpio
    return candidatos[-1].strip() if candidatos else None


def validar_receta_completa(
    medicamentos_troquel,
    lineas_prescripcion,
    datos_paciente,
    texto_completo_ocr,
    df_normativas,
):
    """Función central que cruza toda la información y genera la resolución final."""
    resultados_finales = []
    reglas = None
    if datos_paciente.get("obra_social") and "OBRA SOCIAL" in df_normativas.columns:
        reglas = df_normativas[
            df_normativas["OBRA SOCIAL"] == datos_paciente["obra_social"]
        ]

    for med in medicamentos_troquel:
        nombre_vademecum = med["nombre_vademecum"]
        nombre_corto = re.match(r"([^X(]+)", nombre_vademecum).group(0).strip()
        med["validacion"] = {}
        observaciones = []

        indice_marca = -1
        for i, linea in enumerate(lineas_prescripcion):
            if fuzz.partial_ratio(nombre_corto.upper(), linea.upper()) > 70:
                indice_marca = i
                break

        if indice_marca != -1:
            med["validacion"]["coincidencia_prescripcion"] = "APROBADO"
            prescripcion_combinada = ""
            texto_en_linea_marca = re.sub(
                re.escape(nombre_corto),
                "",
                lineas_prescripcion[indice_marca],
                flags=re.IGNORECASE,
            ).strip(" -")
            if texto_en_linea_marca:
                prescripcion_combinada += texto_en_linea_marca
            if (indice_marca + 1) < len(lineas_prescripcion):
                linea_siguiente = lineas_prescripcion[indice_marca + 1]
                if (
                    "cantidad:" not in linea_siguiente.lower()
                    and fuzz.partial_ratio(
                        nombre_corto.upper(), linea_siguiente.upper()
                    )
                    < 50
                ):
                    prescripcion_combinada += " " + linea_siguiente
            prescripcion_limpia = re.sub(
                r"\s*-\s*Tratamiento.*|Cantidad:.*|Prolongado",
                "",
                prescripcion_combinada,
                flags=re.IGNORECASE,
            ).strip()
            med["prescripcion_receta"] = (
                prescripcion_limpia if prescripcion_limpia else "No extraída"
            )
        else:
            med["validacion"]["coincidencia_prescripcion"] = "RECHAZADO"
            med["prescripcion_receta"] = "No asignada"
            observaciones.append(
                "El medicamento del troquel no coincide con la prescripción."
            )

        if reglas is not None and not reglas.empty:
            req_diag = str(reglas["DIAGNOSTICO"].iloc[0]).upper() == "SI"
            diag_encontrado = bool(datos_paciente.get("diagnostico"))
            if req_diag:
                med["validacion"]["diagnostico"] = (
                    "APROBADO (Requerido y Encontrado)"
                    if diag_encontrado
                    else "RECHAZADO (Requerido y No Encontrado)"
                )
            else:
                med["validacion"]["diagnostico"] = "APROBADO (No Requerido)"

            req_mono = str(reglas["MONODROGA"].iloc[0]).upper() == "SI"
            monodroga_limpia = med["monodroga"].split("(")[0].strip()
            mono_encontrada = monodroga_limpia.lower() in texto_completo_ocr.lower()
            if req_mono:
                med["validacion"]["monodroga"] = (
                    "APROBADO (Requerida y Encontrada)"
                    if mono_encontrada
                    else "RECHAZADO (Requerida y No Encontrada)"
                )
            else:
                med["validacion"]["monodroga"] = "APROBADO (No Requerida)"
        else:
            med["validacion"]["diagnostico"] = "PENDIENTE (O.S. no encontrada)"
            med["validacion"]["monodroga"] = "PENDIENTE (O.S. no encontrada)"

        if not datos_paciente.get("fecha"):
            med["validacion"]["fecha"] = "RECHAZADO (Fecha no encontrada)"
        else:
            med["validacion"]["fecha"] = "APROBADO"

        resolucion = "APROBADO"
        for check in med["validacion"].values():
            if "RECHAZADO" in check:
                resolucion = "RECHAZADO"
                break

        med["resolucion_final"] = resolucion

        # Recolectar todas las observaciones de rechazo
        if med["resolucion_final"] == "RECHAZADO":
            observaciones.extend(
                [obs for obs in med["validacion"].values() if "RECHAZADO" in obs]
            )

        med["observaciones"] = (
            ", ".join(list(set(observaciones))) if observaciones else "N/A"
        )

        resultados_finales.append(med)

    return resultados_finales


# ==============================================================================
# 🚀 FUNCIÓN PRINCIPAL DE PROCESAMIENTO
# ==============================================================================
def procesar_receta(ruta_imagen):
    """
    Función principal que orquesta todo el proceso de OCR y validación.
    """
    # Carga de archivos de datos
    VADEMECUM_PATH = "vademecum.xlsx"
    NORMATIVAS_PATH = "normativas.xlsx"
    df_vademecum = pd.read_excel(VADEMECUM_PATH)
    df_normativas = pd.read_excel(NORMATIVAS_PATH)
    df_normativas.columns = df_normativas.columns.str.strip()

    # --- Ejecución del Flujo ---
    medicamentos_del_troquel = obtener_medicamentos_por_troquel(
        ruta_imagen, df_vademecum
    )
    result_ocr = reader.readtext(ruta_imagen)
    lineas_prescripcion = extraer_lineas_de_prescripcion(result_ocr)

    # Crear dos versiones del texto para diferentes tipos de búsqueda
    full_text_con_espacios = " ".join([text for _, text, _ in result_ocr])
    full_text_con_saltos = "\n".join([text for _, text, _ in result_ocr])

    # Extracción de datos
    extracted_data = extraer_datos_paciente(full_text_con_espacios)
    extracted_data["fecha"] = extraer_fecha_receta(full_text_con_espacios)
    extracted_data["obra_social"] = detectar_obra_social(
        full_text_con_espacios, df_normativas
    )
    extracted_data["diagnostico"] = extraer_diagnostico_inteligente(
        full_text_con_saltos
    )

    # Validación
    resultados_validados = validar_receta_completa(
        medicamentos_del_troquel,
        lineas_prescripcion,
        extracted_data,
        full_text_con_espacios,
        df_normativas,
    )

    # Devolver un diccionario unificado con los resultados
    return {
        "datos_paciente": extracted_data,
        "normativa_os": df_normativas[
            df_normativas["OBRA SOCIAL"] == extracted_data["obra_social"]
        ].to_dict("records"),
        "medicamentos_validados": resultados_validados,
    }


def formatear_resultados_esteticos(resultados):
    """
    Toma el diccionario de resultados y lo convierte en un reporte de texto
    estético y legible para el usuario.
    """
    # Extraer las secciones principales del resultado
    paciente = resultados.get("datos_paciente", {})
    normativa = resultados.get("normativa_os", [{}])[0]
    medicamentos = resultados.get("medicamentos_validados", [])

    # Construir el reporte usando f-strings
    reporte = "📄 RESULTADOS DE LA VALIDACIÓN\n"
    reporte += "=" * 50 + "\n\n"

    reporte += "👤 DATOS DEL PACIENTE:\n"
    reporte += f"  - Paciente: {paciente.get('paciente', 'No detectado')}\n"
    reporte += f"  - DNI: {paciente.get('dni', 'No detectado')}\n"
    reporte += f"  - Obra Social: {paciente.get('obra_social', 'No detectada')}\n"
    reporte += f"  - N° Credencial: {paciente.get('credencial', 'No detectado')}\n"
    reporte += f"  - Fecha Receta: {paciente.get('fecha', 'No detectada')}\n"
    reporte += (
        f"  - Diagnóstico Detectado: {paciente.get('diagnostico', 'No detectado')}\n"
    )

    reporte += "\n" + "-" * 50 + "\n"
    if normativa:
        reporte += f"📋 NORMATIVA PARA {paciente.get('obra_social', '')}:\n"
        reporte += f"  - Requiere Monodroga: {normativa.get('MONODROGA', 'N/A')}\n"
        reporte += f"  - Requiere Diagnóstico: {normativa.get('DIAGNOSTICO', 'N/A')}\n"
    reporte += "-" * 50 + "\n"

    reporte += "\n💊 VERIFICACIÓN DE MEDICAMENTOS:\n"
    if not medicamentos:
        reporte += "  - No se detectaron medicamentos."
    else:
        for med in sorted(medicamentos, key=lambda x: x["troquel"]):
            reporte += f"\n  - Troquel: {med.get('troquel')} → {med.get('nombre_vademecum')} ({med.get('monodroga')})\n"
            reporte += f"    📝 Prescripción del Médico: {med.get('prescripcion_receta', 'No asignada')}\n"

            validacion = med.get("validacion", {})
            for key, value in validacion.items():
                emoji = (
                    "✅"
                    if "APROBADO" in value
                    else "❌" if "RECHAZADO" in value else "⚠️"
                )
                # Formatear el nombre de la verificación (ej. 'coincidencia_prescripcion' -> 'Coincidencia Prescripcion')
                nombre_verificacion = key.replace("_", " ").capitalize()
                reporte += f"    {emoji} {nombre_verificacion}: {value}\n"

            emoji_final = "✅" if med.get("resolucion_final") == "APROBADO" else "❌"
            reporte += f"     Auditoria Final: {emoji_final} {med.get('resolucion_final', 'PENDIENTE')}\n"
            if med.get("resolucion_final") == "RECHAZADO":
                reporte += f"    ℹ️ Observaciones: {med.get('observaciones', 'N/A')}\n"

    reporte += "\n\n✅ Proceso de validación completado."
    return reporte
