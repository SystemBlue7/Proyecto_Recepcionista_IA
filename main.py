import os
import json
import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime
from modules.audio_in import AudioIn
from modules.audio_out import AudioOut
from modules.agente_ia import AgenteIA

# ===================================================
# CONFIGURACIÓN BASE
# ===================================================
mp_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

BASE_DIR = "data/faces"
VISITANTES_DIR = os.path.join(BASE_DIR, "visitantes")
TEMP_DIR = os.path.join(BASE_DIR, "temp")
LOGS_DIR = "logs"
DATABASE_JSON = "data/DATABASE/personal.json"
CITAS_JSON = "data/CITAS/CITAS_ACTIVAS.JSON"
LOG_FILE = os.path.join(LOGS_DIR, "visitas.log")


# ===================================================
# FUNCIÓN: Verificar carpetas base
# ===================================================
def verificar_carpetas():
    carpetas = [
        "modules", "data", BASE_DIR, VISITANTES_DIR,
        TEMP_DIR, LOGS_DIR, "data/DATABASE", "data/CITAS"
    ]
    for carpeta in carpetas:
        if not os.path.exists(carpeta):
            os.makedirs(carpeta)
        print(f"Carpeta verificada: {carpeta}")


# ===================================================
# FUNCIÓN: Cargar base de datos JSON
# ===================================================
def cargar_json(ruta):
    if not os.path.exists(ruta):
        print(f"No se encontró: {ruta}")
        return None
    try:
        with open(ruta, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error leyendo {ruta}: {e}")
        return None


# ===================================================
# FUNCIÓN: Capturar foto automáticamente
# ===================================================
def capturar_foto_temp(nombre_archivo="capture.jpg"):
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Error: no se pudo acceder a la cámara.")
        return None

    detector = mp_detection.FaceDetection(model_selection=0, min_detection_confidence=0.6)
    ruta = os.path.join(TEMP_DIR, nombre_archivo)
    print("Activando cámara... Esperando detección de rostro.")

    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = detector.process(rgb)

        if resultado.detections:
            cv2.putText(frame, "Rostro detectado - foto guardada", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imwrite(ruta, frame)
            print(f"Foto capturada: {ruta}")
            break
        else:
            cv2.putText(frame, "Sin detección - mire a la cámara", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Captura", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            ruta = None
            break

    cam.release()
    cv2.destroyAllWindows()
    return ruta if ruta and os.path.exists(ruta) else None


# ===================================================
# FUNCIÓN: Extraer landmarks faciales
# ===================================================
def extraer_landmarks(imagen_path):
    imagen = cv2.imread(imagen_path)
    if imagen is None:
        print(f"No se pudo leer la imagen: {imagen_path}")
        return None

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:
        rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        resultado = face_mesh.process(rgb)
        if not resultado.multi_face_landmarks:
            print(f"No se detectó rostro en: {imagen_path}")
            return None
        return np.array([[lm.x, lm.y, lm.z] for lm in resultado.multi_face_landmarks[0].landmark])


# ===================================================
# FUNCIÓN: Alinear y comparar rostros (Procrustes 3D)
# ===================================================
def alinear_y_comparar(p1, p2):
    p1_centered = p1 - np.mean(p1, axis=0)
    p2_centered = p2 - np.mean(p2, axis=0)
    s1 = np.linalg.norm(p1_centered)
    s2 = np.linalg.norm(p2_centered)
    p1_centered /= s1
    p2_centered /= s2

    H = np.dot(p1_centered.T, p2_centered)
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(U, Vt)
    p1_aligned = np.dot(p1_centered, R)

    distancia = np.mean(np.linalg.norm(p1_aligned - p2_centered, axis=1))
    return distancia


# ===================================================
# FUNCIÓN: Comparar dos fotos (estricta)
# ===================================================
def comparar_rostros(foto_1, foto_2, umbral=0.010):
    l1 = extraer_landmarks(foto_1)
    l2 = extraer_landmarks(foto_2)
    if l1 is None or l2 is None:
        print("No se pudieron extraer landmarks.")
        return 0.0

    if len(l1) < 450 or len(l2) < 450:
        print("Rostro parcial detectado. Comparación cancelada.")
        return 0.0

    n = min(len(l1), len(l2))
    l1, l2 = l1[:n], l2[:n]
    distancia = alinear_y_comparar(l1, l2)
    similitud = max(0, (1 - distancia / umbral)) * 100
    similitud = round(min(similitud, 100), 2)

    print(f"Distancia alineada: {distancia:.6f} | Similitud: {similitud}%")
    return similitud


# ===================================================
# FUNCIÓN: Registrar evento
# ===================================================
def registrar_log(nombre, cedula, resultado):
    try:
        ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        linea = f"{ahora} | Cédula: {cedula} | Nombre: {nombre} | Resultado: {resultado}\n"
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(linea)
        print(f"[LOG] {linea.strip()}")
    except Exception as e:
        print(f"Error registrando log: {e}")


# ===================================================
# FUNCIÓN: Saludo por hora
# ===================================================
def obtener_saludo():
    hora = datetime.now().hour
    if 5 <= hora < 12:
        return "Buenos días"
    elif 12 <= hora < 18:
        return "Buenas tardes"
    else:
        return "Buenas noches"


# ===================================================
# PROGRAMA PRINCIPAL
# ===================================================
def main():
    verificar_carpetas()
    base_personal = cargar_json(DATABASE_JSON)
    base_citas = cargar_json(CITAS_JSON)
    entrada = AudioIn()
    salida = AudioOut()
    ia = AgenteIA()

    saludo_hora = obtener_saludo()
    salida.hablar(f"{saludo_hora}, soy la recepcionista Oberon TSI. Por favor, escribe tu número de cédula en el teclado.")
    cedula = input("Número de cédula: ").strip()

    ruta_registro = os.path.join(VISITANTES_DIR, f"{cedula}.jpg")

    if base_personal and base_personal.get("DOCUMENTO") == cedula:
        nombre = base_personal.get("NOMBRE", "Desconocido")
        apellido = base_personal.get("APELLIDO", "")
        nombre_completo = f"{nombre} {apellido}".strip()

        salida.hablar(f"{saludo_hora}, {nombre_completo}. Procederé a verificar tu identidad facial.")
        print(f"Registro encontrado: {nombre_completo} ({cedula})")

        if os.path.exists(ruta_registro):
            foto_temp = capturar_foto_temp()
            if foto_temp:
                similitud = comparar_rostros(ruta_registro, foto_temp)
                if similitud >= 85:
                    mensaje = f"Identidad verificada correctamente ({similitud}%). Bienvenido a Oberon TSI, {nombre_completo}."
                    salida.hablar(mensaje)
                    print("IA:", mensaje)

                    # Buscar cita activa por número de cédula
                    if base_citas and str(base_citas.get("VISITANTE")) == cedula:
                        persona = base_citas.get("PERSONA", "")
                        hora = base_citas.get("HORA", "")
                        piso = base_citas.get("PISO", "")
                        oficina = base_citas.get("OFICINA", "")
                        cita_msg = f"Tu cita esta programada con {persona}, a las {hora}, en el piso {piso}, oficina {oficina}."
                        salida.hablar(cita_msg)
                        print("IA:", cita_msg)
                    else:
                        salida.hablar("No encontré una cita programada para ti en este momento.")
                        print("IA: No hay cita activa registrada para este visitante.")
                else:
                    mensaje = f"Acceso denegado. La similitud facial fue de {similitud}%, inferior al umbral requerido."
                    salida.hablar(mensaje)
                    print("IA:", mensaje)
            else:
                salida.hablar("No se pudo capturar la foto para verificación.")
                print("IA: Error en captura de foto.")
        else:
            salida.hablar(f"No existe una foto registrada para la cédula {cedula}. Se debe crear registro.")
            print("IA: Sin foto registrada.")

    else:
        salida.hablar("No encontré tu cédula en la base de datos. Por favor dime tu nombre completo.")
        nombre = entrada.escuchar() or "Visitante"
        salida.hablar("Mira a la cámara para tomar tu foto y crear el registro.")
        foto_temp = capturar_foto_temp()
        if foto_temp:
            os.replace(foto_temp, ruta_registro)
            salida.hablar(f"Bienvenido a Oberon TSI, {nombre}. Tu registro ha sido creado correctamente.")
        else:
            salida.hablar("No se pudo capturar tu foto. Por favor intenta nuevamente.")


# ===================================================
# PUNTO DE ENTRADA
# ===================================================
if __name__ == "__main__":
    main()

