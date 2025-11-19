import cv2
import mediapipe as mp
import numpy as np
import os
import time

# ===================================================
# CONFIGURACIÓN
# ===================================================
TEMP_DIR = "data/temp_test"
os.makedirs(TEMP_DIR, exist_ok=True)

mp_face_mesh = mp.solutions.face_mesh
mp_detection = mp.solutions.face_detection

# ===================================================
# FUNCIÓN: Capturar foto automáticamente
# ===================================================
def capturar_foto(nombre_archivo):
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Error: no se pudo acceder a la cámara.")
        return None

    detector = mp_detection.FaceDetection(model_selection=0, min_detection_confidence=0.6)
    ruta = os.path.join(TEMP_DIR, nombre_archivo)
    print(f"\nCapturando {nombre_archivo}... Mira a la cámara y espera la detección.")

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
            print(f"Foto guardada: {ruta}")
            time.sleep(1)
            break
        else:
            cv2.putText(frame, "Sin detección - mire a la cámara", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Captura", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC para salir
            ruta = None
            break

    cam.release()
    cv2.destroyAllWindows()
    return ruta

# ===================================================
# EXTRAER LANDMARKS NORMALIZADOS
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

        puntos = np.array([[lm.x, lm.y, lm.z] for lm in resultado.multi_face_landmarks[0].landmark])
        return puntos

# ===================================================
# ALINEACIÓN Y COMPARACIÓN (Procrustes 3D)
# ===================================================
def alinear_y_comparar(p1, p2):
    """Alinea los puntos 3D por rotación/escala/traslación y devuelve distancia media."""
    # Centrar
    p1_centered = p1 - np.mean(p1, axis=0)
    p2_centered = p2 - np.mean(p2, axis=0)

    # Escala
    s1 = np.linalg.norm(p1_centered)
    s2 = np.linalg.norm(p2_centered)
    p1_centered /= s1
    p2_centered /= s2

    # Calcular rotación óptima usando SVD
    H = np.dot(p1_centered.T, p2_centered)
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(U, Vt)

    # Aplicar rotación
    p1_aligned = np.dot(p1_centered, R)

    # Distancia promedio después de alineación
    distancia = np.mean(np.linalg.norm(p1_aligned - p2_centered, axis=1))
    return distancia

# ===================================================
# COMPARAR FOTOS CON ALINEACIÓN
# ===================================================
def comparar_fotos(foto_1, foto_2, umbral=0.015):
    l1 = extraer_landmarks(foto_1)
    l2 = extraer_landmarks(foto_2)
    if l1 is None or l2 is None:
        print("No se pudieron extraer landmarks.")
        return 0.0

    n = min(len(l1), len(l2))
    l1, l2 = l1[:n], l2[:n]
    distancia = alinear_y_comparar(l1, l2)
    similitud = max(0, (1 - distancia / umbral)) * 100
    similitud = round(min(similitud, 100), 2)

    print("\n=== RESULTADO DE COMPARACIÓN ===")
    print(f"Distancia alineada: {distancia:.6f}")
    print(f"Similitud estimada: {similitud}%")
    return similitud

# ===================================================
# PROGRAMA PRINCIPAL
# ===================================================
if __name__ == "__main__":
    print("=== TEST DE RECONOCIMIENTO FACIAL (ALINEADO) ===")
    print("Se tomarán dos fotos consecutivas con tu cámara.\n")

    # 1. Tomar primera foto
    foto1 = capturar_foto("foto_1.jpg")
    if not foto1:
        print("No se pudo capturar la primera foto.")
        exit()

    input("\nPresiona ENTER para capturar la segunda foto...")
    foto2 = capturar_foto("foto_2.jpg")
    if not foto2:
        print("No se pudo capturar la segunda foto.")
        exit()

    # 2. Comparar similitud
    similitud = comparar_fotos(foto1, foto2)

    if similitud >= 70:
        print(f"\nCoincidencia alta ({similitud}% de similitud)")
    else:
        print(f"\nCoincidencia baja ({similitud}% de similitud)")

    print("\nArchivos guardados en:", TEMP_DIR)
