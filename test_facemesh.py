import cv2
import mediapipe as mp

# ==============================
# CONFIGURACIÓN BASE
# ==============================
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Inicializar FaceMesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Inicializar cámara
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("Error: No se pudo acceder a la cámara.")
    exit()

print("Cámara activa. Mira hacia ella... Presiona ESC para salir.")

while True:
    ret, frame = cam.read()
    if not ret:
        continue

    # Convertir BGR a RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resultado = face_mesh.process(rgb)

    # Si detecta rostro
    if resultado.multi_face_landmarks:
        for rostro in resultado.multi_face_landmarks:
            # Dibujar puntos y conexiones
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=rostro,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=rostro,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
            )

        # Mostrar cantidad de puntos detectados
        n_puntos = len(resultado.multi_face_landmarks[0].landmark)
        cv2.putText(frame, f"Rostro detectado - {n_puntos} puntos", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        print(f"Rostro detectado ({n_puntos} puntos)")

    else:
        cv2.putText(frame, "Sin detección de rostro", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        print("No se detectó rostro.")

    cv2.imshow("Test MediaPipe FaceMesh", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cam.release()
cv2.destroyAllWindows()
