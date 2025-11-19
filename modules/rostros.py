import cv2
import os
import numpy as np
from datetime import datetime

class ReconocimientoFacial:
    def __init__(self):
        # Cargar el clasificador Haar para detección de rostros
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.data_faces = "data/faces"
        self.modelo_path = "data/modelo_lbph.yml"
        os.makedirs(self.data_faces, exist_ok=True)
        self.cap = cv2.VideoCapture(0)

    # -------------------------------
    # Captura de rostros para entrenamiento
    # -------------------------------
    def capturar_rostros(self, nombre_persona):
        persona_dir = os.path.join(self.data_faces, nombre_persona)
        os.makedirs(persona_dir, exist_ok=True)
        print(f"Capturando rostros de: {nombre_persona}")
        contador = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("No se pudo acceder a la cámara.")
                break

            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rostros = self.detector.detectMultiScale(gris, 1.3, 5)

            for (x, y, w, h) in rostros:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                rostro = gris[y:y + h, x:x + w]
                rostro = cv2.resize(rostro, (200, 200))
                contador += 1
                cv2.imwrite(f"{persona_dir}/rostro_{contador}.jpg", rostro)
                cv2.putText(frame, f"Capturando {contador}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Captura de rostros - Oberon IA", frame)

            if cv2.waitKey(1) & 0xFF == ord('q') or contador >= 20:
                break

        self.cap.release()
        cv2.destroyAllWindows()
        print(f"Captura finalizada. Se guardaron {contador} imágenes.")

    # -------------------------------
    # Entrenamiento del modelo LBPH
    # -------------------------------
    def entrenar_modelo(self):
        etiquetas = []
        rostros = []
        label = 0
        print("Entrenando modelo LBPH...")

        for persona in os.listdir(self.data_faces):
            persona_dir = os.path.join(self.data_faces, persona)
            if not os.path.isdir(persona_dir):
                continue

            for file in os.listdir(persona_dir):
                if file.endswith(".jpg"):
                    path = os.path.join(persona_dir, file)
                    imagen = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                    rostros.append(imagen)
                    etiquetas.append(label)
            label += 1

        if not rostros:
            print("No hay rostros para entrenar.")
            return

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(rostros, np.array(etiquetas))
        recognizer.write(self.modelo_path)
        print("Modelo entrenado y guardado correctamente.")

    # -------------------------------
    # Reconocimiento en tiempo real
    # -------------------------------
    def reconocer(self):
        if not os.path.exists(self.modelo_path):
            print("No se encontró el modelo entrenado. Entrena primero.")
            return

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(self.modelo_path)

        nombres = os.listdir(self.data_faces)
        print("Iniciando reconocimiento facial... (presiona 'q' para salir)")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rostros = self.detector.detectMultiScale(gris, 1.3, 5)

            for (x, y, w, h) in rostros:
                rostro = gris[y:y + h, x:x + w]
                rostro = cv2.resize(rostro, (200, 200))
                label, confidence = recognizer.predict(rostro)
                nombre = "Desconocido"

                if confidence < 80:
                    nombre = nombres[label]
                    color = (0, 255, 0)
                else:
                    color = (0, 0, 255)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{nombre} ({confidence:.1f})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            cv2.imshow("Reconocimiento Facial - Oberon IA", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

    def identificar_persona(self):
        """
        Usa el modelo entrenado para identificar a una persona en tiempo real.
        """
        if not os.path.exists(self.modelo_path):
            print("No se encontró modelo entrenado.")
            return "No hay datos de reconocimiento facial registrados."

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(self.modelo_path)
        nombres = os.listdir(self.data_faces)

        print("Iniciando identificación facial... (presiona 'q' para salir)")
        self.cap = cv2.VideoCapture(0)

        persona_identificada = None

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rostros = self.detector.detectMultiScale(gris, 1.3, 5)

            for (x, y, w, h) in rostros:
                rostro = gris[y:y + h, x:x + w]
                rostro = cv2.resize(rostro, (200, 200))
                label, confidence = recognizer.predict(rostro)

                if confidence < 80:
                    persona_identificada = nombres[label]
                    texto = f"{persona_identificada} ({confidence:.1f})"
                    color = (0, 255, 0)
                else:
                    texto = "Desconocido"
                    color = (0, 0, 255)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, texto, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            cv2.imshow("Identificación Facial - Oberon IA", frame)

            if cv2.waitKey(1) & 0xFF == ord('q') or persona_identificada:
                break

        self.cap.release()
        cv2.destroyAllWindows()

        if persona_identificada:
            mensaje = f"Identificación exitosa. Eres {persona_identificada}."
        else:
            mensaje = "No se pudo identificar a la persona."

        print(mensaje)
        return mensaje

