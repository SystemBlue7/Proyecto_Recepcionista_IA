import cv2
from datetime import datetime


class Camara:
    def __init__(self):
        self.captura = cv2.VideoCapture(0)
        
        
    def tomar_foto(self, ruta_salida="data/faces"):
        if not self.captura.isOpened():
            print("No se pudo acceder a la cámara.")
            return None

        ret, frame = self.captura.read()
        if ret:
            nombre_archivo = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
            ruta_completa = f"{ruta_salida}/{nombre_archivo}"
            cv2.imwrite(ruta_completa, frame)
            print(f"Foto guardada en: {ruta_completa}")
            return ruta_completa
        else:
            print("Error al capturar la imagen.")
            return None
        
        
    def liberar(self):
        """Libera la cámara y cierra cualquier ventana abierta."""
        self.captura.release()
        cv2.destroyAllWindows()

 
