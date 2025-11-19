import json
import os
from datetime import datetime


class AgenteIA:
    """
    Núcleo lógico del asistente de recepción.
    Gestiona memoria, analiza intenciones y genera respuestas contextuales.
    """

    def __init__(self, memoria_path: str = "data/historial.json"):
        """
        Inicializa el agente, cargando la memoria persistente si existe.
        """
        self.memoria_path = memoria_path
        self.memoria = []
        self._cargar_memoria()

    # ===============================================================
    # MÉTODOS DE MEMORIA
    # ===============================================================
    def _cargar_memoria(self):
        """Carga la memoria persistente desde un archivo JSON."""
        try:
            if os.path.exists(self.memoria_path):
                with open(self.memoria_path, "r", encoding="utf-8") as f:
                    self.memoria = json.load(f)
                print(f"Memoria cargada ({len(self.memoria)} registros previos).")
            else:
                print("No existe historial previo, se creará uno nuevo.")
        except json.JSONDecodeError:
            print("Archivo de memoria vacío o dañado. Se reiniciará la memoria.")
            self.memoria = []

    def _guardar_memoria(self):
        """Guarda la memoria actual en disco (persistente)."""
        os.makedirs(os.path.dirname(self.memoria_path), exist_ok=True)
        with open(self.memoria_path, "w", encoding="utf-8") as f:
            json.dump(self.memoria, f, indent=4, ensure_ascii=False)

    # ===============================================================
    # PROCESAMIENTO Y RESPUESTAS
    # ===============================================================
    def procesar(self, texto: str) -> str:
        """
        Procesa la entrada del usuario y genera una respuesta coherente.
        """
        texto = texto.lower().strip()
        respuesta = ""

        if "hola" in texto or "buenos días" in texto or "buenas tardes" in texto:
            respuesta = "Hola. Bienvenido al sistema de recepción de Oberon TSI."
        elif "hora" in texto:
            hora_actual = datetime.now().strftime("%H:%M")
            respuesta = f"Son las {hora_actual}."
        elif "nombre" in texto:
            respuesta = "Soy el asistente de recepción de Oberon TSI, en entrenamiento."
        elif "gracias" in texto:
            respuesta = "Con gusto. Estoy para ayudarte."
        elif "cómo estás" in texto:
            respuesta = "Estoy aprendiendo cada día un poco más, gracias por preguntar."
        elif "quién soy" in texto:
            respuesta = "Aún no tengo tus datos faciales registrados. Puedo abrir la cámara si lo deseas."
        else:
            respuesta = "No tengo una respuesta para eso todavía, pero sigo mejorando."

        # Registrar interacción
        self.memoria.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "usuario": texto,
            "respuesta": respuesta
        })

        self._guardar_memoria()
        return respuesta

    # ===============================================================
    # ANÁLISIS DE INTENCIÓN / COMANDOS
    # ===============================================================
    def analizar_intencion(self, texto: str) -> str:
        """
        Detecta comandos o intenciones específicas en la frase.
        Devuelve un identificador de acción o None.
        """
        texto = texto.lower()

        if "abrir cámara" in texto or "activar cámara" in texto:
            return "abrir_camara"
        elif "registrar rostro" in texto or "nuevo visitante" in texto:
            return "registrar_rostro"
        elif "quién soy" in texto or "me reconoces" in texto:
            return "identificar_persona"
        elif "cerrar sesión" in texto or "salir" in texto:
            return "cerrar_sesion"
        else:
            return None

    # ===============================================================
    # RESPUESTA COMPLETA PARA EL FLUJO DE VOZ / INTERFAZ
    # ===============================================================
    def responder(self, texto_usuario: str) -> dict:
        """
        Procesa la entrada, analiza intención y devuelve un diccionario con:
        - respuesta textual
        - acción identificada (si existe)
        """
        respuesta = self.procesar(texto_usuario)
        accion = self.analizar_intencion(texto_usuario)
        return {"respuesta": respuesta, "accion": accion}
