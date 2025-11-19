import subprocess
import os
import tempfile
from gtts import gTTS


class AudioOut:
    """
    Módulo avanzado de salida de voz:
    - Idioma fijo: Español latino
    - Velocidad adaptativa según tono/emoción
    - Integración con ffplay (reproducción local estable)
    """

    def __init__(self):
        # Ruta exacta de tu ffplay.exe (ajusta si difiere)
        self.ffplay_path = r"C:\ffmpeg\bin\ffplay.exe"

    def _detectar_emocion(self, texto: str) -> str:
        """
        Analiza palabras clave para ajustar la velocidad (simple).
        """
        texto_l = texto.lower()
        if any(palabra in texto_l for palabra in ["atención", "urgente", "rápido", "emergencia"]):
            return "rápido"
        elif any(palabra in texto_l for palabra in ["tranquilo", "relajado", "calma", "descansa"]):
            return "lento"
        else:
            return "normal"

    def _reproducir(self, archivo: str):
        """
        Reproduce el archivo MP3 con ffplay de forma silenciosa.
        """
        if not os.path.exists(self.ffplay_path):
            print(f"❌ No se encontró ffplay en: {self.ffplay_path}")
            return

        subprocess.run(
            [self.ffplay_path, "-nodisp", "-autoexit", "-loglevel", "quiet", archivo],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            shell=True
        )

    def hablar(self, texto: str):
        """
        Convierte texto a voz exclusivamente en español latino.
        """
        if not texto:
            print("⚠️ No hay texto para reproducir.")
            return

        emocion = self._detectar_emocion(texto)
        velocidad = True if emocion != "lento" else False

        print(f"[IA::Audio] Idioma: español latino | Velocidad: {emocion}")

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                # Idioma fijo español latino (es)
                tts = gTTS(text=texto, lang="es", tld="com.mx", slow=not velocidad)
                tts.save(tmp.name)

            self._reproducir(tmp.name)

        except Exception as e:
            print(f"Error al reproducir voz: {e}")

        finally:
            if os.path.exists(tmp.name):
                os.remove(tmp.name)
