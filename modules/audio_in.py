import speech_recognition as sr
import sounddevice as sd
import soundfile as sf
import numpy as np
import tempfile
from pathlib import Path


class AudioIn:
    """Módulo para capturar voz desde el micrófono y convertirla a texto."""

    def __init__(self, sample_rate: int = 16000, channels: int = 1):
        self.sample_rate = sample_rate
        self.channels = channels
        self.recognizer = sr.Recognizer()

    def grabar(self, segundos: float = 5.0) -> Path:
        """Graba audio desde el micrófono y guarda un archivo WAV temporal."""
        audio = sd.rec(
            int(segundos * self.sample_rate),
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32"
        )
        sd.wait()

        audio_int16 = np.int16(audio * 32767)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()

        sf.write(
            file=str(tmp_path),
            data=audio_int16,
            samplerate=self.sample_rate,
            subtype="PCM_16"
        )
        return tmp_path

    def transcribir(self, wav_path: Path, language: str = "es-CO") -> str:
        """Convierte el archivo WAV a texto usando SpeechRecognition."""
        with sr.AudioFile(str(wav_path)) as source:
            audio_data = self.recognizer.record(source)
        try:
            texto = self.recognizer.recognize_google(audio_data, language=language)
            return texto
        except sr.UnknownValueError:
            return ""
        except sr.RequestError:
            return ""

    def escuchar(self, segundos: float = 5.0, language: str = "es-CO") -> str:
        """Graba audio y devuelve el texto reconocido."""
        wav_path = self.grabar(segundos)
        try:
            texto = self.transcribir(wav_path, language)
            return texto
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass
