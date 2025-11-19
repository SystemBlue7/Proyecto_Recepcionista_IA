from modules.camaras import Camara

def main():
    cam = Camara()
    print("Activando cámara...")
    ruta = cam.tomar_foto()
    if ruta:
        print(f"Foto guardada en: {ruta}")
    cam.liberar()

if __name__ == "__main__":
    main()
