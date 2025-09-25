import cv2
import argparse
import os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=True, help="ruta de la imagen a alinear")
    ap.add_argument("-t", "--template", required=True, help="ruta de la plantilla")
    args = ap.parse_args()

    print("[INFO] Iniciando script...")

    # Cargar imágenes
    image = cv2.imread(args.image)
    template = cv2.imread(args.template)

    if image is None:
        print(f"[ERROR] No pude leer la imagen de entrada: {args.image}")
        return
    if template is None:
        print(f"[ERROR] No pude leer la plantilla: {args.template}")
        return

    print(f"[OK] Imagen de entrada cargada: {args.image}, tamaño = {image.shape}")
    print(f"[OK] Plantilla cargada: {args.template}, tamaño = {template.shape}")

    # Guardar copia para probar escritura
    cv2.imwrite("check_input.jpg", image)
    cv2.imwrite("check_template.jpg", template)
    print("[OK] Guardadas copias: check_input.jpg y check_template.jpg")

    print("[INFO] Fin de prueba. El script funciona correctamente.")

if __name__ == "__main__":
    main()
