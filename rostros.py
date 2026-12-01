"""Actividad 2 - Procesamiento de imagen y deteccion de rostros en foto.

Carga foto.jpg, verifica que existe, reporta dimensiones, genera la
escala de grises redimensionada a 480 px de ancho (foto_gris.jpg) y
detecta rostros con Haar Cascade guardando rostros_detectados.jpg.
"""
import cv2
from app import ruta, mostrar_foto, detector_rostros

FOTO = ruta("foto.jpg")
GRIS = ruta("foto_gris.jpg")
RESULTADO = ruta("rostros_detectados.jpg")
ANCHO_OBJETIVO = 480


def procesar_imagen():
    """Actividad 1: gris + redimension a 480 px de ancho."""
    img = cv2.imread(FOTO)
    if img is None:
        print(f"[ERROR] No se encontro la imagen: {FOTO}")
        return None

    alto, ancho = img.shape[:2]
    print(f"Imagen cargada: {ancho} x {alto} px, canales BGR = {img.shape[2]}")

    # Escala de grises: colapsa los 3 canales en uno solo (luminancia).
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Redimension proporcional a 480 px de ancho.
    factor = ANCHO_OBJETIVO / ancho
    nuevo = (ANCHO_OBJETIVO, max(1, int(alto * factor)))
    reducida = cv2.resize(gris, nuevo, interpolation=cv2.INTER_AREA)

    cv2.imwrite(GRIS, reducida)
    print(f"Guardada {GRIS} -> {nuevo[0]} x {nuevo[1]} px")
    return img


def detectar_rostros_foto():
    """Detecta rostros en la foto original y guarda evidencia."""
    img = cv2.imread(FOTO)
    if img is None:
        print(f"[ERROR] No se encontro la imagen: {FOTO}")
        return 0

    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    detector = detector_rostros()
    # scaleFactor=1.1 reduce la imagen 10% por nivel; minNeighbors=5
    # exige 5 vecinos para confirmar, reduciendo falsos positivos.
    rostros = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5)

    for x, y, w, h in rostros:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(img, "Rostro", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imwrite(RESULTADO, img)
    print(f"Rostros detectados: {len(rostros)} -> {RESULTADO}")
    mostrar_foto(img, "Rostros detectados")
    return len(rostros)


def ejecutar():
    """Opcion de menu: procesar imagen + detectar rostros."""
    procesar_imagen()
    detectar_rostros_foto()


if __name__ == "__main__":
    ejecutar()
