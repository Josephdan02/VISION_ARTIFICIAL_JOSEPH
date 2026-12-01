"""Utilidades compartidas del proyecto integrador.

Centraliza rutas, apertura de camara y funciones auxiliares para que
los modulos no repitan codigo.
"""
import os
import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
EVIDENCIAS = os.path.join(BASE, "evidencias")


def ruta(*partes):
    """Devuelve una ruta absoluta dentro de la carpeta del proyecto."""
    return os.path.join(BASE, *partes)


def asegurar_evidencias():
    """Crea la carpeta evidencias/ si no existe."""
    os.makedirs(EVIDENCIAS, exist_ok=True)


def abrir_camara(indice=0):
    """Abre la webcam y devuelve el objeto VideoCapture.

    Lanza RuntimeError si no se puede acceder a la camara.
    """
    cap = cv2.VideoCapture(indice)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "No se pudo abrir la camara. Verifique que la webcam este "
            "conectada o use un video local con cv2.VideoCapture('video.mp4')."
        )
    return cap


def mostrar_foto(img, ventana="Ventana", espera_ms=3000):
    """Muestra una imagen; cualquier tecla o el tiempo limite la cierra."""
    cv2.imshow(ventana, img)
    cv2.waitKey(espera_ms)
    cv2.destroyWindow(ventana)


def detector_rostros():
    """Devuelve el clasificador Haar Cascade de rostros frontales."""
    ruta_xml = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    return cv2.CascadeClassifier(ruta_xml)
