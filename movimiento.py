"""Opcion 5 - Deteccion de movimiento por resta de fondo.

El primer fotograma se usa como fondo de referencia. Cada frame nuevo
se compara con el fondo: se suaviza, se calcula la diferencia absoluta,
se aplica umbral binario, se dilata la mascara y se localizan contornos.
Se dibujan recuadros en la imagen original y se muestra la mascara.
Tecla R reinicia el fondo; Q sale y libera la camara.
"""
import cv2
import numpy as np
from app import abrir_camara

UMBRAL = 30          # sensibilidad de la mascara binaria
AREA_MIN = 1500      # descarta contornos pequenos (ruido)
KERNEL_DIL = None    # cv2.dilate usa uno por defecto si es None


def procesar_frame(frame, fondo):
    """Devuelve (frame_dibujado, mascara, fondo_actualizado, hay_mov)."""
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    suave = cv2.GaussianBlur(gris, (21, 21), 0)

    if fondo is None:
        fondo = suave.copy()

    delta = cv2.absdiff(fondo, suave)
    _, mascara = cv2.threshold(delta, UMBRAL, 255, cv2.THRESH_BINARY)
    mascara = cv2.dilate(mascara, KERNEL_DIL, iterations=2)

    contornos, _ = cv2.findContours(
        mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    salida = frame.copy()
    hay_mov = False
    for c in contornos:
        if cv2.contourArea(c) < AREA_MIN:
            continue
        hay_mov = True
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(salida, (x, y), (x + w, y + h), (0, 0, 255), 2)

    estado = "MOVIMIENTO" if hay_mov else "ESTABLE"
    color = (0, 0, 255) if hay_mov else (0, 200, 0)
    cv2.putText(salida, estado, (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, color, 2)
    cv2.putText(salida, "R reiniciar fondo | Q salir",
                (10, salida.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    mascara_bgr = cv2.cvtColor(mascara, cv2.COLOR_GRAY2BGR)
    return salida, mascara_bgr, fondo, hay_mov


def ejecutar():
    cap = abrir_camara()
    fondo = None
    print("Deteccion de movimiento...  R=reiniciar fondo  Q=salir")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            salida, mascara, fondo, _ = procesar_frame(frame, fondo)

            # Juntar imagen original y mascara lado a lado.
            combinado = np.hstack([salida, mascara])
            cv2.imshow("Movimiento", combinado)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), ord("Q"), 27):
                break
            if tecla in (ord("r"), ord("R")):
                fondo = None
                print("Fondo reiniciado.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Camara liberada. Volviendo al menu.")


if __name__ == "__main__":
    ejecutar()
