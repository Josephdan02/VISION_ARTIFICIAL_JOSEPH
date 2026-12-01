"""Opcion 8 - Monitor inteligente con sensor virtual y modelo TFLite.

Simula temperatura y humedad. La temperatura alimenta el modelo real
TensorFlow Lite; la humedad es solo informativa (no participa en la
prediccion). El panel cambia de color y el LED virtual se enciende
cuando la probabilidad de alerta supera 0.5.

Controles:
  W / S   subir / bajar temperatura (modo manual)
  A       alternar modo automatico <-> manual
  G       guardar evidencia PNG en evidencias/
  Q       salir
"""
import random
import cv2
import numpy as np

from app import ruta, asegurar_evidencias
from temperatura import cargar_modelo

UMBRAL = 25.0
EVIDENCIA_DIR = ruta("evidencias")


def crear_panel(ancho=960, alto=540):
    return np.full((alto, ancho, 3), 30, dtype=np.uint8)


def dibujar_panel(frame, temp, hum, prob, modo, contador):
    alerta = prob > 0.5
    fondo = (40, 20, 20) if alerta else (20, 45, 25)   # BGR: rojizo/verdoso
    cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]),
                  fondo, -1)

    # Encabezado
    cv2.putText(frame, "SENATI | SENSOR VIRTUAL - DEMOSTRACION",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    # Valores simulados
    cv2.putText(frame, f"{temp:.1f} C", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 4)
    estado = "ALERTA DE TEMPERATURA" if alerta else "TEMPERATURA NORMAL"
    color_estado = (0, 0, 255) if alerta else (0, 200, 0)
    cv2.putText(frame, estado, (20, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color_estado, 3)

    cv2.putText(frame, f"Humedad simulada: {hum:.0f}%", (20, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    cv2.putText(frame, f"P(alerta) = {prob:.3f}  |  Umbral = {UMBRAL} C",
                (20, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (200, 200, 200), 2)
    cv2.putText(frame, f"Modo: {'AUTOMATICO' if modo == 'auto' else 'MANUAL'}",
                (20, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 0), 2)

    # LED virtual
    led_color = (0, 0, 255) if alerta else (0, 90, 0)
    cv2.circle(frame, (frame.shape[1] - 120, 120), 45, led_color, -1)
    cv2.circle(frame, (frame.shape[1] - 120, 120), 45, (255, 255, 255), 3)
    cv2.putText(frame, "LED", (frame.shape[1] - 140, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # Barra de probabilidad
    x0, y0, w, h = 20, 380, 500, 30
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (60, 60, 60), -1)
    cv2.rectangle(frame, (x0, y0),
                  (x0 + int(w * min(prob, 1.0)), y0 + h),
                  (0, 0, 255) if alerta else (0, 200, 0), -1)
    cv2.putText(frame, "Probabilidad de alerta", (x0, y0 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # Instrucciones
    cv2.putText(frame, "W/S temp | A modo | G evidencia | Q salir",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    if contador > 0:
        cv2.putText(frame, f"Evidencia #{contador} guardada",
                    (20, frame.shape[0] - 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)


def guardar_evidencia(frame, temp, alerta):
    asegurar_evidencias()
    nombre = "monitor_alerta.png" if alerta else "monitor_normal.png"
    ruta_img = ruta("evidencias", nombre)
    cv2.imwrite(ruta_img, frame)
    print(f"Evidencia guardada: {ruta_img}")


def ejecutar():
    modelo = cargar_modelo()  # modelo.tflite real
    frame = crear_panel()
    temp = 22.0
    hum = 50.0
    modo = "manual"
    contador = 0

    print("Monitor virtual iniciado. Controles: W/S temp, A modo, "
          "G evidencia, Q salir.")
    while True:
        # Simulacion del sensor virtual.
        if modo == "auto":
            temp += random.uniform(-0.4, 0.4)
            temp = float(np.clip(temp, 10.0, 40.0))
            hum = float(np.clip(hum + random.uniform(-1, 1), 20, 90))
        else:
            hum = float(np.clip(hum + random.uniform(-0.2, 0.2), 20, 90))

        prob = modelo.predecir_probabilidad(temp)
        alerta = prob > 0.5
        dibujar_panel(frame, temp, hum, prob, modo, contador)
        cv2.imshow("Monitor inteligente", frame)

        tecla = cv2.waitKey(50) & 0xFF
        if tecla in (ord("q"), ord("Q"), 27):
            break
        if tecla in (ord("w"), ord("W")):
            temp = min(temp + 0.5, 40.0)
        elif tecla in (ord("s"), ord("S")):
            temp = max(temp - 0.5, 10.0)
        elif tecla in (ord("a"), ord("A")):
            modo = "auto" if modo == "manual" else "manual"
            print(f"Modo: {modo}")
        elif tecla in (ord("g"), ord("G")):
            contador += 1
            guardar_evidencia(frame.copy(), temp, alerta)

    cv2.destroyAllWindows()
    print("Monitor cerrado. Volviendo al menu.")


if __name__ == "__main__":
    ejecutar()
