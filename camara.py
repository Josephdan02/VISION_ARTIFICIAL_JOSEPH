"""Opcion 3 - Captura de video desde la webcam.

Muestra el flujo en vivo. Teclas:
  Q / ESC  salir y liberar la camara
  C        guardar la captura actual como foto.jpg
"""
import cv2
from app import abrir_camara, ruta

FOTO = ruta("foto.jpg")


def ejecutar():
    cap = abrir_camara()
    print("Capturando video...  Q=salir  C=guardar foto.jpg")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[AVISO] No se pudo leer el fotograma; reintentando...")
                continue

            alto, ancho = frame.shape[:2]
            escala = 640 / ancho
            frame = cv2.resize(frame, (640, int(alto * escala)))
            cv2.putText(frame, "Q salir | C guardar foto", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Camara", frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), ord("Q"), 27):
                break
            if tecla in (ord("c"), ord("C")):
                cv2.imwrite(FOTO, frame)
                print(f"Foto guardada en {FOTO}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Camara liberada. Volviendo al menu.")


if __name__ == "__main__":
    ejecutar()
