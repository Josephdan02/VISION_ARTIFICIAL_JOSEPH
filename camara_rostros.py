"""Opcion 4 - Deteccion de rostros en tiempo real.

Cada fotograma se convierte a grises, se detectan rostros con Haar
Cascade y se dibujan rectangulos verdes con un contador en pantalla.
Tecla Q para salir y liberar la camara.
"""
import cv2
from app import abrir_camara, detector_rostros


def ejecutar():
    cap = abrir_camara()
    detector = detector_rostros()
    print("Deteccion facial en vivo...  Q=salir")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rostros = detector.detectMultiScale(
                gris, scaleFactor=1.1, minNeighbors=5
            )

            for x, y, w, h in rostros:
                cv2.rectangle(frame, (x, y), (x + w, y + h),
                              (0, 255, 0), 3)
                cv2.putText(frame, "Rostro", (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0), 2)

            texto = f"Rostros: {len(rostros)}"
            cv2.putText(frame, texto, (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(frame, "Q salir", (10, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow("Deteccion de rostros", frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Camara liberada. Volviendo al menu.")


if __name__ == "__main__":
    ejecutar()
