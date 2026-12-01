"""Menu principal del proyecto integrador.

Cada opcion invoca la funcion ejecutar() del modulo correspondiente.
Al terminar cada modulo se regresa al menu; las camaras se liberan en
el bloque finally de cada modulo.

Uso:  python menu.py
"""
import sys


MENU = """
=============================================
  SENATI - PROYECTO INTEGRADOR VISION ARTIFICIAL
=============================================
  1. Procesar imagen (gris + rostros en foto)
  2. Detectar rostros en fotografia
  3. Capturar video
  4. Detectar rostros en vivo
  5. Detectar movimiento
  6. Registrar eventos y generar reporte
  7. Entrenar y convertir modelo (TFLite)
  8. Monitor inteligente virtual
  0. Salir
=============================================
"""


def main():
    opciones = {}
    # Importaciones diferidas: evitan cargar TensorFlow/OpenCV si el
    # usuario solo quiere ver el menu, y facilitan el mantenimiento.
    def cargar():
        import rostros, camara, camara_rostros, movimiento
        import registro_movimiento, temperatura, monitor_virtual
        opciones.update({
            "1": ("Procesar imagen y rostros en foto", rostros.ejecutar),
            "2": ("Solo detectar rostros en foto",
                  rostros.detectar_rostros_foto),
            "3": ("Capturar video", camara.ejecutar),
            "4": ("Detectar rostros en vivo", camara_rostros.ejecutar),
            "5": ("Detectar movimiento", movimiento.ejecutar),
            "6": ("Registrar eventos y reporte",
                  registro_movimiento.ejecutar),
            "7": ("Entrenar y convertir modelo",
                  temperatura.ejecutar),
            "8": ("Monitor inteligente virtual",
                  monitor_virtual.ejecutar),
        })

    while True:
        print(MENU)
        try:
            eleccion = input("Seleccione una opcion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo...")
            break

        if eleccion == "0":
            print("Saliendo. Hasta pronto.")
            break
        if not opciones:
            cargar()
        if eleccion in opciones:
            nombre, funcion = opciones[eleccion]
            print(f"\n>>> {nombre}")
            try:
                funcion()
            except RuntimeError as e:
                print(f"[ERROR] {e}")
            except KeyboardInterrupt:
                print("\n[INFO] Interrupcion capturada; volviendo al menu.")
        else:
            print("Opcion no valida. Intente de nuevo.")


if __name__ == "__main__":
    sys.exit(main())
