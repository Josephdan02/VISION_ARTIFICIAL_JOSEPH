"""Opcion 6 - Registro de eventos de movimiento y reporte Bokeh.

Ejecuta la deteccion de movimiento (misma logica de movimiento.py)
mientras registra los intervalos [inicio, fin] de cada evento.
Al terminar exporta movimiento.csv y genera reporte_movimiento.html
con un grafico temporal de barras.

Tambien expone procesar_flujo() para poder alimentar la funcion con
una fuente de fotogramas sintetica (modo demostracion sin camara).
"""
import time
import datetime as dt
import cv2
import numpy as np
import pandas as pd
from bokeh.plotting import figure, output_file, show
from bokeh.models import ColumnDataSource

from app import abrir_camara, ruta, asegurar_evidencias
from movimiento import procesar_frame

CSV_PATH = ruta("movimiento.csv")
HTML_PATH = ruta("reporte_movimiento.html")


class RegistroEventos:
    """Acumula intervalos de movimiento y exporta CSV + grafico."""

    def __init__(self):
        self.eventos = []          # lista de (inicio, fin, segundos)
        self._inicio = None        # datetime del evento abierto

    def abrir(self, momento):
        if self._inicio is None:
            self._inicio = momento

    def cerrar(self, momento):
        if self._inicio is not None:
            self.eventos.append((self._inicio, momento))
            self._inicio = None

    def cerrar_pendiente(self):
        """Cierra el intervalo abierto (p. ej. al salir con Q)."""
        if self._inicio is not None:
            self.cerrar(dt.datetime.now())

    def a_dataframe(self):
        filas = []
        for inicio, fin in self.eventos:
            filas.append({
                "inicio": inicio.strftime("%Y-%m-%d %H:%M:%S"),
                "fin": fin.strftime("%Y-%m-%d %H:%M:%S"),
                "segundos": round((fin - inicio).total_seconds(), 2),
            })
        return pd.DataFrame(filas, columns=["inicio", "fin", "segundos"])

    def guardar_csv(self, ruta_csv=CSV_PATH):
        tabla = self.a_dataframe()
        tabla.to_csv(ruta_csv, index=False)
        print(f"CSV guardado: {ruta_csv} ({len(tabla)} eventos)")
        return tabla

    def generar_reporte(self, ruta_html=HTML_PATH, tabla=None):
        """Grafico Bokeh: barras temporales desde inicio hasta fin."""
        asegurar_evidencias()
        if tabla is None:
            tabla = self.a_dataframe()
        if tabla.empty:
            print("[AVISO] No hay eventos para graficar.")
            return

        ini = pd.to_datetime(tabla["inicio"])
        fin = pd.to_datetime(tabla["fin"])
        dur = (fin - ini).dt.total_seconds()

        p = figure(
            title="Registro de eventos de movimiento",
            x_axis_type="datetime",
            x_axis_label="Tiempo",
            y_axis_label="Evento",
            height=350,
            sizing_mode="stretch_width",
        )
        source = ColumnDataSource(data=dict(
            left=ini, right=fin, top=tabla.index + 0.4,
            bottom=tabla.index - 0.4,
            dur=dur.round(2), ini=tabla["inicio"], fin=tabla["fin"],
        ))
        p.quad(
            left="left", right="right", bottom="bottom", top="top",
            fill_alpha=0.6, line_color="firebrick",
            source=source,
        )
        p.hover.tooltips = [
            ("Inicio", "@ini"), ("Fin", "@fin"), ("Segundos", "@dur"),
        ]
        p.yaxis.ticker = tabla.index
        output_file(ruta_html, mode="inline")
        show(p)
        print(f"Reporte HTML generado: {ruta_html}")


def procesar_flujo(fuente_frame, delay=0.05, mostrar=True, registro=None):
    """Nucleo comun: itera fotogramas y registra eventos de movimiento.

    fuente_frame: callable que devuelve un frame BGR o None al terminar.
    delay: pausa entre fotogramas en segundos.
    registro: instancia de RegistroEventos (se crea una si es None).
    Devuelve el RegistroEventos al finalizar.
    """
    if registro is None:
        registro = RegistroEventos()
    fondo = None
    activo = False

    while True:
        frame = fuente_frame()
        if frame is None:
            break

        salida, mascara, fondo, hay_mov = procesar_frame(frame, fondo)
        ahora = dt.datetime.now()
        if hay_mov:
            registro.abrir(ahora)
            activo = True
        elif activo:
            registro.cerrar(ahora)
            activo = False

        if mostrar:
            combinado = np.hstack([salida, mascara])
            cv2.imshow("Registro de movimiento", combinado)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
        time.sleep(delay)

    registro.cerrar_pendiente()
    return registro


def ejecutar(registro=None):
    """Opcion de menu: registro en vivo desde la webcam."""
    cap = abrir_camara()
    estado = {"cap": cap}

    def fuente():
        ok, frame = estado["cap"].read()
        return frame if ok else None

    try:
        print("Registrando eventos...  Q=salir y generar reporte")
        registro = procesar_flujo(fuente, delay=0.0, mostrar=True,
                                  registro=registro)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    tabla = registro.guardar_csv()
    registro.generar_reporte(tabla=tabla)
    print("Camara liberada. Volviendo al menu.")
    return registro


if __name__ == "__main__":
    ejecutar()
