"""Actividad 5 - Entrenamiento y conversion del modelo a TensorFlow Lite.

Genera 1000 temperaturas sinteticas entre 10 y 40 C, etiqueta clase 0
si T <= 25 C y clase 1 si T > 25 C, entrena una red neuronal binaria
con 800 datos y evalua con 200. Guarda modelo.keras y modelo.tflite.

Tambien expone cargar_modelo() y predecir() para el monitor virtual.
"""
import os
import numpy as np
import tensorflow as tf

from app import ruta

Keras = ruta("modelo.keras")
TFLITE = ruta("modelo.tflite")
PRUEBAS = [15, 20, 24.9, 25, 25.1, 30, 40]


def generar_datos(n=1000, semilla=42):
    rng = np.random.default_rng(semilla)
    x = rng.uniform(10, 40, size=(n, 1)).astype("float32")
    # Normalizamos a [0,1] para estabilizar el entrenamiento.
    x_norm = (x - 10.0) / 30.0
    y = (x[:, 0] > 25).astype("float32")
    return x_norm, y, x[:, 0]


def entrenar(epochs=40):
    x_norm, y, x_real = generar_datos()
    corte = 800
    x_tr, y_tr = x_norm[:corte], y[:corte]
    x_te, y_te = x_norm[corte:], y[corte:]

    modelo = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation="relu", input_shape=(1,)),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    modelo.compile(optimizer="adam", loss="binary_crossentropy",
                   metrics=["accuracy"])
    historial = modelo.fit(x_tr, y_tr, epochs=epochs, batch_size=32,
                           validation_split=0.1, verbose=0)
    acc = modelo.evaluate(x_te, y_te, verbose=0)[1]
    print(f"Exactitud en 200 datos de evaluacion: {acc:.4f}")
    print(f"Ultima perdida de entrenamiento: "
          f"{historial.history['loss'][-1]:.4f}")
    return modelo, acc


def convertir_a_tflite(modelo):
    modelo.save(Keras)
    print(f"Modelo Keras guardado: {Keras}")
    conv = tf.lite.TFLiteConverter.from_keras_model(modelo)
    tflite = conv.convert()
    with open(TFLITE, "wb") as f:
        f.write(tflite)
    print(f"Modelo TFLite guardado: {TFLITE} "
          f"({len(tflite) / 1024:.1f} KB)")
    return len(tflite)


class ModeloTFLite:
    """Envoltorio del interprete TFLite para inferencia rapida."""

    def __init__(self, ruta_modelo=TFLITE):
        if not os.path.exists(ruta_modelo):
            raise FileNotFoundError(
                f"No existe {ruta_modelo}. Ejecute primero la opcion 7 "
                "del menu para entrenar y convertir el modelo."
            )
        self.interprete = tf.lite.Interpreter(model_path=ruta_modelo)
        self.interprete.allocate_tensors()
        self.entrada = self.interprete.get_input_details()[0]
        self.salida = self.interprete.get_output_details()[0]

    def predecir_probabilidad(self, temperatura):
        """Devuelve P(clase 1) para una temperatura en grados Celsius."""
        x = np.array([[(temperatura - 10.0) / 30.0]], dtype="float32")
        self.interprete.set_tensor(self.entrada["index"], x)
        self.interprete.invoke()
        prob = float(self.interprete.get_tensor(self.salida["index"])[0][0])
        return prob

    def predecir_clase(self, temperatura):
        return int(self.predecir_probabilidad(temperatura) > 0.5)


def cargar_modelo():
    return ModeloTFLite()


def ejecutar():
    """Entrena, convierte y muestra la tabla de pruebas."""
    modelo, acc = entrenar()
    tamano = convertir_a_tflite(modelo)

    print("\n--- Tabla de pruebas del modelo TFLite ---")
    print(f"{'T (C)':>7} | {'Clase esperada':>15} | "
          f"{'P(alerta)':>9} | {'Clase predicha':>15} | Resultado")
    aciertos = 0
    tfl = cargar_modelo()
    for t in PRUEBAS:
        esperada = int(t > 25)
        prob = tfl.predecir_probabilidad(t)
        predicha = int(prob > 0.5)
        ok = predicha == esperada
        aciertos += ok
        print(f"{t:>7.1f} | {esperada:>15} | {prob:>9.4f} | "
              f"{predicha:>15} | {'OK' if ok else 'ERROR'}")
    print(f"\nAciertos: {aciertos}/{len(PRUEBAS)}")
    print(f"Tamano modelo.tflite: {tamano} bytes "
          f"({tamano / 1024:.1f} KB)")
    print("Nota: errores cercanos a 25 C son esperables porque la red "
          "aprende una aproximacion suave del umbral, no una regla exacta.")


if __name__ == "__main__":
    ejecutar()
