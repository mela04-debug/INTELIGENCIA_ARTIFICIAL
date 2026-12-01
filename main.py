"""Entrenamiento rápido por consola con las imágenes de prueba.

Uso:  python main.py
Entrena el agente Q-Learning con la manzana (buen estado) y el
plátano (mal estado) y muestra la predicción antes de aprender.
"""
from pathlib import Path

from src.vision.procesamiento import analizar_imagen
from src.agente.q_learning import AgenteQLearning

PROYECTO = Path(__file__).resolve().parent


def entrenar_agente_con_imagen(agente, ruta_imagen, alimento, estado_real):
    print(f"\nProcesando imagen: {ruta_imagen}")

    try:
        estado_visual = analizar_imagen(str(ruta_imagen))
    except Exception as error:
        print(f"Error al procesar la imagen: {error}")
        return

    print(f"Patrón visual detectado: {estado_visual}")

    _, prediccion, _ = agente.predecir(estado_visual, alimento)
    print(f"El agente predice: {prediccion}")

    correcto = prediccion == estado_real
    print(
        "¡Acertó! Reforzando..." if correcto
        else f"Falló. El estado real es: {estado_real}. Corrigiendo..."
    )

    agente.registrar_feedback(
        estado_visual=estado_visual,
        accion_tomada=prediccion,
        correcto=correcto,
        estado_real=estado_real,
        alimento_real=alimento,
        imagen=str(ruta_imagen),
    )
    print("Conocimiento actualizado en la base de datos SQLite.")


if __name__ == "__main__":
    print("Iniciando entrenamiento del agente de detección de frutas...")

    agente = AgenteQLearning()

    casos = [
        ("manzana", "datos/imagenes_prueba/manzana.jpg", "Buen estado"),
        ("plátano", "datos/imagenes_prueba/platano.jpg", "Mal estado"),
    ]

    for alimento, ruta_relativa, estado_real in casos:
        ruta = PROYECTO / ruta_relativa

        if ruta.exists():
            entrenar_agente_con_imagen(agente, ruta, alimento, estado_real)
        else:
            print(f"Advertencia: no se encontró {ruta}")