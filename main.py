"""Entrenamiento por consola del agente Q-Learning (con exploración ε-greedy).

Uso:  python main.py

Recorre las imágenes de datos/aprendizaje/<alimento>/<estado>/ durante
varios episodios. En cada imagen el agente predice (a veces explora al
azar), recibe recompensa +10 / -10 según la etiqueta real y actualiza su
tabla Q. Al final muestra cómo evolucionó la precisión.

Usa una base de datos APARTE (datos/entrenamiento_demo.db) para no
modificar el conocimiento real de la aplicación.
"""
import random
from pathlib import Path

from src.agente.q_learning import AgenteQLearning
from src.almacenamiento.memoria_agente import MemoriaAgente
from src.vision.procesamiento import analizar_imagen

PROYECTO = Path(__file__).resolve().parent
CARPETA_DATOS = PROYECTO / "datos" / "aprendizaje"
DB_DEMO = PROYECTO / "datos" / "entrenamiento_demo.db"

EPISODIOS = 30
EPSILON_INICIAL = 0.3
EPSILON_MINIMO = 0.05
DECAIMIENTO = 0.9
SEMILLA = 42

ESTADOS = {"buen_estado": "Buen estado", "mal_estado": "Mal estado"}
EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp"}


def cargar_muestras():
    """Devuelve [(alimento, estado_visual, estado_real, ruta)]."""
    muestras = []
    if not CARPETA_DATOS.exists():
        return muestras

    for carpeta_alimento in sorted(CARPETA_DATOS.iterdir()):
        if not carpeta_alimento.is_dir():
            continue
        for carpeta_estado, estado_real in ESTADOS.items():
            carpeta = carpeta_alimento / carpeta_estado
            if not carpeta.is_dir():
                continue
            for imagen in sorted(carpeta.iterdir()):
                if imagen.suffix.lower() not in EXTENSIONES:
                    continue
                try:
                    estado_visual = analizar_imagen(str(imagen))
                except Exception as error:
                    print(f"  (se omite {imagen.name}: {error})")
                    continue
                muestras.append(
                    (carpeta_alimento.name, estado_visual, estado_real, imagen)
                )
    return muestras


def entrenar():
    random.seed(SEMILLA)

    print("Cargando imágenes y extrayendo patrones visuales...")
    muestras = cargar_muestras()
    if not muestras:
        print(f"No se encontraron imágenes en {CARPETA_DATOS}")
        return

    print(f"{len(muestras)} imágenes cargadas.\n")

    if DB_DEMO.exists():
        DB_DEMO.unlink()  # empezar desde cero en cada ejecución

    agente = AgenteQLearning(
        memoria=MemoriaAgente(ruta_db=DB_DEMO),
        epsilon=EPSILON_INICIAL,
        epsilon_minimo=EPSILON_MINIMO,
        decaimiento_epsilon=DECAIMIENTO,
    )

    print(f"{'Episodio':>8} {'Epsilon':>8} {'Explor.':>8} "
          f"{'Aciertos':>9} {'Precisión':>10} {'Recompensa':>11}")

    historial = []
    for episodio in range(1, EPISODIOS + 1):
        random.shuffle(muestras)
        aciertos = exploraciones = 0
        recompensa_total = 0.0
        epsilon_usado = agente.epsilon

        for alimento, estado_visual, estado_real, ruta in muestras:
            _, prediccion, _ = agente.predecir(estado_visual, alimento)
            exploro = agente.ultima_fue_exploracion
            correcto = prediccion == estado_real

            resultado = agente.registrar_feedback(
                estado_visual=estado_visual,
                accion_tomada=prediccion,
                correcto=correcto,
                estado_real=estado_real,
                alimento_real=alimento,
                imagen=str(ruta),
            )

            aciertos += int(correcto)
            exploraciones += int(exploro)
            recompensa_total += resultado["recompensa"]

        agente.decaer_epsilon()
        precision = aciertos / len(muestras)
        historial.append(precision)
        print(f"{episodio:>8} {epsilon_usado:>8.3f} {exploraciones:>8} "
              f"{aciertos:>5}/{len(muestras):<3} {precision:>9.1%} "
              f"{recompensa_total:>11.0f}")

    # Evaluación final SIN exploración (epsilon = 0): explotar lo aprendido.
    aciertos = sum(
        agente.predecir(ev, al, explorar=False)[1] == real
        for al, ev, real, _ in muestras
    )
    print(f"\nPrecisión final sin exploración: "
          f"{aciertos}/{len(muestras)} = {aciertos / len(muestras):.1%}")
    print(f"Precisión episodio 1: {historial[0]:.1%} -> "
          f"episodio {EPISODIOS}: {historial[-1]:.1%}")


if __name__ == "__main__":
    print("Entrenamiento Q-Learning con exploración ε-greedy\n")
    entrenar()