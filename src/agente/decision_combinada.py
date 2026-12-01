"""Decisión final que COMBINA la memoria visual con el Q-Learning.

Antes, si existía memoria visual del alimento, esta decidía sola y el
Q-Learning quedaba ignorado. Ahora ambos votan con un peso y el
Q-Learning puede cambiar el diagnóstico final.
"""
import math

ACCIONES = ("Buen estado", "Mal estado")

PESO_VISUAL = 0.5
PESO_Q = 0.5
# Los valores Q van aprox. de -10 a +10; esta temperatura los convierte
# en probabilidades suaves (softmax).
TEMPERATURA_Q = 5.0


def probabilidades_q(valores_q, temperatura=TEMPERATURA_Q):
    """Convierte los valores Q de las dos acciones en probabilidades."""
    exponentes = {
        a: math.exp(valores_q.get(a, 0.0) / temperatura) for a in ACCIONES
    }
    total = sum(exponentes.values())
    return {a: exponentes[a] / total for a in ACCIONES}


def probabilidades_visual(pred_visual):
    """Convierte la predicción de la memoria visual en probabilidades."""
    estado = pred_visual.get("estado")
    if estado not in ACCIONES:
        return None
    confianza = float(pred_visual.get("confianza", 0.0))
    otro = ACCIONES[1] if estado == ACCIONES[0] else ACCIONES[0]
    return {estado: confianza, otro: 1.0 - confianza}


def combinar_decision(
    pred_visual,
    valores_q,
    hay_q,
    peso_visual=PESO_VISUAL,
    peso_q=PESO_Q,
):
    """
    Devuelve (diagnostico, confianza, fuente) o None si ninguna fuente
    puede decidir.

    fuente: "visual+q", "visual" o "q".
    - Si hay memoria visual Y Q-Learning con experiencia: votación ponderada.
    - Si solo hay una de las dos: decide esa.
    """
    p_visual = probabilidades_visual(pred_visual)
    p_q = probabilidades_q(valores_q) if hay_q else None

    if p_visual and p_q:
        puntaje = {
            a: peso_visual * p_visual[a] + peso_q * p_q[a] for a in ACCIONES
        }
        # En empate exacto gana la memoria visual.
        orden = sorted(
            ACCIONES,
            key=lambda a: (puntaje[a], p_visual[a]),
            reverse=True,
        )
        ganador = orden[0]
        total = sum(puntaje.values())
        return ganador, puntaje[ganador] / total, "visual+q"

    if p_visual:
        ganador = max(ACCIONES, key=lambda a: p_visual[a])
        return ganador, p_visual[ganador], "visual"

    if p_q:
        ganador = max(ACCIONES, key=lambda a: p_q[a])
        return ganador, p_q[ganador], "q"

    return None