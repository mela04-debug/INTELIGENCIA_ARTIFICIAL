"""Evaluacion independiente; las muestras no se registran como entrenamiento."""
import numpy as np


class Evaluacion:
    ESTADOS = ("Buen estado", "Mal estado")

    def evaluar(self, aprendizaje_visual, alimento, muestras):
        muestras = list(muestras)
        presentes = {str(etiqueta).strip() for _, etiqueta in muestras}
        faltantes = set(self.ESTADOS) - presentes
        if faltantes:
            raise ValueError("La evaluacion debe incluir ambas clases: Buen estado y Mal estado.")
        total = correctos = 0
        por_clase = {s: {"total": 0, "correctos": 0, "recall": 0.0} for s in self.ESTADOS}
        detalles = []
        for embedding, real in muestras:
            real = str(real).strip()
            if real not in self.ESTADOS:
                raise ValueError(f"Etiqueta invalida: {real}")
            resultado = aprendizaje_visual.predecir(alimento, embedding)
            pred = resultado.get("estado", "Sin coincidencia")
            ok = pred == real
            total += 1; correctos += int(ok)
            por_clase[real]["total"] += 1
            por_clase[real]["correctos"] += int(ok)
            detalles.append({"real": real, "predicho": pred, "correcto": ok})
        precision = correctos / total if total else 0.0
        recalls = []
        for clase in self.ESTADOS:
            v = por_clase[clase]
            v["recall"] = v["correctos"] / v["total"] if v["total"] else 0.0
            recalls.append(v["recall"])
        balanced = sum(recalls) / 2
        return {"total": total, "correctos": correctos, "precision": precision,
                "precision_equilibrada": balanced, "por_clase": por_clase, "detalles": detalles}

    def validacion_leave_one_out(self, todos, alimento, k=5, umbral=0.0):
        """
        Estimación sin conjunto separado: cada ejemplo del alimento se
        predice con TODOS los demás ejemplos (de cualquier alimento),
        excluyéndose a sí mismo.

        todos: lista de dicts con 'id', 'alimento', 'estado', 'caracteristicas'.
        Es una estimación; un conjunto independiente es más fiable.
        Devuelve None si el alimento no tiene ejemplos de ambas clases.
        """
        if not todos:
            return None

        dimension = len(todos[0]["caracteristicas"])
        todos = [e for e in todos if len(e["caracteristicas"]) == dimension]

        matriz = np.array([e["caracteristicas"] for e in todos], dtype=float)
        normas = np.linalg.norm(matriz, axis=1)
        normas[normas == 0] = 1.0
        matriz = matriz / normas[:, None]

        clave = str(alimento).strip().casefold()
        indices = [
            i for i, e in enumerate(todos)
            if str(e["alimento"]).strip().casefold() == clave
            and e["estado"] in self.ESTADOS
        ]

        presentes = {todos[i]["estado"] for i in indices}
        if len(presentes) < 2:
            return None

        por_clase = {s: {"total": 0, "correctos": 0, "recall": 0.0} for s in self.ESTADOS}
        total = correctos = 0

        for i in indices:
            sims = matriz @ matriz[i]
            sims[i] = -np.inf
            orden = np.argsort(sims)[::-1][:k]
            votos = {}
            for j in orden:
                if sims[j] >= umbral and np.isfinite(sims[j]):
                    votos[todos[j]["estado"]] = votos.get(todos[j]["estado"], 0.0) + max(0.0, float(sims[j]))
            real = todos[i]["estado"]
            pred = max(votos, key=votos.get) if votos else "Sin coincidencia"
            ok = pred == real
            total += 1
            correctos += int(ok)
            por_clase[real]["total"] += 1
            por_clase[real]["correctos"] += int(ok)

        recalls = []
        for clase in self.ESTADOS:
            v = por_clase[clase]
            v["recall"] = v["correctos"] / v["total"] if v["total"] else 0.0
            recalls.append(v["recall"])

        return {"total": total, "correctos": correctos,
                "precision": correctos / total if total else 0.0,
                "precision_equilibrada": sum(recalls) / 2,
                "por_clase": por_clase, "metodo": "leave-one-out"}