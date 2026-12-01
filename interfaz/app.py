import sys
import hashlib
import shutil
import re
import unicodedata
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk, ImageOps

PROYECTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROYECTO))

from src.vision.reconocimiento import ReconocedorAlimentos
from src.vision.procesamiento import analizar_imagen, obtener_imagenes_procesamiento
from src.agente.q_learning import AgenteQLearning
from src.agente.decision_combinada import combinar_decision
from src.agente.estadisticas_entrenamiento import EstadisticasEntrenamiento
from src.estimacion.vida_util import estimar_vida_util, obtener_rango_vida_util
from src.almacenamiento.memoria_agente import MemoriaAgente
from src.entrenamiento.gestor_entrenamiento import GestorEntrenamiento

COLORES = {
    "fondo": "#F8FAFC",
    "tarjeta": "#FFFFFF",
    "borde": "#E2E8F0",
    "texto_principal": "#0F172A",
    "texto_secundario": "#64748B",
    "primario": "#2563EB",
    "primario_hover": "#1D4ED8",
    "exito_bg": "#DCFCE7",
    "exito_fg": "#166534",
    "alerta_bg": "#FEF3C7",
    "alerta_fg": "#92400E",
    "peligro_bg": "#FEE2E2",
    "peligro_fg": "#991B1B",
    "neutro_bg": "#F1F5F9",
}

class AplicacionAlimentos:
    def __init__(self, ventana):
        self.ventana = ventana
        self.ventana.title("Detección de Alimentos · IA Didáctica")
        self.ventana.geometry("880x800")
        self.ventana.minsize(750, 650)
        self.ventana.configure(bg=COLORES["fondo"])

        self.ruta_imagen = None
        self.imagen_tk = None
        self.estado_actual = None
        self.diagnostico_actual = None
        self.feedback_registrado = False
        self.embedding_actual = None
        self.alimento_actual = None

        # Sugerencias para el campo de nombre (crece con los nombres que el usuario escriba)
        self.opciones_alimentos = [
            "Manzana", "Plátano", "Naranja", "Tomate", "Frutilla",
            "Cebolla", "Limón", "Zanahoria", "Mango", "Piña", "Pera",
            "Espinaca", "Apio", "Perejil", "Lechuga", "Papa"
        ]

        self.reconocedor = None
        self.agente = AgenteQLearning()
        self.estadisticas = EstadisticasEntrenamiento()
        self.memoria_niveles = MemoriaAgente()
        self.gestor_entrenamiento = GestorEntrenamiento(memoria=self.memoria_niveles, agente_q=self.agente)

        self.configurar_estilos()

        self.notebook = ttk.Notebook(self.ventana)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab_analisis = tk.Frame(self.notebook, bg=COLORES["fondo"])
        self.notebook.add(self.tab_analisis, text=" 📷 Análisis y Diagnóstico ")

        self.tab_memoria = tk.Frame(self.notebook, bg=COLORES["fondo"])
        self.notebook.add(self.tab_memoria, text=" 🧠 Cerebro de la IA (Patrones) ")

        self.tab_procesamiento = tk.Frame(self.notebook, bg=COLORES["fondo"])
        self.notebook.add(self.tab_procesamiento, text="  Procesamiento de imagen  ")

        self.tab_entrenamiento = tk.Frame(self.notebook, bg=COLORES["fondo"])
        self.notebook.add(self.tab_entrenamiento, text="  Proceso de Entrenamiento  ")

        self.configurar_scroll_analisis()
        self.configurar_scroll_procesamiento()
        self.configurar_scroll_entrenamiento()

        self.crear_interfaz_analisis()
        self.crear_interfaz_memoria()
        self.crear_interfaz_procesamiento()
        self.crear_interfaz_entrenamiento()

        self.ventana.bind_all("<MouseWheel>", self._desplazar_scroll)
        self.imagen_tk = None
        self.estado_texto.set("Inicializando modelo neuronal...")
        self.ventana.after(100, self.cargar_modelo)

    def configurar_estilos(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Modern.TCombobox",
            fieldbackground=COLORES["tarjeta"],
            background=COLORES["neutro_bg"],
            bordercolor=COLORES["borde"],
            arrowcolor=COLORES["texto_principal"],
            padding=6
        )
        style.configure("TNotebook", background=COLORES["fondo"], borderwidth=0)
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=[15, 8])

    def configurar_scroll_analisis(self):
        self.canvas = tk.Canvas(self.tab_analisis, bg=COLORES["fondo"], highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self.tab_analisis, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.contenido_frame = tk.Frame(self.canvas, bg=COLORES["fondo"])
        self.canvas_window = self.canvas.create_window((0, 0), window=self.contenido_frame, anchor="nw")

        self.contenido_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfig(self.canvas_window, width=e.width))

    def configurar_scroll_procesamiento(self):
        self.canvas_procesamiento = tk.Canvas(self.tab_procesamiento, bg=COLORES["fondo"], highlightthickness=0)

        self.scrollbar_procesamiento = ttk.Scrollbar(self.tab_procesamiento, orient="vertical", command=self.canvas_procesamiento.yview)
        self.canvas_procesamiento.configure(yscrollcommand=self.scrollbar_procesamiento.set)
        self.scrollbar_procesamiento.pack(side="right", fill="y")
        self.canvas_procesamiento.pack(side="left", fill="both", expand=True)

        self.contenido_procesamiento = tk.Frame(self.canvas_procesamiento, bg=COLORES["fondo"])

        self.canvas_procesamiento_window = (self.canvas_procesamiento.create_window((0, 0), window=self.contenido_procesamiento, anchor="nw"))

        self.contenido_procesamiento.bind("<Configure>",lambda e: self.canvas_procesamiento.configure(scrollregion=self.canvas_procesamiento.bbox("all")))

        self.canvas_procesamiento.bind("<Configure>", lambda e: self.canvas_procesamiento.itemconfig(self.canvas_procesamiento_window, width=e.width))

    def _desplazar_scroll(self, event):
        pestaña_actual = self.notebook.select()

        if pestaña_actual == str(self.tab_analisis):
            canvas = self.canvas

        elif pestaña_actual == str(self.tab_procesamiento):
            canvas = self.canvas_procesamiento

        elif pestaña_actual == str(self.tab_entrenamiento):
            canvas = self.canvas_entrenamiento

        else:
            return

        canvas.yview_scroll(int(-1 * (event.delta / 120)),"units")

        return "break"

    def crear_tarjeta(self, parent, pady=(0, 16)):
        card = tk.Frame(parent, bg=COLORES["tarjeta"], highlightbackground=COLORES["borde"], highlightthickness=1, padx=24, pady=18)
        card.pack(fill="x", padx=45, pady=pady)
        return card

    def configurar_scroll_entrenamiento(self):
        self.canvas_entrenamiento = tk.Canvas(
            self.tab_entrenamiento, bg=COLORES["fondo"], highlightthickness=0
        )
        scrollbar = ttk.Scrollbar(
            self.tab_entrenamiento, orient="vertical",
            command=self.canvas_entrenamiento.yview
        )
        self.canvas_entrenamiento.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.canvas_entrenamiento.pack(side="left", fill="both", expand=True)
        self.contenido_entrenamiento = tk.Frame(
            self.canvas_entrenamiento, bg=COLORES["fondo"]
        )
        self.canvas_entrenamiento_window = self.canvas_entrenamiento.create_window(
            (0, 0), window=self.contenido_entrenamiento, anchor="nw"
        )
        self.contenido_entrenamiento.bind(
            "<Configure>",
            lambda e: self.canvas_entrenamiento.configure(
                scrollregion=self.canvas_entrenamiento.bbox("all")
            )
        )
        self.canvas_entrenamiento.bind(
            "<Configure>",
            lambda e: self.canvas_entrenamiento.itemconfig(
                self.canvas_entrenamiento_window, width=e.width
            )
        )

    def crear_interfaz_entrenamiento(self):
        header = tk.Frame(self.contenido_entrenamiento, bg=COLORES["fondo"])
        header.pack(fill="x", padx=45, pady=(24, 14))
        tk.Label(
            header, text="Proceso de Entrenamiento",
            font=("Segoe UI", 22, "bold"), fg=COLORES["texto_principal"],
            bg=COLORES["fondo"]
        ).pack(anchor="w")
        tk.Label(
            header, text="Seguimiento individual del aprendizaje de frutas y verduras.",
            font=("Segoe UI", 11), fg=COLORES["texto_secundario"],
            bg=COLORES["fondo"]
        ).pack(anchor="w", pady=(2, 0))

        self.contenedor_tarjetas_entrenamiento = tk.Frame(
            self.contenido_entrenamiento, bg=COLORES["fondo"]
        )
        self.contenedor_tarjetas_entrenamiento.pack(
            fill="both", expand=True, padx=10, pady=(8, 25)
        )
        controles = tk.Frame(self.contenido_entrenamiento, bg=COLORES["fondo"])
        controles.pack(fill="x", padx=35, pady=(0, 12))
        tk.Button(controles, text="Reiniciar TODO el aprendizaje", font=("Segoe UI", 9, "bold"),
                  fg="#FFFFFF", bg="#B91C1C", relief="flat", cursor="hand2", padx=12, pady=7,
                  command=self.reiniciar_todo_aprendizaje).pack(anchor="center")
        self.actualizar_vista_entrenamiento()

    def actualizar_vista_entrenamiento(self):
        if not hasattr(self, "contenedor_tarjetas_entrenamiento"):
            return

        for widget in self.contenedor_tarjetas_entrenamiento.winfo_children():
            widget.destroy()

        registros = self.estadisticas.obtener_registros()
        if not registros:
            vacio = tk.Frame(
                self.contenedor_tarjetas_entrenamiento, bg=COLORES["tarjeta"],
                highlightbackground=COLORES["borde"], highlightthickness=1,
                padx=24, pady=28
            )
            vacio.pack(fill="x", padx=30, pady=14)
            tk.Label(
                vacio, text="Aún no hay alimentos evaluados",
                font=("Segoe UI", 14, "bold"), fg=COLORES["texto_principal"],
                bg=COLORES["tarjeta"]
            ).pack(anchor="center")
            tk.Label(
                vacio,
                text="Analiza una imagen y confirma o corrige el diagnóstico para comenzar a registrar el aprendizaje.",
                font=("Segoe UI", 10), fg=COLORES["texto_secundario"],
                bg=COLORES["tarjeta"], wraplength=850, justify="left"
            ).pack(anchor="center", pady=(6, 0))
            return

        for registro in registros:
            intentos = int(registro.get("intentos", 0))
            correctos = int(registro.get("correctos", 0))
            fallas = int(registro.get("fallas", 0))
            corregidos = int(registro.get("corregidos", 0))
            porcentaje = (correctos / intentos * 100) if intentos else 0.0
            # El nivel guardado proviene de la evaluación independiente; no del porcentaje de feedback.
            memorias = self.memoria_niveles.obtener_memorias_visuales(registro.get("alimento", ""))
            ejemplos = {"Buen estado": 0, "Mal estado": 0}
            for muestra in memorias:
                etiqueta = muestra.get("estado")
                if etiqueta in ejemplos:
                    ejemplos[etiqueta] += 1
            niveles_guardados = self.memoria_niveles.obtener_niveles()
            nivel_registro = next((n for n in niveles_guardados if str(n.get("alimento", "")).casefold() == str(registro.get("alimento", "")).casefold()), None)
            nivel_actual = nivel_registro.get("nivel", "Básico") if nivel_registro else "Básico"

            tarjeta = tk.Frame(
                self.contenedor_tarjetas_entrenamiento, bg=COLORES["tarjeta"],
                highlightbackground=COLORES["borde"], highlightthickness=1,
                padx=24, pady=20
            )
            tarjeta.pack(fill="x", padx=22, pady=10)

            encabezado = tk.Frame(tarjeta, bg=COLORES["tarjeta"])
            encabezado.pack(fill="x", pady=(0, 12))
            tk.Label(
                encabezado, text=registro.get("alimento", "Desconocido").upper(),
                font=("Segoe UI", 19, "bold"), fg=COLORES["texto_principal"],
                bg=COLORES["tarjeta"]
            ).pack(anchor="center")

            nombre = registro.get("alimento", "").casefold()
            tipo = "VERDURA" if nombre in {
                "zanahoria", "tomate", "cebolla", "espinaca", "apio",
                "perejil", "lechuga", "papa", "pepino", "brócoli",
                "pimiento", "calabacín"
            } else "FRUTA"
            color_tipo = "#DCFCE7" if tipo == "VERDURA" else "#DBEAFE"
            texto_tipo = "#166534" if tipo == "VERDURA" else "#1D4ED8"
            tk.Label(
                encabezado, text=f" {tipo} ", font=("Segoe UI", 9, "bold"),
                fg=texto_tipo, bg=color_tipo, padx=12, pady=6
            ).pack(anchor="center", pady=(5, 0))

            metricas = tk.Frame(tarjeta, bg=COLORES["tarjeta"])
            metricas.pack(fill="x")
            for columna in range(4):
                metricas.columnconfigure(columna, weight=1)

            valores = [
                ("Intentos", intentos, COLORES["texto_principal"]),
                ("Correctos", correctos, COLORES["exito_fg"]),
                ("Fallas", fallas, "#DC2626"),
                ("Corregidos", corregidos, COLORES["primario"])
            ]
            for columna, (etiqueta, valor, color) in enumerate(valores):
                bloque = tk.Frame(metricas, bg=COLORES["tarjeta"])
                bloque.grid(row=0, column=columna, sticky="nsew", padx=5)
                tk.Label(
                    bloque, text=etiqueta, font=("Segoe UI", 10),
                    fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]
                ).pack()
                tk.Label(
                    bloque, text=str(valor), font=("Segoe UI", 22, "bold"),
                    fg=color, bg=COLORES["tarjeta"]
                ).pack()

            pie = tk.Frame(tarjeta, bg=COLORES["tarjeta"])
            pie.pack(fill="x", pady=(14, 0))
            tk.Label(
                pie, text=f"NIVEL DE APRENDIZAJE: {nivel_actual.upper()}",
                font=("Segoe UI", 12, "bold"), fg=COLORES["texto_principal"],
                bg=COLORES["tarjeta"]
            ).pack(anchor="center", pady=(0, 8))

            colores_nivel = {"Básico": "#64748B", "Intermedio": "#D97706", "Avanzado": "#16A34A"}
            fila_niveles = tk.Frame(pie, bg=COLORES["tarjeta"])
            fila_niveles.pack(anchor="center")
            for etiqueta_nivel in ("Básico", "Intermedio", "Avanzado"):
                activo = etiqueta_nivel == nivel_actual
                fondo_nivel = colores_nivel[etiqueta_nivel] if activo else "#E2E8F0"
                texto_nivel = "#FFFFFF" if activo else COLORES["texto_secundario"]
                tk.Label(
                    fila_niveles, text=etiqueta_nivel, font=("Segoe UI", 10, "bold"),
                    fg=texto_nivel, bg=fondo_nivel, padx=14, pady=7
                ).pack(side="left", padx=(0, 8))
            tk.Label(
                pie, text=f"Ejemplos guardados: {ejemplos['Buen estado']} Buen estado · {ejemplos['Mal estado']} Mal estado",
                font=("Segoe UI", 9), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]
            ).pack(anchor="center", pady=(8, 0))
            tk.Label(
                pie, text="El nivel se actualiza automáticamente cuando hay imágenes de evaluación de ambas clases.",
                font=("Segoe UI", 9), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]
            ).pack(anchor="center", pady=(6, 0))
            acciones_refuerzo = tk.Frame(pie, bg=COLORES["tarjeta"])
            acciones_refuerzo.pack(anchor="center", pady=(8, 0))
            tk.Button(acciones_refuerzo, text="＋ Reforzar: Buen estado", font=("Segoe UI", 9, "bold"),
                      fg="#166534", bg="#DCFCE7", relief="flat", cursor="hand2", padx=10, pady=6,
                      command=lambda a=registro.get("alimento", ""): self.reforzar_desde_imagenes(a, "Buen estado")).pack(side="left", padx=4)
            tk.Button(acciones_refuerzo, text="＋ Reforzar: Mal estado", font=("Segoe UI", 9, "bold"),
                      fg="#991B1B", bg="#FEE2E2", relief="flat", cursor="hand2", padx=10, pady=6,
                      command=lambda a=registro.get("alimento", ""): self.reforzar_desde_imagenes(a, "Mal estado")).pack(side="left", padx=4)
            tk.Button(acciones_refuerzo, text="Reiniciar alimento", font=("Segoe UI", 9),
                      fg="#FFFFFF", bg="#B91C1C", relief="flat", cursor="hand2", padx=10, pady=6,
                      command=lambda a=registro.get("alimento", ""): self.reiniciar_aprendizaje_alimento(a)).pack(side="left", padx=4)

    def reforzar_desde_imagenes(self, alimento, etiqueta):
        if self.reconocedor is None:
            messagebox.showwarning("Modelo no listo", "Espera a que el modelo neuronal termine de cargar.")
            return
        rutas = filedialog.askopenfilenames(title=f"Selecciona imágenes de {alimento} · {etiqueta}",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.webp *.bmp"), ("Todos", "*.*")])
        if not rutas: return
        if not messagebox.askyesno("Confirmar refuerzo", f"Se guardarán {len(rutas)} imagen(es) de {alimento} como '{etiqueta}'.\n\n¿Continuar?"):
            return
        guardadas = 0
        errores = []
        for ruta in rutas:
            try:
                imagen_aprendizaje = self.guardar_imagen_aprendizaje(alimento, etiqueta, ruta)
                embedding = self.reconocedor.extraer_caracteristicas(imagen_aprendizaje)
                self.gestor_entrenamiento.visual.registrar_ejemplo(alimento, etiqueta, embedding, imagen=imagen_aprendizaje)
                guardadas += 1
            except Exception as e:
                errores.append(f"{Path(ruta).name}: {e}")
        self.actualizar_vista_entrenamiento()
        mensaje = f"Guardadas {guardadas} imagen(es) de {alimento} · {etiqueta}."
        if errores: mensaje += "\n\nErrores:\n" + "\n".join(errores[:5])
        messagebox.showinfo("Refuerzo de aprendizaje", mensaje)

    def reiniciar_aprendizaje_alimento(self, alimento):
        if not messagebox.askyesno("Confirmar reinicio", f"Se eliminará el aprendizaje registrado para {alimento} (memoria visual, Q, experiencias, nivel y estadísticas).\n\nEsta acción no se puede deshacer. ¿Continuar?"):
            return
        self._borrar_datos_aprendizaje(alimento)
        self.actualizar_vista_entrenamiento()
        messagebox.showinfo("Reinicio", f"Se reinició el aprendizaje de {alimento}.")

    def reiniciar_todo_aprendizaje(self):
        if not messagebox.askyesno("Reiniciar todo", "Se eliminará el aprendizaje registrado de TODOS los alimentos.\n\nSe recomienda hacer copia de seguridad. ¿Continuar?"):
            return
        self._borrar_datos_aprendizaje(None)
        self.actualizar_vista_entrenamiento()
        messagebox.showinfo("Reinicio", "Se reinició el aprendizaje de todos los alimentos.")

    def _borrar_datos_aprendizaje(self, alimento=None):
        memoria = self.memoria_niveles
        with memoria.conectar() as con:
            tablas = ("experiencias", "memoria_visual", "valores_q", "estadisticas", "niveles")
            for tabla in tablas:
                if alimento:
                    con.execute(f"DELETE FROM {tabla} WHERE LOWER(alimento)=LOWER(?)", (alimento,))
                else:
                    con.execute(f"DELETE FROM {tabla}")
        # El JSON de estadísticas de interfaz también se limpia, para que no queden métricas desfasadas.
        claves = [k for k,v in self.estadisticas.datos.items() if not alimento or str(v.get("alimento", k)).casefold()==alimento.casefold()]
        for clave in claves: self.estadisticas.datos.pop(clave, None)
        self.estadisticas.guardar()
        # Q-table JSON legado, si existiera, se limpia sin eliminar el archivo.
        for qpath in (PROYECTO / "q_table.json", PROYECTO / "models" / "q_table.json"):
            if qpath.exists():
                try:
                    import json
                    with qpath.open("r", encoding="utf-8") as f: qdata=json.load(f)
                    if alimento and isinstance(qdata, dict): qdata.pop(alimento, None); qdata.pop(alimento.casefold(), None)
                    elif not alimento: qdata={}
                    with qpath.open("w", encoding="utf-8") as f: json.dump(qdata, f, indent=2, ensure_ascii=False)
                except Exception: pass

    def crear_interfaz_analisis(self):
        header = tk.Frame(self.contenido_frame, bg=COLORES["fondo"])
        header.pack(fill="x", padx=45, pady=(24, 14))

        tk.Label(header, text="Detección de Alimentos", font=("Segoe UI", 22, "bold"), fg=COLORES["texto_principal"], bg=COLORES["fondo"]).pack(anchor="w")
        tk.Label(header, text="Evaluación visual del estado, estimación de vida útil y aprendizaje por refuerzo", font=("Segoe UI", 10), fg=COLORES["texto_secundario"], bg=COLORES["fondo"]).pack(anchor="w", pady=(2, 0))

        card_visor = self.crear_tarjeta(self.contenido_frame, pady=(0, 14))
        self.contenedor_imagen = tk.Frame(card_visor, width=380, height=220, bg=COLORES["neutro_bg"], highlightbackground=COLORES["borde"], highlightthickness=1)
        self.contenedor_imagen.pack_propagate(False)
        self.contenedor_imagen.pack(pady=(4, 14))

        self.panel_imagen = tk.Label(self.contenedor_imagen, text="Selecciona una fotografía del alimento", font=("Segoe UI", 10), fg=COLORES["texto_secundario"], bg=COLORES["neutro_bg"])
        self.panel_imagen.pack(expand=True, fill="both")

        fila_nombre = tk.Frame(card_visor, bg=COLORES["tarjeta"])
        fila_nombre.pack(pady=(0, 12))
        tk.Label(fila_nombre, text="Alimento:", font=("Segoe UI", 10, "bold"), fg=COLORES["texto_principal"], bg=COLORES["tarjeta"]).pack(side="left", padx=(0, 8))
        self.nombre_alimento = tk.StringVar()
        self.entrada_alimento = ttk.Combobox(fila_nombre, textvariable=self.nombre_alimento, values=self.opciones_alimentos, state="normal", style="Modern.TCombobox", width=22, font=("Segoe UI", 10))
        self.entrada_alimento.pack(side="left")
        self.entrada_alimento.bind("<Return>", lambda e: self.analizar_alimento())

        botones_visor = tk.Frame(card_visor, bg=COLORES["tarjeta"])
        botones_visor.pack()

        self.boton_imagen = tk.Button(botones_visor, text="Cargar imagen", font=("Segoe UI", 10, "bold"), fg="#FFFFFF", bg=COLORES["primario"], relief="flat", cursor="hand2", padx=20, pady=8, command=self.seleccionar_imagen)
        self.boton_imagen.pack(side="left", padx=10)

        self.boton_analizar = tk.Button(botones_visor, text="Analizar estado", font=("Segoe UI", 10, "bold"), fg="#FFFFFF", bg=COLORES["texto_principal"], relief="flat", cursor="hand2", padx=20, pady=8, command=self.analizar_alimento)
        self.boton_analizar.pack(side="left", padx=10)

        self.boton_limpiar = tk.Button(botones_visor, text="🗑️ Limpiar y subir otra", font=("Segoe UI", 10, "bold"), fg=COLORES["texto_principal"], bg=COLORES["borde"], relief="flat", cursor="hand2", padx=20, pady=8, command=self.limpiar_interfaz)
        self.boton_limpiar.pack(side="left", padx=10)

        self.estado_texto = tk.StringVar(value="Preparando sistema...")
        tk.Label(card_visor, textvariable=self.estado_texto, font=("Segoe UI", 9), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]).pack(pady=(12, 0))

        card_resultados = self.crear_tarjeta(self.contenido_frame, pady=(0, 14))
        tk.Label(card_resultados, text="DIAGNÓSTICO DEL AGENTE", font=("Segoe UI", 9, "bold"), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]).pack(anchor="w", pady=(0, 10))

        grid_metricas = tk.Frame(card_resultados, bg=COLORES["tarjeta"])
        grid_metricas.pack(fill="x", pady=(0, 12))
        grid_metricas.columnconfigure(0, weight=1)
        grid_metricas.columnconfigure(1, weight=1)

        self.alimento_var = tk.StringVar(value="--")
        self.confianza_var = tk.StringVar(value="--")
        self.diagnostico_var = tk.StringVar(value="--")
        self.vida_util_var = tk.StringVar(value="--")

        self._crear_dato(grid_metricas, "Alimento (ingresado)", self.alimento_var, 0, 0)
        self._crear_dato(grid_metricas, "Estado sanitario", self.diagnostico_var, 0, 1)
        self._crear_dato(grid_metricas, "Vida útil estimada", self.vida_util_var, 1, 0)

        self.alerta_texto = tk.StringVar(value="En espera de análisis.")
        self.banner_alerta = tk.Frame(card_resultados, bg=COLORES["neutro_bg"], padx=14, pady=10)
        self.banner_alerta.pack(fill="x", pady=(4, 0))
        self.label_alerta = tk.Label(self.banner_alerta, textvariable=self.alerta_texto, font=("Segoe UI", 10, "bold"), fg=COLORES["texto_secundario"], bg=COLORES["neutro_bg"], justify="left")
        self.label_alerta.pack(anchor="w")

        card_feedback = self.crear_tarjeta(self.contenido_frame, pady=(0, 28))
        tk.Label(card_feedback, text="ENTRENAMIENTO POR REFUERZO (Q-LEARNING)", font=("Segoe UI", 9, "bold"), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]).pack(anchor="w", pady=(0, 4))
        tk.Label(card_feedback, text="¿El estado diagnosticado es correcto?", font=("Segoe UI", 10), fg=COLORES["texto_principal"], bg=COLORES["tarjeta"]).pack(anchor="w", pady=(0, 12))

        botones_frame = tk.Frame(card_feedback, bg=COLORES["tarjeta"])
        botones_frame.pack(anchor="w")

        self.boton_correcto = tk.Button(botones_frame, text="✓  Estado correcto (+1)", font=("Segoe UI", 10, "bold"), fg=COLORES["exito_fg"], bg=COLORES["exito_bg"], relief="flat", cursor="hand2", padx=18, pady=7, command=self.confirmar_diagnostico, state="disabled")
        self.boton_correcto.pack(side="left", padx=(0, 10))

        self.boton_corregir = tk.Button(botones_frame, text="✕  Corregir estado (-1)", font=("Segoe UI", 10, "bold"), fg=COLORES["peligro_fg"], bg=COLORES["peligro_bg"], relief="flat", cursor="hand2", padx=18, pady=7, command=self.mostrar_correccion, state="disabled")
        self.boton_corregir.pack(side="left")

        self.correccion_frame = tk.Frame(card_feedback, bg=COLORES["tarjeta"])
        self.estado_seleccionado = tk.StringVar()

        tk.Label(self.correccion_frame, text="Indica el estado real del alimento:", font=("Segoe UI", 9, "bold"), fg=COLORES["primario"], bg=COLORES["tarjeta"]).pack(anchor="w", pady=(12, 4))

        fila_corr = tk.Frame(self.correccion_frame, bg=COLORES["tarjeta"])
        fila_corr.pack(anchor="w")

        self.lista_estados = ttk.Combobox(fila_corr, textvariable=self.estado_seleccionado, values=["Buen estado", "Mal estado"], state="readonly", style="Modern.TCombobox", width=15, font=("Segoe UI", 10))
        self.lista_estados.pack(side="left", padx=(0, 10))

        tk.Button(fila_corr, text="Guardar aprendizaje", font=("Segoe UI", 9, "bold"), fg="#FFFFFF", bg=COLORES["texto_principal"], relief="flat", cursor="hand2", padx=14, pady=6, command=self.guardar_correccion).pack(side="left")

        self.mensaje_texto = tk.StringVar(value="")
        tk.Label(card_feedback, textvariable=self.mensaje_texto, font=("Segoe UI", 9, "bold"), fg=COLORES["primario"], bg=COLORES["tarjeta"]).pack(anchor="w", pady=(10, 0))

    def crear_interfaz_memoria(self):
        header = tk.Frame(self.tab_memoria, bg=COLORES["fondo"])
        header.pack(fill="x", padx=45, pady=(24, 14))

        tk.Label(header, text="Análisis de Patrones Visuales", font=("Segoe UI", 22, "bold"), fg=COLORES["texto_principal"], bg=COLORES["fondo"]).pack(anchor="w")
        tk.Label(header, text="Aquí puedes ver exactamente qué características extrae la IA para aprender.", font=("Segoe UI", 10), fg=COLORES["texto_secundario"], bg=COLORES["fondo"]).pack(anchor="w", pady=(2, 0))

        card_info = self.crear_tarjeta(self.tab_memoria, pady=(10, 14))

        tk.Label(card_info, text="EL AGENTE NO VE PÍXELES. VE LO SIGUIENTE:", font=("Segoe UI", 9, "bold"), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]).pack(anchor="w", pady=(0, 15))

        self.patron_var = tk.StringVar(value="Sube una imagen para ver el patrón.")
        self.tono_var = tk.StringVar(value="--")
        self.manchas_var = tk.StringVar(value="--")
        self.textura_var = tk.StringVar(value="--")

        grid_memoria = tk.Frame(card_info, bg=COLORES["tarjeta"])
        grid_memoria.pack(fill="x", pady=5)

        self._crear_dato_memoria(grid_memoria, "🎨 Tono de Color:", self.tono_var, 0)
        self._crear_dato_memoria(grid_memoria, "🦠 Nivel de Manchas:", self.manchas_var, 1)
        self._crear_dato_memoria(grid_memoria, "🧊 Tipo de Textura:", self.textura_var, 2)

        tk.Frame(card_info, height=1, bg=COLORES["borde"]).pack(fill="x", pady=20)

        tk.Label(card_info, text="PATRÓN VISUAL DE LA IMAGEN (se guarda junto al aprendizaje en SQLite):", font=("Segoe UI", 9, "bold"), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]).pack(anchor="w", pady=(0, 5))

        lbl_patron = tk.Label(card_info, textvariable=self.patron_var, font=("Consolas", 11, "bold"), fg=COLORES["exito_fg"], bg=COLORES["exito_bg"], padx=15, pady=10)
        lbl_patron.pack(fill="x", pady=(5, 10))

        texto_explicativo = "Cuando confirmas o corriges el estado en la pestaña anterior, el agente guarda este patrón y el embedding de la imagen en su base de datos (SQLite) junto con el alimento que escribiste. Así aprende a reconocer el estado de ese alimento en futuros análisis."
        msg = tk.Message(card_info, text=texto_explicativo, font=("Segoe UI", 9), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"], width=600)
        msg.pack(anchor="w")

    def crear_interfaz_procesamiento(self):
        header = tk.Frame(self.contenido_procesamiento, bg=COLORES["fondo"])
        header.pack(fill="x", padx=45, pady=(24, 14))
        tk.Label(header, text="Procesamiento de Imagen", font=("Segoe UI", 22, "bold"), fg=COLORES["texto_principal"], bg=COLORES["fondo"]).pack(anchor="w")
        tk.Label(header, text="Visualización de la imagen original, sus canales RGB y su conversión a escala de grises.", font=("Segoe UI", 10), fg=COLORES["texto_secundario"], bg=COLORES["fondo"], wraplength=700, justify="left").pack(anchor="w", pady=(2, 0))
        card = self.crear_tarjeta(self.contenido_procesamiento, pady=(10, 14))

        tk.Label(card, text="VISUALIZACIÓN DE COMPONENTES", font=("Segoe UI", 9, "bold"), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]).pack(anchor="w", pady=(0, 12))

        grid = tk.Frame(card, bg=COLORES["tarjeta"])
        grid.pack(fill="both", expand=True)

        for columna in range(2):
            grid.columnconfigure(columna, weight=1)

        self.paneles_procesamiento = {}
        self.imagenes_procesamiento_tk = {}

        componentes = [("original", "Imagen original", 0, 0), ("gris", "Escala de grises", 0, 1), ("r", "Canal R - Rojo", 1, 0), ("g", "Canal G - Verde", 1, 1), ("b", "Canal B - Azul", 2, 0)]

        for clave, titulo, fila, columna in componentes:
            panel = tk.Frame(grid, bg=COLORES["neutro_bg"], padx=8, pady=8)
            panel.grid(row=fila, column=columna, sticky="nsew", padx=6, pady=6)

            tk.Label(panel, text=titulo, font=("Segoe UI", 10, "bold"), fg=COLORES["texto_principal"], bg=COLORES["neutro_bg"]).pack(pady=(0, 6))

            imagen_label = tk.Label(panel, text="Selecciona una imagen para visualizar", font=("Segoe UI", 9), fg=COLORES["texto_secundario"], bg=COLORES["neutro_bg"], anchor="center", justify="center")
            imagen_label.pack(fill="both", expand=True)

            self.paneles_procesamiento[clave] = imagen_label

        card_info = tk.Frame(grid, bg=COLORES["tarjeta"], padx=10, pady=10)
        card_info.grid(row=2, column=1, sticky="nsew", padx=6, pady=6)

        tk.Label(card_info, text="INFORMACIÓN DE LA IMAGEN", font=("Segoe UI", 9, "bold"), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]).pack(anchor="w", pady=(0, 10))

        self.dimension_var = tk.StringVar(value="--")
        self.media_r_var = tk.StringVar(value="--")
        self.media_g_var = tk.StringVar(value="--")
        self.media_b_var = tk.StringVar(value="--")
        self.media_gris_var = tk.StringVar(value="--")

        datos = [("Dimensiones:", self.dimension_var), ("Media R:", self.media_r_var), ("Media G:", self.media_g_var), ("Media B:", self.media_b_var), ("Media gris:", self.media_gris_var)]

        for etiqueta, variable in datos:
            fila = tk.Frame(card_info, bg=COLORES["tarjeta"])
            fila.pack(fill="x", pady=4)

            tk.Label(fila, text=etiqueta, font=("Segoe UI", 9), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]).pack(side="left")
            tk.Label(fila, textvariable=variable, font=("Segoe UI", 9, "bold"), fg=COLORES["texto_principal"], bg=COLORES["tarjeta"]).pack(side="right")

    def actualizar_vista_procesamiento(self):
        """
        Obtiene los componentes de la imagen y actualiza los paneles de visualización.
        """
        if self.ruta_imagen is None:
            return

        try:
            datos = obtener_imagenes_procesamiento(self.ruta_imagen)

            componentes = {
            "original": datos["imagen_rgb"],
            "r": datos["visual_r"],
            "g": datos["visual_g"],
            "b": datos["visual_b"],
            "gris": datos["imagen_gris"]
            }

            for clave, matriz in componentes.items():

                imagen = Image.fromarray(matriz)

                imagen = ImageOps.contain(imagen, (260, 160),method=Image.Resampling.LANCZOS)

                imagen_tk = ImageTk.PhotoImage(imagen)

                self.imagenes_procesamiento_tk[clave] = imagen_tk

                self.paneles_procesamiento[clave].config(image=imagen_tk, text="")

            self.dimension_var.set(f'{datos["ancho"]} x {datos["alto"]} píxeles')

            self.media_r_var.set(f'{datos["media_r"]:.2f}')
            self.media_g_var.set(f'{datos["media_g"]:.2f}')
            self.media_b_var.set(f'{datos["media_b"]:.2f}')
            self.media_gris_var.set(f'{datos["media_gris"]:.2f}')

        except Exception as error:
            messagebox.showwarning("Procesamiento de imagen", f"No se pudo generar la visualización:\n{error}")

    def _crear_dato(self, parent, etiqueta, variable, fila, columna):
        bloque = tk.Frame(parent, bg=COLORES["tarjeta"])
        bloque.grid(row=fila, column=columna, sticky="w", pady=6, padx=(0, 15))
        tk.Label(bloque, text=etiqueta, font=("Segoe UI", 9), fg=COLORES["texto_secundario"], bg=COLORES["tarjeta"]).pack(anchor="w")
        tk.Label(bloque, textvariable=variable, font=("Segoe UI", 13, "bold"), fg=COLORES["texto_principal"], bg=COLORES["tarjeta"]).pack(anchor="w")

    def _crear_dato_memoria(self, parent, etiqueta, variable, fila):
        bloque = tk.Frame(parent, bg=COLORES["tarjeta"])
        bloque.grid(row=fila, column=0, sticky="w", pady=8)
        tk.Label(bloque, text=etiqueta, font=("Segoe UI", 10, "bold"), fg=COLORES["texto_principal"], bg=COLORES["tarjeta"], width=20, anchor="w").pack(side="left")
        tk.Label(bloque, textvariable=variable, font=("Segoe UI", 11), fg=COLORES["primario"], bg=COLORES["tarjeta"]).pack(side="left", padx=10)

    def cargar_modelo(self):
        try:
            self.reconocedor = ReconocedorAlimentos()
            self.estado_texto.set("Extractor visual listo · Escribe el alimento y carga una imagen")
            self.boton_imagen.config(state="normal")
        except Exception as error:
            self.estado_texto.set("Error al cargar el modelo de reconocimiento.")
            messagebox.showerror("Error", f"No se pudo cargar el modelo:\n{error}")

    def seleccionar_imagen(self):
        ruta = filedialog.askopenfilename(title="Seleccionar imagen", filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.webp"), ("Todos los archivos", "*.*")])
        if not ruta: return
        self.limpiar_resultados()
        self.ruta_imagen = Path(ruta)
        self.mostrar_imagen()
        self.actualizar_vista_procesamiento()
        if self.nombre_alimento.get().strip():
            self.analizar_alimento()
        else:
            self.estado_texto.set("Escribe el nombre del alimento y pulsa «Analizar estado».")
            self.alerta_texto.set("En espera del nombre del alimento.")

    @staticmethod
    def _sin_acentos(texto):
        base = unicodedata.normalize("NFD", str(texto))
        return "".join(c for c in base if unicodedata.category(c) != "Mn").casefold()

    def normalizar_nombre_alimento(self, texto):
        """Limpia el nombre escrito y lo une con uno existente si solo difiere en acentos/mayúsculas."""
        nombre = " ".join(str(texto).split())
        if not nombre:
            return ""
        clave = self._sin_acentos(nombre)
        for existente in self.opciones_alimentos:
            if self._sin_acentos(existente) == clave:
                return existente
        return nombre[0].upper() + nombre[1:].lower()

    def limpiar_interfaz(self):
        self.ruta_imagen = None
        self.imagen_tk = None
        self.nombre_alimento.set("")
        self.panel_imagen.config(image="", text="Selecciona una fotografía del alimento")
        self.imagenes_procesamiento_tk.clear()

        for panel in self.paneles_procesamiento.values():
            panel.config(image="", text="Selecciona una imagen para visualizar")

        self.dimension_var.set("--")
        self.media_r_var.set("--")
        self.media_g_var.set("--")
        self.media_b_var.set("--")
        self.media_gris_var.set("--")

        self.limpiar_resultados()
        self.estado_texto.set("Pantalla limpia. Listo para una nueva imagen.")

    def limpiar_resultados(self):
        self.estado_actual = None
        self.diagnostico_actual = None
        self.feedback_registrado = False
        self.embedding_actual = None
        self.alimento_actual = None
        self.alimento_var.set("--")
        self.confianza_var.set("--")
        self.diagnostico_var.set("--")
        self.vida_util_var.set("--")
        self.alerta_texto.set("En espera de análisis.")
        self.banner_alerta.config(bg=COLORES["neutro_bg"])
        self.label_alerta.config(bg=COLORES["neutro_bg"], fg=COLORES["texto_secundario"])
        self.mensaje_texto.set("")
        self.boton_correcto.config(state="disabled")
        self.boton_corregir.config(state="disabled")
        self.correccion_frame.pack_forget()

        self.patron_var.set("Sube una imagen para ver el patrón.")
        self.tono_var.set("--")
        self.manchas_var.set("--")
        self.textura_var.set("--")

    def mostrar_imagen(self):
        imagen = Image.open(self.ruta_imagen).convert("RGB")
        imagen = ImageOps.pad(imagen, (370, 210), method=Image.Resampling.LANCZOS, color=COLORES["neutro_bg"])
        self.imagen_tk = ImageTk.PhotoImage(imagen)
        self.panel_imagen.config(image=self.imagen_tk, text="")

    def actualizar_vida_util(self, alimento, diagnostico=None):
        """
        La vida útil depende SOLO del nombre escrito por el usuario.
        El estado (foto) no cambia los días: solo ajusta el mensaje de alerta.
        """
        vida_min, vida_max, conocido = obtener_rango_vida_util(alimento)
        estimacion = estimar_vida_util(
            tipo_alimento=alimento, dias_almacenado=0,
            vida_util_min=vida_min, vida_util_max=vida_max,
            estado_visual="Buen estado", almacenamiento="Refrigerado"
        )
        sufijo = "referencia" if conocido else "rango genérico"
        if diagnostico == "Mal estado":
            # Alimento en mal estado: ya no es consumible, no tiene vida útil.
            self.vida_util_var.set("0 días (no consumible)")
        else:
            self.vida_util_var.set(f"{estimacion['dias_restantes_min']} a {estimacion['dias_restantes_max']} días ({sufijo})")

        nivel = estimacion["nivel_alerta"]
        alerta = estimacion["alerta"]
        if diagnostico == "Mal estado":
            nivel = "URGENTE"
            alerta = "Descartar: se detectaron señales visuales de deterioro."
        elif diagnostico not in ("Buen estado", "Mal estado"):
            nivel = "SIN ESTADO"
            alerta = f"Vida útil según el nombre. Aún no hay ejemplos de {alimento}: indica su estado real para que la IA aprenda."
        if not conocido:
            alerta += " (Alimento sin referencia propia: se usa un rango genérico.)"
        self.alerta_texto.set(f"{nivel} · {alerta}")

        bg, fg = COLORES["exito_bg"], COLORES["exito_fg"]
        if nivel == "URGENTE": bg, fg = COLORES["peligro_bg"], COLORES["peligro_fg"]
        elif nivel == "PRECAUCIÓN": bg, fg = COLORES["alerta_bg"], COLORES["alerta_fg"]
        elif nivel == "SIN ESTADO": bg, fg = COLORES["neutro_bg"], COLORES["texto_secundario"]

        self.banner_alerta.config(bg=bg)
        self.label_alerta.config(bg=bg, fg=fg)

    def analizar_alimento(self):
        if not self.ruta_imagen:
            messagebox.showinfo("Falta la imagen", "Primero carga una fotografía del alimento.")
            return
        alimento = self.normalizar_nombre_alimento(self.nombre_alimento.get())
        if not alimento:
            messagebox.showwarning("Falta el nombre", "Escribe el nombre de la fruta o verdura antes de analizar.")
            self.entrada_alimento.focus_set()
            return
        if self.reconocedor is None:
            messagebox.showwarning("Modelo no listo", "Espera a que el extractor visual termine de cargar.")
            return

        try:
            self.limpiar_resultados()
            self.alerta_texto.set("Analizando...")
            self.estado_texto.set("Procesando imagen...")
            self.ventana.update_idletasks()

            if alimento not in self.opciones_alimentos:
                self.opciones_alimentos.append(alimento)
                self.entrada_alimento["values"] = self.opciones_alimentos
            self.nombre_alimento.set(alimento)
            self.alimento_actual = alimento

            # Visión por computadora: patrón visual (OpenCV) + embedding (MobileNetV3).
            caracteristicas = analizar_imagen(str(self.ruta_imagen))
            self.embedding_actual = self.reconocedor.extraer_caracteristicas(str(self.ruta_imagen))

            # Orden de decisión:
            # 1) memoria visual de ESTE alimento, 2) Q-Learning de este alimento,
            # 3) lo aprendido de OTROS alimentos (imágenes parecidas y patrón visual).
            pred_visual = self.gestor_entrenamiento.visual.predecir(alimento, self.embedding_actual)
            estado, diagnostico, _ = self.agente.predecir(caracteristicas, alimento)
            valores_q = self.agente.obtener_valores(caracteristicas, alimento)

            hay_q = self.agente.hay_decision(valores_q)
            sin_datos = False

            # Decisión combinada: la memoria visual y el Q-Learning votan con peso
            # y el Q-Learning puede cambiar el diagnóstico final.
            decision = combinar_decision(pred_visual, valores_q, hay_q)

            if decision is not None:
                diagnostico, confianza, fuente = decision
                estado = caracteristicas
                etiquetas = {
                    "visual+q": "Memoria visual + Q-Learning",
                    "visual": "Memoria visual",
                    "q": "Q-Learning de este alimento",
                }
                self.confianza_var.set(f"{etiquetas[fuente]} · {confianza * 100:.1f}%")
            else:
                estado = caracteristicas
                pred_general = self.gestor_entrenamiento.visual.predecir_general(self.embedding_actual)
                if pred_general.get("estado") in ("Buen estado", "Mal estado"):
                    diagnostico = pred_general["estado"]
                    otros = ", ".join(pred_general["alimentos"][:3])
                    self.confianza_var.set(f"Parecido a: {otros} · {pred_general['confianza'] * 100:.1f}%")
                else:
                    valores_gen, n_alimentos = self.agente.obtener_valores_generales(caracteristicas)
                    if self.agente.hay_decision(valores_gen):
                        diagnostico = max(valores_gen, key=valores_gen.get)
                        self.confianza_var.set(f"Patrón aprendido de {n_alimentos} alimento(s)")
                    else:
                        diagnostico = "Sin datos suficientes"
                        sin_datos = True
                        self.confianza_var.set("Sin ejemplos previos")

            self.estado_actual = estado
            self.diagnostico_actual = diagnostico

            self.alimento_var.set(alimento)
            self.diagnostico_var.set(diagnostico)
            self.patron_var.set(estado)

            if "color_muy_oscuro" in estado: tono = "Muy oscuro"
            elif "color_apagado" in estado: tono = "Apagado"
            elif "color_brillante" in estado: tono = "Brillante"
            else: tono = "Desconocido"

            if "muchas_manchas" in estado: manchas = "Alto porcentaje de manchas"
            elif "algunas_manchas" in estado: manchas = "Ligeras manchas detectadas"
            elif "sin_manchas" in estado: manchas = "Sin manchas (Limpio)"
            else: manchas = "Desconocido"

            if "textura_irregular" in estado: textura = "Irregular o con arrugas"
            elif "textura_lisa" in estado: textura = "Superficie lisa"
            else: textura = "Desconocida"

            self.tono_var.set(tono)
            self.manchas_var.set(manchas)
            self.textura_var.set(textura)

            if sin_datos:
                # Sin ejemplos previos: no se inventa un diagnóstico, se pide el estado real.
                self.actualizar_vida_util(alimento, None)
                self.estado_texto.set("La IA no tiene datos de este alimento · elige el estado real.")
                self.mostrar_correccion()
            else:
                self.actualizar_vida_util(alimento, diagnostico)
                self.estado_texto.set("Análisis completado. ¿El estado es correcto?")
                self.boton_correcto.config(state="normal")
                self.boton_corregir.config(state="normal")

        except Exception as error:
            messagebox.showerror("Error", str(error))

    def guardar_imagen_aprendizaje(self, alimento, etiqueta, ruta_origen):
        """Copia la imagen confirmada a datos/aprendizaje y evita duplicados por hash."""
        estados = {"Buen estado": "buen_estado", "Mal estado": "mal_estado"}
        if etiqueta not in estados:
            raise ValueError("Etiqueta de aprendizaje inválida.")
        nombre_alimento = re.sub(r"[^a-zA-Z0-9áéíóúñÁÉÍÓÚÑ_-]+", "_", str(alimento).strip().lower()).strip("_")
        carpeta = PROYECTO / "datos" / "aprendizaje" / nombre_alimento / estados[etiqueta]
        carpeta.mkdir(parents=True, exist_ok=True)
        origen = Path(ruta_origen)
        digest = hashlib.sha256(origen.read_bytes()).hexdigest()
        destino = carpeta / f"{digest[:20]}{origen.suffix.lower()}"
        if not destino.exists():
            shutil.copy2(origen, destino)
        return str(destino)

    def confirmar_diagnostico(self):
        if self.feedback_registrado: return
        try:
            if not self.ruta_imagen or not self.reconocedor:
                raise RuntimeError("No hay imagen/modelo disponible para guardar aprendizaje visual.")
            embedding = self.embedding_actual or self.reconocedor.extraer_caracteristicas(str(self.ruta_imagen))
            alimento = self.alimento_actual
            imagen_aprendizaje = self.guardar_imagen_aprendizaje(alimento, self.diagnostico_actual, self.ruta_imagen)
            self.gestor_entrenamiento.registrar_confirmacion(
                alimento, self.diagnostico_actual, embedding, imagen=imagen_aprendizaje,
                estado_visual=self.estado_actual, prediccion=self.diagnostico_actual
            )
            self.estadisticas.registrar(alimento, correcto=True)
            self.actualizar_vista_entrenamiento()
            self.finalizar_feedback("✓ Confirmación guardada en memoria visual y SQLite.")
        except Exception as error:
            messagebox.showerror("No se pudo guardar", str(error))

    def mostrar_correccion(self):
        if self.feedback_registrado: return
        # Si la IA diagnosticó, se propone el estado contrario; si no tenía datos, se deja vacío.
        if self.diagnostico_actual == "Mal estado":
            sugerido = "Buen estado"
        elif self.diagnostico_actual == "Buen estado":
            sugerido = "Mal estado"
        else:
            sugerido = ""
        self.estado_seleccionado.set(sugerido)
        self.correccion_frame.pack(fill="x", pady=(4, 0))

    def guardar_correccion(self):
        if self.feedback_registrado: return
        estado_real = self.estado_seleccionado.get().strip()
        alimento = self.alimento_actual
        tenia_prediccion = self.diagnostico_actual in ("Buen estado", "Mal estado")

        if not alimento or not estado_real:
            messagebox.showwarning("Atención", "Selecciona el estado real del alimento.")
            return
        if tenia_prediccion and estado_real == self.diagnostico_actual:
            messagebox.showinfo("Sin cambios", "Elegiste el mismo estado que diagnosticó la IA. Usa «Estado correcto» para confirmarlo.")
            return

        # Registra el aprendizaje: experiencia Q, valor Q y memoria visual en SQLite.
        try:
            if not self.ruta_imagen or not self.reconocedor:
                raise RuntimeError("No hay imagen/modelo disponible para guardar aprendizaje visual.")
            embedding = self.embedding_actual or self.reconocedor.extraer_caracteristicas(str(self.ruta_imagen))
            imagen_aprendizaje = self.guardar_imagen_aprendizaje(alimento, estado_real, self.ruta_imagen)
            self.gestor_entrenamiento.registrar_confirmacion(
                alimento, estado_real, embedding, imagen=imagen_aprendizaje,
                estado_visual=self.estado_actual,
                prediccion=self.diagnostico_actual if tenia_prediccion else None
            )
        except Exception as error:
            messagebox.showerror("No se pudo guardar", str(error))
            return

        if tenia_prediccion:
            self.estadisticas.registrar(alimento, correcto=False)
        self.actualizar_vista_entrenamiento()
        self.diagnostico_var.set(estado_real)
        self.actualizar_vida_util(alimento, estado_real)

        if tenia_prediccion:
            self.finalizar_feedback(f"✕ IA corregida: '{alimento}' aprendió el estado '{estado_real}'.")
        else:
            self.finalizar_feedback(f"✓ Primer ejemplo guardado: '{alimento}' como '{estado_real}'.")

    def finalizar_feedback(self, mensaje):
        self.feedback_registrado = True
        self.boton_correcto.config(state="disabled")
        self.boton_corregir.config(state="disabled")
        self.correccion_frame.pack_forget()
        self.mensaje_texto.set(mensaje)

if __name__ == "__main__":
    ventana = tk.Tk()
    aplicacion = AplicacionAlimentos(ventana)
    ventana.mainloop()