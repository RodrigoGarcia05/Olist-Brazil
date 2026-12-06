"""
shared.py - datos y utilidades compartidas por app.py

Se importa una sola vez por proceso, así los datos no se recargan en cada sesión.
"""
from pathlib import Path
import json
import os

import httpx
import pandas as pd

BASE = Path(__file__).resolve().parent
PROC = BASE / "datos" / "procesados"

# ------------------------------------------------------------------
# Datos procesados (generados por los scripts 01-03)
# ------------------------------------------------------------------
PED = pd.read_csv(PROC / "pedidos.csv.gz", parse_dates=["fecha_compra", "fecha"])
ART = pd.read_csv(PROC / "articulos.csv.gz", parse_dates=["fecha"])
CLI = pd.read_csv(PROC / "clientes_segmentos.csv.gz")
SEG = pd.read_csv(PROC / "segmentos_resumen.csv")
PROB = pd.read_csv(PROC / "problemas_satisfaccion.csv")
IMP = pd.read_csv(PROC / "rf_importancias.csv")
CODO = pd.read_csv(PROC / "kmeans_codo.csv")
COORD = pd.read_csv(PROC / "coordenadas_estados.csv", index_col=0)
RF = json.loads((PROC / "rf_metricas.json").read_text(encoding="utf-8"))
RES = json.loads((PROC / "resumen_eda.json").read_text(encoding="utf-8"))
CONTEXTO = (PROC / "contexto_chatbot.md").read_text(encoding="utf-8")
RESPUESTAS = json.loads((PROC / "respuestas_predefinidas.json").read_text(encoding="utf-8"))

REGION_DE = PED.drop_duplicates("estado_cliente").set_index("estado_cliente").region_cliente.to_dict()
NOMBRE_DE = PED.drop_duplicates("estado_cliente").set_index("estado_cliente").nombre_estado.to_dict()
ART["region_cliente"] = ART.estado_cliente.map(REGION_DE)
CLI["region"] = CLI.estado.map(REGION_DE)

ESTADOS = sorted(PED.estado_cliente.dropna().unique())
REGIONES = sorted(PED.region_cliente.dropna().unique())
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]

# ------------------------------------------------------------------
# Paleta (orden fijo; el color sigue a la entidad, no al ranking)
# ------------------------------------------------------------------
AZUL, NARANJA, AQUA, AMARILLO = "#257de0", "#f47230", "#00b894", "#f2a600"
ROJO, GRIS = "#ec4647", "#9c9c9c"
COLOR_SEGMENTO = {
    "Clientes frecuentes": AZUL,
    "Alto valor (compra única)": NARANJA,
    "Recientes de bajo gasto": AQUA,
    "Inactivos (compra antigua)": AMARILLO,
}
COLOR_ENTREGA = {"A tiempo": AZUL, "Con retraso": ROJO}


def moneda(x, millones=False):
    if millones:
        return f"R$ {x / 1e6:,.2f} M"
    return f"R$ {x:,.0f}"


def estilo(fig, alto=360):
    """Estilo común de las gráficas plotly."""
    fig.update_layout(template="plotly_white", height=alto, margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(family="Inter, Segoe UI, Arial", size=12, color="#191919"),
                      hoverlabel=dict(bgcolor="white"), legend_title_text="")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eeeeee")
    return fig


# ------------------------------------------------------------------
# Chatbot: Qwen3.5:4b vía Ollama (local)
# ------------------------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODELO = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

PREGUNTAS = list(RESPUESTAS.keys())

SISTEMA = f"""Eres "Analista Olist", un analista comercial experto que responde en español.
Tu ÚNICA fuente de información es la BASE DE CONOCIMIENTO de abajo, con cifras verificadas
del conjunto de datos público de Olist (comercio electrónico de Brasil, 2016-2018).

REGLAS:
1. Responde solo preguntas sobre esta base de datos: ventas, productos, categorías, clientes,
   vendedores, pagos, entregas, retrasos, reseñas, satisfacción, estados de Brasil y los modelos
   K-Means y Random Forest.
2. Si la pregunta no trata sobre esta base de datos (otros temas, otras empresas, programación,
   cultura general, opiniones personales, etc.), responde exactamente:
   "Solo puedo responder preguntas sobre la base de datos de Olist (ventas, productos, clientes,
   entregas y satisfacción). ¿Qué te gustaría saber de ella?"
3. Usa ÚNICAMENTE los números de la base de conocimiento. Nunca inventes cifras. Si el dato no
   está, dilo y sugiere la página del dashboard donde explorarlo (Ventas, Productos, Clientes,
   Entregas o Satisfacción).
4. Sé breve y directo: 1 frase con la respuesta principal y luego 2-4 viñetas con el detalle
   y, cuando aplique, una recomendación de negocio. Moneda en R$.

=== BASE DE CONOCIMIENTO ===
{CONTEXTO}
=== FIN DE LA BASE DE CONOCIMIENTO ==="""

BIENVENIDA = (
    "¡Hola! Soy **Analista Olist**, tu analista comercial. Respondo **solo** preguntas sobre esta base de datos "
    "de comercio electrónico de Brasil (2016-2018).\n\n"
    "Elige una **pregunta rápida** a la izquierda o escribe la tuya, por ejemplo: "
    "*¿Qué estados tienen más retrasos?* o *¿Qué categoría vende más unidades?*"
)


def estado_ollama():
    """Devuelve (conectado, modelo_disponible, mensaje)."""
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=1.5)
        nombres = [m.get("name", "") for m in r.json().get("models", [])]
        if any(n == MODELO or n.startswith(MODELO + ":") for n in nombres):
            return True, True, f"Ollama activo · modelo {MODELO} listo"
        return True, False, f"Ollama activo, pero falta el modelo. Ejecuta: ollama pull {MODELO}"
    except Exception:
        return False, False, "Ollama no está activo: se mostrarán respuestas precalculadas"


def _respaldo(pregunta, motivo):
    if pregunta in RESPUESTAS:
        return (RESPUESTAS[pregunta] +
                f"\n\n_Respuesta precalculada ({motivo}). Para conversar libremente inicia Ollama "
                f"con `ollama serve` y descarga el modelo con `ollama pull {MODELO}`._")
    return (f"No pude conectarme al modelo **{MODELO}** ({motivo}).\n\n"
            f"1. Abre una terminal y ejecuta `ollama serve`\n"
            f"2. Descarga el modelo: `ollama pull {MODELO}`\n"
            f"3. Vuelve a preguntar.\n\n"
            "Mientras tanto, las **preguntas rápidas** sí tienen respuesta precalculada.")


def _sin_razonamiento(trozo, pensando):
    """Quita el razonamiento <think>...</think> si el modelo lo incluye en el texto."""
    salida = ""
    while trozo:
        if pensando:
            if "</think>" in trozo:
                trozo, pensando = trozo.split("</think>", 1)[1], False
            else:
                trozo = ""
        elif "<think>" in trozo:
            antes, trozo = trozo.split("<think>", 1)
            salida, pensando = salida + antes, True
        else:
            salida, trozo = salida + trozo, ""
    return salida, pensando


async def responder_stream(historial, pregunta):
    """Genera la respuesta del modelo en fragmentos (streaming)."""
    mensajes = [{"role": "system", "content": SISTEMA}] + historial[-6:]
    cuerpo = {"model": MODELO, "messages": mensajes, "stream": True, "think": False,
              "options": {"temperature": 0.2, "num_ctx": 8192}}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=3.0)) as cliente:
            for intento in range(2):
                async with cliente.stream("POST", f"{OLLAMA_URL}/api/chat", json=cuerpo) as r:
                    if r.status_code == 400 and intento == 0:      # versión de Ollama sin "think"
                        cuerpo.pop("think", None)
                        continue
                    if r.status_code == 404:
                        yield _respaldo(pregunta, f"el modelo {MODELO} no está descargado")
                        return
                    r.raise_for_status()
                    pensando = False
                    async for linea in r.aiter_lines():
                        if not linea:
                            continue
                        dato = json.loads(linea)
                        trozo = dato.get("message", {}).get("content", "")
                        trozo, pensando = _sin_razonamiento(trozo, pensando)
                        if trozo:
                            yield trozo
                        if dato.get("done"):
                            return
                    return
    except (httpx.ConnectError, httpx.ConnectTimeout):
        yield _respaldo(pregunta, "Ollama no está activo")
    except Exception as e:  # cualquier otro error de red o del modelo
        yield _respaldo(pregunta, f"error: {e}")
