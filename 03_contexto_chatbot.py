"""
03_contexto_chatbot.py
--------------------------------------------------------------------
Genera la "memoria" del Analista Comercial (chatbot Qwen3.5:4b).

El modelo NO se conecta a la base completa: recibe un resumen verificado con
las cifras clave de Olist (calculadas aquí con pandas). Así responde rápido,
no inventa números y se limita a esta base de datos.

Salida : datos/procesados/contexto_chatbot.md
         datos/procesados/respuestas_predefinidas.json  (respaldo si Ollama no está activo)

Ejecutar:  python 03_contexto_chatbot.py
"""
from pathlib import Path
import json

import pandas as pd

BASE = Path(__file__).resolve().parent
PROC = BASE / "datos" / "procesados"

ped = pd.read_csv(PROC / "pedidos.csv.gz", parse_dates=["fecha_compra", "fecha"])
art = pd.read_csv(PROC / "articulos.csv.gz")
cli = pd.read_csv(PROC / "clientes_segmentos.csv.gz")
seg = pd.read_csv(PROC / "segmentos_resumen.csv")
prob = pd.read_csv(PROC / "problemas_satisfaccion.csv")
imp = pd.read_csv(PROC / "rf_importancias.csv")
rfm = json.loads((PROC / "rf_metricas.json").read_text(encoding="utf-8"))
res = json.loads((PROC / "resumen_eda.json").read_text(encoding="utf-8"))

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]


def rs(x):  # formato moneda
    return f"R$ {x:,.0f}"


def nombre_mes(m):  # '2017-11' -> 'noviembre 2017'
    a, n = m.split("-")
    return f"{MESES[int(n) - 1]} {a}"


def md(df):
    """Tabla markdown sin depender de 'tabulate'."""
    cols = list(df.columns)
    filas = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        filas.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(filas)


v = ped[ped.valido]
av = art[art.valido]
ent = ped[ped.retraso.notna()]

# ---------------- Ventas en el tiempo ----------------
mens = v.groupby("mes").agg(pedidos=("pedido_id", "count"), ingresos=("ingreso_total", "sum"))
mens = mens[(mens.pedidos >= 100) & (mens.index >= "2017-01")]  # meses completos: ene-2017 a ago-2018
mens["crec_vs_mes_ant_%"] = (mens.ingresos.pct_change() * 100).round(1).map(lambda x: "-" if pd.isna(x) else f"{x:+.1f}")
top_mes = mens.ingresos.idxmax()
mens_t = mens.reset_index()
mens_t["mes"] = mens_t.mes.map(nombre_mes)
mens_t["ingresos"] = mens_t.ingresos.map(rs)

ene_ago = v[v.mes_num <= 8].groupby("anio").ingreso_total.sum()
crec_anual = 100 * (ene_ago.get(2018, 0) / ene_ago.get(2017, 1) - 1)

por_dia = v.groupby("fecha").pedido_id.count()
pico_dia, pico_n = por_dia.idxmax(), int(por_dia.max())
m18 = mens.loc[[m for m in mens.index if m.startswith("2018")], "ingresos"]
dias = v.groupby("dia_semana").pedido_id.count().sort_values(ascending=False)
horas = v.groupby("hora").pedido_id.count()
franja = {"Madrugada (0-5h)": horas.loc[0:5].sum(), "Mañana (6-11h)": horas.loc[6:11].sum(),
          "Tarde (12-17h)": horas.loc[12:17].sum(), "Noche (18-23h)": horas.loc[18:23].sum()}
total_h = sum(franja.values())

# ---------------- Productos ----------------
cat = av.groupby("categoria").agg(unidades=("producto_id", "count"), ingresos=("precio", "sum"),
                                  precio_prom=("precio", "mean"))
cat["pct_ingresos"] = (100 * cat.ingresos / cat.ingresos.sum()).round(1)
top_cat = cat.sort_values("ingresos", ascending=False).head(15).reset_index()
top_cat_t = top_cat.assign(ingresos=top_cat.ingresos.map(rs), precio_prom=top_cat.precio_prom.map(rs))
top_uni = cat.sort_values("unidades", ascending=False).head(10).reset_index()[["categoria", "unidades"]]

# ---------------- Entregas / retrasos ----------------
ret_cat = ent.groupby("categoria_principal").agg(pedidos=("pedido_id", "count"), retrasados=("retraso", "sum"),
                                                 pct_retraso=("retraso", "mean"),
                                                 calif=("calificacion", "mean"))
ret_cat = ret_cat[ret_cat.pedidos >= 300]
ret_cat["pct_retraso"] = (100 * ret_cat.pct_retraso).round(1)
ret_cat["retrasados"] = ret_cat.retrasados.astype(int)
ret_cat["calif"] = ret_cat.calif.round(2)
ret_pct = ret_cat.sort_values("pct_retraso", ascending=False).head(10).reset_index().rename(
    columns={"categoria_principal": "categoria", "calif": "calificacion_prom"})
ret_abs = ret_cat.sort_values("retrasados", ascending=False).head(8).reset_index().rename(
    columns={"categoria_principal": "categoria"})[["categoria", "retrasados", "pct_retraso"]]

ret_est = ent.groupby(["estado_cliente", "nombre_estado"]).agg(pedidos=("pedido_id", "count"),
                                                              pct_retraso=("retraso", "mean"),
                                                              dias_entrega=("dias_entrega", "mean"))
ret_est = ret_est[ret_est.pedidos >= 200]
ret_est["pct_retraso"] = (100 * ret_est.pct_retraso).round(1)
ret_est["dias_entrega"] = ret_est.dias_entrega.round(1)
ret_est_t = ret_est.sort_values("pct_retraso", ascending=False).head(8).reset_index()
mejor_est = ret_est.sort_values("pct_retraso").head(3).reset_index()

ret_mes = ent.groupby("mes").agg(pedidos=("pedido_id", "count"), pct_retraso=("retraso", "mean"))
ret_mes = ret_mes[ret_mes.pedidos >= 100]
ret_mes["pct_retraso"] = (100 * ret_mes.pct_retraso).round(1)
peores_meses = ret_mes.sort_values("pct_retraso", ascending=False).head(4)

calif_a_tiempo = ent[ent.retraso == 0].calificacion.mean()
calif_tarde = ent[ent.retraso == 1].calificacion.mean()
dias_prom = ent.dias_entrega.mean()
dias_prom_prometidos = ent.dias_prometidos.mean()
pct_antes = 100 * (ent.dias_vs_estimado < 0).mean()
dias_retraso_prom = ent[ent.retraso == 1].dias_vs_estimado.mean()

# ---------------- Clientes ----------------
cli["tipo"] = cli.frecuencia.map(lambda f: "Recurrente (2+ pedidos)" if f >= 2 else "Compra única")
comp = cli.groupby("tipo").agg(clientes=("cliente_id", "count"), pedidos_prom=("frecuencia", "mean"),
                               gasto_total_prom=("monto_total", "mean"), ticket_prom=("ticket_promedio", "mean"),
                               calificacion=("calificacion_prom", "mean"), cuotas=("cuotas_prom", "mean"),
                               tasa_retraso=("tasa_retraso", "mean"))
comp["pct_clientes"] = (100 * comp.clientes / comp.clientes.sum()).round(2)
comp["tasa_retraso"] = (100 * comp.tasa_retraso).round(1)
comp = comp.round(2).reset_index()
rec = cli[cli.frecuencia >= 2]
rec_est = (rec.estado.value_counts(normalize=True).head(5) * 100).round(1)
rec_cat = (rec.categoria_favorita.value_counts(normalize=True).head(5) * 100).round(1)
rec_pago = (rec.pago_principal.value_counts(normalize=True).head(3) * 100).round(1)
rec_reg = (rec.region.value_counts(normalize=True) * 100).round(1)
max_ped = int(cli.frecuencia.max())
pct_rec = 100 * len(rec) / len(cli)

est = v.groupby(["estado_cliente", "nombre_estado"]).agg(pedidos=("pedido_id", "count"),
                                                        ingresos=("ingreso_total", "sum"),
                                                        ticket=("ingreso_total", "mean"))
est["pct_pedidos"] = (100 * est.pedidos / est.pedidos.sum()).round(1)
est_t = est.sort_values("ingresos", ascending=False).head(10).reset_index()
est_t = est_t.assign(ingresos=est_t.ingresos.map(rs), ticket=est_t.ticket.map(rs))
ciudades = v.ciudad_cliente.str.title().value_counts().head(5)

# ---------------- Satisfacción ----------------
dist = (ped.calificacion.value_counts(normalize=True).sort_index() * 100).round(1)
pct_neg = dist.loc[[1, 2]].sum()
cal_cat = ped[ped.calificacion.notna()].groupby("categoria_principal").agg(
    pedidos=("pedido_id", "count"), calificacion=("calificacion", "mean"))
cal_cat = cal_cat[cal_cat.pedidos >= 300].sort_values("calificacion").head(8).round(2).reset_index().rename(
    columns={"categoria_principal": "categoria"})
cal_multi = ped.groupby(ped.n_vendedores > 1).calificacion.mean()
cal_estatus = ped.groupby("estatus").calificacion.mean().round(2)

# ---------------- Pagos y vendedores ----------------
pagos = (v.tipo_pago.value_counts(normalize=True) * 100).round(1)
cuotas_tc = v[v.tipo_pago == "Tarjeta de crédito"].cuotas.mean()
vend = art.groupby("estado_vendedor").vendedor_id.nunique().sort_values(ascending=False)
pct_vend_sp = 100 * vend.get("SP", 0) / vend.sum()

seg_t = seg[["segmento", "clientes", "pct_clientes", "recencia_prom_dias", "frecuencia_prom", "monto_prom",
             "ticket_prom", "pct_ingresos", "calificacion_prom", "categoria_top"]].round(1)

# =================================================================
# Documento de contexto
# =================================================================
ctx = f"""# BASE DE CONOCIMIENTO: Olist - comercio electrónico de Brasil (2016-2018)

## Descripción
Datos públicos de Olist (Kaggle): {res['pedidos']:,} pedidos realizados en marketplaces de Brasil entre
{res['periodo']}. Incluye pedidos, artículos, productos, pagos, clientes, vendedores, entregas y reseñas.
Moneda: reales brasileños (R$). Ingresos = precio de productos + flete de pedidos no cancelados ni "no disponibles".
Un pedido "con retraso" es uno entregado después de la fecha estimada que se prometió al cliente.
2016 (solo sep, oct y dic) y sep/oct-2018 tienen datos incompletos; las comparaciones mensuales usan ene-2017 a ago-2018.

## Indicadores generales
- Pedidos totales: {res['pedidos']:,} | pedidos válidos (no cancelados): {res['pedidos_validos']:,}
- Ingresos totales: {rs(res['ingresos_totales'])} | ticket promedio por pedido: R$ {res['ticket_promedio']:.2f}
- Clientes únicos: {res['clientes_unicos']:,} | vendedores: {res['vendedores']:,} | productos: {res['productos']:,} | categorías: {res['categorias']}
- Pedidos entregados con retraso: {res['pct_retraso']}% | tiempo promedio de entrega: {dias_prom:.1f} días (se prometían {dias_prom_prometidos:.1f} días en promedio)
- Calificación promedio de reseñas: {res['calificacion_prom']} de 5
- Crecimiento de ingresos ene-ago 2018 vs ene-ago 2017: {crec_anual:+.1f}%

## Ventas por mes (meses completos)
{md(mens_t)}
- Mes con MAYORES ventas: {nombre_mes(top_mes)} con {rs(mens.loc[top_mes, 'ingresos'])} y {mens.loc[top_mes, 'pedidos']:,} pedidos
  (coincide con Black Friday, 24-nov-2017). Día con más pedidos de todo el periodo: {pico_dia:%d/%m/%Y} ({pico_n:,} pedidos).
- Mes con menores ventas (de los completos): {nombre_mes(mens.ingresos.idxmin())}.
- Temporada: las ventas crecieron todo 2017, alcanzaron el pico en noviembre y se estabilizaron en un nivel alto
  (entre {rs(m18.min())} y {rs(m18.max())} al mes) de enero a agosto de 2018.
- Día de la semana con más pedidos: {dias.index[0]} ({dias.iloc[0]:,}); con menos: {dias.index[-1]} ({dias.iloc[-1]:,}).
  Lunes a miércoles concentran la mayor demanda; el fin de semana baja.
- Franja horaria: {', '.join(f'{k} {100*n/total_h:.1f}%' for k, n in franja.items())}. Hora pico: {horas.idxmax()}:00 h.

## Productos: top 15 categorías por ingresos
{md(top_cat_t)}
Top 10 categorías por unidades vendidas: {', '.join(f"{r.categoria} ({r.unidades:,})" for r in top_uni.itertuples())}.

## Entregas y retrasos
- {res['pct_retraso']}% de los pedidos entregados llegó tarde; el {pct_antes:.1f}% llegó ANTES de la fecha estimada.
- Cuando hay retraso, llega en promedio {dias_retraso_prom:.1f} días después de lo prometido.
- Calificación promedio: {calif_a_tiempo:.2f} si llega a tiempo vs {calif_tarde:.2f} si llega tarde (el retraso es el factor que más baja la satisfacción).

Categorías con MAYOR % de retraso (mínimo 300 pedidos entregados):
{md(ret_pct)}

Categorías con más pedidos retrasados en número absoluto: {', '.join(f"{r.categoria} ({r.retrasados:,}; {r.pct_retraso}%)" for r in ret_abs.itertuples())}.

Estados con mayor % de retraso (mínimo 200 pedidos):
{md(ret_est_t)}
Estados con menor retraso: {', '.join(f"{r.nombre_estado} ({r.pct_retraso}%)" for r in mejor_est.itertuples())}.
Meses con más retrasos: {', '.join(f"{nombre_mes(m)} ({r.pct_retraso}%)" for m, r in peores_meses.iterrows())}
(coinciden con picos de demanda: Black Friday y el primer trimestre de 2018).

## Clientes
- {pct_rec:.1f}% de los clientes compró 2 o más veces (recurrentes); {100-pct_rec:.1f}% compró una sola vez. El cliente más frecuente hizo {max_ped} pedidos.
Comparación clientes recurrentes vs compra única:
{md(comp)}
Características de los clientes MÁS FRECUENTES (2+ pedidos):
- Estados: {', '.join(f'{k} {v}%' for k, v in rec_est.items())}
- Regiones: {', '.join(f'{k} {v}%' for k, v in rec_reg.items())}
- Categorías favoritas: {', '.join(f'{k} {v}%' for k, v in rec_cat.items())}
- Pago principal: {', '.join(f'{k} {v}%' for k, v in rec_pago.items())}
- Gastan más en total que un cliente de compra única, pero su ticket por pedido es menor; califican un poco mejor y sufren menos retrasos.

Segmentación K-Means (variables RFM: recencia, frecuencia y monto; k=4):
{md(seg_t)}

Estados con más ingresos:
{md(est_t)}
Ciudades con más pedidos: {', '.join(f'{c} ({n:,})' for c, n in ciudades.items())}.

## Satisfacción del cliente
- Distribución de calificaciones: {', '.join(f'{int(k)}★ {v}%' for k, v in dist.items())}. Reseñas negativas (1-2★): {pct_neg:.1f}%.
- Pedidos con varios vendedores califican {cal_multi.get(True, float('nan')):.2f} vs {cal_multi.get(False, float('nan')):.2f} con un solo vendedor (posiblemente porque llegan en varios paquetes y el cliente los percibe incompletos).
- Calificación por estatus: {', '.join(f'{k} {v}' for k, v in cal_estatus.items())}.
Principales problemas en reseñas negativas con comentario (un comentario puede tener varios temas):
{md(prob)}
Categorías con PEOR calificación (mínimo 300 pedidos):
{md(cal_cat)}

## Pagos y vendedores
- Métodos de pago (pedidos): {', '.join(f'{k} {v}%' for k, v in pagos.items())}.
- Con tarjeta de crédito se paga en promedio en {cuotas_tc:.1f} cuotas.
- {pct_vend_sp:.0f}% de los vendedores están en São Paulo (SP); la oferta está muy concentrada en el Sudeste,
  por eso los clientes del Norte y Nordeste esperan más y sufren más retrasos.

## Modelos de Machine Learning
- K-Means (RFM): ver tabla de segmentos. La silueta favorece k=4 entre 3 y 8 grupos.
- Random Forest para predecir retrasos: ROC-AUC {rfm['roc_auc']}, recall {rfm['recall']*100:.0f}%, precisión {rfm['precision']*100:.0f}%
  (umbral {rfm['umbral']}; {rfm['registros_prueba']:,} pedidos de prueba). Variables más importantes:
  {', '.join(f"{r.variable} ({r.importancia*100:.1f}%)" for r in imp.head(6).itertuples())}.
"""
(PROC / "contexto_chatbot.md").write_text(ctx, encoding="utf-8")

# =================================================================
# Respuestas predefinidas (respaldo sin Ollama)
# =================================================================
r1 = ret_pct.head(5)
respuestas = {
    "¿Cuál fue el mes con mayores ventas?": (
        f"**{nombre_mes(top_mes).capitalize()}** fue el mes con mayores ventas: {rs(mens.loc[top_mes, 'ingresos'])} "
        f"en {mens.loc[top_mes, 'pedidos']:,} pedidos, impulsado por **Black Friday** (24-nov-2017). "
        f"Le siguen {', '.join(nombre_mes(m) for m in mens.ingresos.sort_values(ascending=False).index[1:4])}. "
        f"En 2018 las ventas se mantuvieron altas: de enero a agosto crecieron {crec_anual:+.1f}% frente al mismo periodo de 2017."),
    "¿Qué categorías de productos tienen más retrasos?": (
        "Con al menos 300 pedidos entregados, las categorías con mayor porcentaje de retraso son: "
        + "; ".join(f"**{r.categoria}** ({r.pct_retraso}%)" for r in r1.itertuples())
        + f". El promedio general es {res['pct_retraso']}%. En número absoluto, más pedidos tardíos tienen "
        + ", ".join(f"{r.categoria} ({r.retrasados:,})" for r in ret_abs.head(3).itertuples())
        + ", porque son las que más venden."),
    "¿Qué características presentan los clientes más frecuentes?": (
        f"Solo el **{pct_rec:.1f}%** de los clientes compra 2 o más veces. Se concentran en "
        + ", ".join(f"{k} ({v}%)" for k, v in rec_est.head(3).items())
        + f"; prefieren {', '.join(rec_cat.head(3).index)} y pagan sobre todo con {rec_pago.index[0].lower()}. "
        f"Hacen en promedio {rec.frecuencia.mean():.1f} pedidos y gastan {rs(rec.monto_total.mean())} en total, "
        f"con un ticket por pedido menor ({rs(rec.ticket_promedio.mean())}) que el de compra única. "
        f"Califican mejor ({rec.calificacion_prom.mean():.2f}★) y sufren menos retrasos."),
    "¿Cuáles son los principales problemas de satisfacción?": (
        f"El {pct_neg:.1f}% de las reseñas es negativa (1-2★). En sus comentarios predominan: "
        + "; ".join(f"**{r.tema}** ({r.pct_resenas_negativas}%)" for r in prob.head(4).itertuples())
        + f". La logística es la causa principal: un pedido a tiempo promedia {calif_a_tiempo:.2f}★ y uno con retraso "
        f"solo {calif_tarde:.2f}★. También bajan la nota los pedidos con varios vendedores (llegan incompletos)."),
    "¿Qué estados generan más ingresos?": (
        "Los estados con más ingresos son "
        + ", ".join(f"**{r.nombre_estado}** ({r.ingresos}, {r.pct_pedidos}% de pedidos)" for r in est_t.head(4).itertuples())
        + ". El Sudeste domina tanto la demanda como la oferta de vendedores."),
    "¿Qué método de pago es el más usado?": (
        "Métodos de pago por pedido: " + ", ".join(f"**{k}** {v}%" for k, v in pagos.items())
        + f". Con tarjeta de crédito se paga en promedio en {cuotas_tc:.1f} cuotas."),
}
(PROC / "respuestas_predefinidas.json").write_text(json.dumps(respuestas, ensure_ascii=False, indent=2), encoding="utf-8")

print(ctx)
print(f"\nContexto: {len(ctx):,} caracteres (~{len(ctx)//4:,} tokens)")
for q, a in respuestas.items():
    print("\n", q, "\n ->", a)
