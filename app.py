# app.py - Dashboard de Inteligencia Comercial · Olist (Shiny Express)
#
# Ejecutar desde esta carpeta:
#     shiny run --reload --launch-browser app.py
#
# Nota: en Shiny Express no se usa docstring al inicio: cualquier texto suelto
# en el nivel superior se intenta mostrar como contenido de la página.
import inspect

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from shiny import reactive
from shiny.express import input, render, ui
from shinywidgets import render_plotly

from shared import (ART, AZUL, BIENVENIDA, CLI, CODO, COLOR_ENTREGA, COLOR_SEGMENTO, COORD, DIAS, ESTADOS,
                    GRIS, IMP, MESES, MODELO, NARANJA, NOMBRE_DE, PED, PREGUNTAS, PROB, REGIONES, RES, RF,
                    ROJO, SEG, AQUA, estado_ollama, estilo, moneda, responder_stream)

ui.page_opts(title="Olist · Inteligencia Comercial", window_title="Olist BI", fillable=False)

# =====================================================================
# Filtros globales
# =====================================================================
with ui.sidebar(open="desktop", width=270):
    ui.h6("Filtros")
    ui.input_checkbox_group("anios", "Año de compra", choices=["2016", "2017", "2018"],
                            selected=["2016", "2017", "2018"], inline=True)
    ui.input_select("region", "Región del cliente", choices=["Todas"] + REGIONES, selected="Todas")
    ui.input_select("estado", "Estado del cliente",
                    choices={"Todos": "Todos", **{e: f"{e} · {NOMBRE_DE[e]}" for e in ESTADOS}},
                    selected="Todos")
    ui.input_action_button("limpiar", "Quitar filtros", class_="btn-sm btn-outline-secondary")
    ui.hr()
    ui.markdown(
        "<small>Los filtros aplican a las gráficas de Ventas, Productos, Clientes, Entregas y "
        "Satisfacción. El **Analista IA** y las **Conclusiones** usan siempre toda la base.<br><br>"
        "Ingresos = productos + flete de pedidos no cancelados. Moneda: reales (R$).</small>")


@reactive.effect
@reactive.event(input.limpiar)
def _limpiar():
    ui.update_checkbox_group("anios", selected=["2016", "2017", "2018"])
    ui.update_select("region", selected="Todas")
    ui.update_select("estado", selected="Todos")


# =====================================================================
# Datos filtrados
# =====================================================================
def _filtrar(df, col_anio="anio", col_region="region_cliente", col_estado="estado_cliente"):
    if col_anio:
        df = df[df[col_anio].isin([int(a) for a in input.anios()])]
    if input.region() != "Todas":
        df = df[df[col_region] == input.region()]
    if input.estado() != "Todos":
        df = df[df[col_estado] == input.estado()]
    return df


@reactive.calc
def ped_f():
    return _filtrar(PED)


@reactive.calc
def ventas_f():  # pedidos válidos (no cancelados)
    return ped_f()[ped_f().valido]


@reactive.calc
def art_f():
    d = _filtrar(ART)
    return d[d.valido]


@reactive.calc
def ent_f():  # pedidos entregados (con dato de retraso)
    return ped_f()[ped_f().retraso.notna()]


@reactive.calc
def cli_f():
    return _filtrar(CLI, col_anio=None, col_region="region", col_estado="estado")


def _pct(x):
    return "—" if pd.isna(x) else f"{x:.1f}%"


# =====================================================================
# 1. RESUMEN GENERAL
# =====================================================================
with ui.nav_panel("Resumen General"):
    ui.head_content(ui.tags.style("""
        .bslib-value-box .value-box-value {font-size: 1.6rem;}
        .nota {color:#555; font-size:.92rem; line-height:1.45;}
        .btn-pregunta {text-align:left; white-space:normal; margin-bottom:.5rem; width:100%;}
        h4.seccion {margin-top:.6rem; font-weight:600;}
    """))
    ui.markdown(f"""
#### Sistema de Inteligencia Comercial · Olist (Brasil)
<div class="nota">
Olist es un marketplace que conecta pequeños vendedores con las grandes tiendas en línea de Brasil.
Esta base pública reúne <b>{RES['pedidos']:,} pedidos</b> del {RES['periodo']} con información de
productos, pagos, clientes, vendedores, entregas y reseñas. El objetivo del análisis es entender
<b>qué se vende, quién compra, cómo llegan los pedidos y qué tan satisfechos quedan los clientes</b>,
para encontrar oportunidades de crecimiento y de mejora logística.
</div>
""")

    with ui.layout_columns(col_widths=[2, 2, 2, 2, 2, 2]):
        with ui.value_box():
            "Ingresos"

            @render.text
            def kpi_ingresos():
                return moneda(ventas_f().ingreso_total.sum(), millones=True)

        with ui.value_box():
            "Pedidos"

            @render.text
            def kpi_pedidos():
                return f"{len(ventas_f()):,}"

        with ui.value_box():
            "Ticket promedio"

            @render.text
            def kpi_ticket():
                return f"R$ {ventas_f().ingreso_total.mean():,.2f}" if len(ventas_f()) else "—"

        with ui.value_box():
            "Clientes únicos"

            @render.text
            def kpi_clientes():
                return f"{ventas_f().cliente_id.nunique():,}"

        with ui.value_box():
            "Pedidos con retraso"

            @render.text
            def kpi_retraso():
                return _pct(100 * ent_f().retraso.mean())

        with ui.value_box():
            "Calificación"

            @render.text
            def kpi_calif():
                c = ped_f().calificacion.mean()
                return "—" if pd.isna(c) else f"{c:.2f} ★"

    with ui.layout_columns(col_widths=[7, 5]):
        with ui.card(full_screen=True):
            ui.card_header("Ingresos mensuales")

            @render_plotly
            def g_resumen_mensual():
                d = ventas_f().groupby("mes", as_index=False).ingreso_total.sum()
                fig = px.area(d, x="mes", y="ingreso_total", labels={"mes": "", "ingreso_total": "Ingresos (R$)"})
                fig.update_traces(line_color=AZUL, fillcolor="rgba(37,125,224,0.15)",
                                  hovertemplate="%{x}<br>R$ %{y:,.0f}<extra></extra>")
                if "2017-11" in set(d.mes):
                    fig.add_annotation(x="2017-11", y=d.set_index("mes").ingreso_total["2017-11"],
                                       text="Black Friday", showarrow=True, arrowhead=0, ay=-30)
                return estilo(fig)

        with ui.card(full_screen=True):
            ui.card_header("Ingresos por estado")

            @render_plotly
            def g_mapa():
                d = (ventas_f().groupby("estado_cliente").agg(ingresos=("ingreso_total", "sum"),
                                                              pedidos=("pedido_id", "count"))
                     .join(COORD).reset_index().dropna(subset=["lat"]))
                d["nombre"] = d.estado_cliente.map(NOMBRE_DE)
                fig = px.scatter_geo(d, lat="lat", lon="lng", size="ingresos", hover_name="nombre",
                                     hover_data={"ingresos": ":,.0f", "pedidos": ":,", "lat": False, "lng": False},
                                     size_max=45, color_discrete_sequence=[AZUL])
                fig.update_geos(fitbounds="locations", showcountries=True, countrycolor="#bbbbbb",
                                showland=True, landcolor="#f5f5f5", showocean=False)
                return estilo(fig)

    with ui.layout_columns(col_widths=[6, 6]):
        with ui.card(full_screen=True):
            ui.card_header("Top 10 categorías por ingresos")

            @render_plotly
            def g_resumen_cat():
                d = art_f().groupby("categoria", as_index=False).precio.sum().nlargest(10, "precio")
                fig = px.bar(d.sort_values("precio"), x="precio", y="categoria", orientation="h",
                             labels={"precio": "Ingresos por productos (R$)", "categoria": ""},
                             color_discrete_sequence=[AZUL])
                fig.update_traces(hovertemplate="%{y}<br>R$ %{x:,.0f}<extra></extra>")
                return estilo(fig)

        with ui.card(full_screen=True):
            ui.card_header("Estado de los pedidos")

            @render_plotly
            def g_estatus():
                d = ped_f().estatus.value_counts().reset_index()
                d.columns = ["estatus", "pedidos"]
                fig = px.bar(d, x="estatus", y="pedidos", labels={"estatus": "", "pedidos": "Pedidos"},
                             color_discrete_sequence=[AZUL], text_auto=",")
                return estilo(fig)

# =====================================================================
# 2. VENTAS
# =====================================================================
with ui.nav_panel("Ventas"):
    ui.markdown("""
#### Evolución y temporadas de demanda
<div class="nota">Las ventas crecieron de forma sostenida durante 2017, tocaron su máximo en
<b>noviembre de 2017 (Black Friday)</b> y se mantuvieron en un nivel alto durante 2018.
La demanda se concentra de <b>lunes a miércoles</b> y por la <b>tarde-noche</b>.
Nota: 2016 y sep/oct-2018 tienen pocos registros (inicio y corte de la base).</div>
""")
    with ui.layout_columns(col_widths=[6, 6]):
        with ui.card(full_screen=True):
            ui.card_header("Ingresos por mes")

            @render_plotly
            def g_ingresos_mes():
                d = ventas_f().groupby("mes", as_index=False).ingreso_total.sum()
                fig = px.bar(d, x="mes", y="ingreso_total", labels={"mes": "", "ingreso_total": "Ingresos (R$)"},
                             color_discrete_sequence=[AZUL])
                fig.update_traces(hovertemplate="%{x}<br>R$ %{y:,.0f}<extra></extra>")
                return estilo(fig)

        with ui.card(full_screen=True):
            ui.card_header("Pedidos por mes")

            @render_plotly
            def g_pedidos_mes():
                d = ventas_f().groupby("mes", as_index=False).pedido_id.count()
                fig = px.line(d, x="mes", y="pedido_id", markers=True, labels={"mes": "", "pedido_id": "Pedidos"})
                fig.update_traces(line_color=AZUL, line_width=2, marker_size=7)
                return estilo(fig)

    with ui.layout_columns(col_widths=[6, 6]):
        with ui.card(full_screen=True):
            ui.card_header("Estacionalidad: 2017 vs 2018 (ingresos por mes del año)")

            @render_plotly
            def g_estacionalidad():
                d = ventas_f()[ventas_f().anio.isin([2017, 2018]) & (ventas_f().mes < "2018-09")]
                d = d.groupby(["anio", "mes_num"], as_index=False).ingreso_total.sum()
                d["Mes"] = d.mes_num.map(lambda m: MESES[m - 1])
                d["Año"] = d.anio.astype(str)
                fig = px.line(d, x="Mes", y="ingreso_total", color="Año", markers=True,
                              category_orders={"Mes": MESES}, labels={"ingreso_total": "Ingresos (R$)", "Mes": ""},
                              color_discrete_map={"2017": NARANJA, "2018": AZUL})
                fig.update_traces(line_width=2, marker_size=7)
                return estilo(fig)

        with ui.card(full_screen=True):
            ui.card_header("Pedidos por día de la semana y hora")

            @render_plotly
            def g_heatmap():
                d = ventas_f().groupby(["dia_semana", "hora"]).pedido_id.count().unstack(fill_value=0)
                d = d.reindex(index=DIAS, columns=range(24), fill_value=0)
                fig = go.Figure(go.Heatmap(z=d.values, x=[f"{h}h" for h in d.columns], y=d.index,
                                           colorscale=[[0, "#eef4fc"], [1, AZUL]],
                                           hovertemplate="%{y} %{x}<br>%{z:,} pedidos<extra></extra>",
                                           colorbar=dict(title="Pedidos")))
                fig.update_yaxes(autorange="reversed")
                return estilo(fig)

    with ui.layout_columns(col_widths=[6, 6]):
        with ui.card(full_screen=True):
            ui.card_header("Métodos de pago")

            @render_plotly
            def g_pagos():
                d = ventas_f().tipo_pago.value_counts().reset_index()
                d.columns = ["tipo", "pedidos"]
                d["pct"] = 100 * d.pedidos / d.pedidos.sum()
                fig = px.bar(d.sort_values("pedidos"), x="pedidos", y="tipo", orientation="h",
                             text=d.sort_values("pedidos").pct.map(lambda x: f"{x:.1f}%"),
                             labels={"pedidos": "Pedidos", "tipo": ""}, color_discrete_sequence=[AZUL])
                return estilo(fig, 300)

        with ui.card(full_screen=True):
            ui.card_header("Pedidos por número de cuotas (tarjeta de crédito)")

            @render_plotly
            def g_cuotas():
                d = ventas_f()[ventas_f().tipo_pago == "Tarjeta de crédito"].cuotas.clip(upper=12)
                d = d.value_counts().sort_index().reset_index()
                d.columns = ["cuotas", "pedidos"]
                fig = px.bar(d, x="cuotas", y="pedidos", labels={"cuotas": "Cuotas (12 = 12 o más)", "pedidos": "Pedidos"},
                             color_discrete_sequence=[AZUL])
                fig.update_xaxes(dtick=1)
                return estilo(fig, 300)

# =====================================================================
# 3. PRODUCTOS
# =====================================================================
with ui.nav_panel("Productos"):
    ui.markdown("""
#### ¿Qué se vende y qué deja más dinero?
<div class="nota"><b>Belleza y salud</b> y <b>Relojes y regalos</b> generan más ingresos, mientras que
<b>Cama, mesa y baño</b> es la categoría con más unidades vendidas (precio promedio más bajo).
Las categorías de alto volumen son también las que acumulan más retrasos en número absoluto.</div>
""")
    ui.input_slider("top_n", "Número de categorías a mostrar", min=5, max=25, value=12, step=1)

    with ui.layout_columns(col_widths=[6, 6]):
        with ui.card(full_screen=True):
            ui.card_header("Categorías por ingresos")

            @render_plotly
            def g_cat_ingresos():
                d = art_f().groupby("categoria", as_index=False).precio.sum().nlargest(input.top_n(), "precio")
                fig = px.bar(d.sort_values("precio"), x="precio", y="categoria", orientation="h",
                             labels={"precio": "Ingresos por productos (R$)", "categoria": ""},
                             color_discrete_sequence=[AZUL])
                fig.update_traces(hovertemplate="%{y}<br>R$ %{x:,.0f}<extra></extra>")
                return estilo(fig, 30 * input.top_n() + 80)

        with ui.card(full_screen=True):
            ui.card_header("Categorías por unidades vendidas")

            @render_plotly
            def g_cat_unidades():
                d = art_f().categoria.value_counts().nlargest(input.top_n()).reset_index()
                d.columns = ["categoria", "unidades"]
                fig = px.bar(d.sort_values("unidades"), x="unidades", y="categoria", orientation="h",
                             labels={"unidades": "Unidades vendidas", "categoria": ""},
                             color_discrete_sequence=[NARANJA])
                return estilo(fig, 30 * input.top_n() + 80)

    with ui.card(full_screen=True):
        ui.card_header("Precio promedio vs unidades vendidas (tamaño = ingresos)")

        @render_plotly
        def g_cat_scatter():
            d = art_f().groupby("categoria").agg(unidades=("precio", "size"), precio_prom=("precio", "mean"),
                                                 ingresos=("precio", "sum")).reset_index()
            d = d[d.unidades >= 50]
            fig = px.scatter(d, x="unidades", y="precio_prom", size="ingresos", hover_name="categoria",
                             log_x=True, size_max=40, color_discrete_sequence=[AZUL],
                             labels={"unidades": "Unidades vendidas (escala log)", "precio_prom": "Precio promedio (R$)"})
            fig.update_traces(marker=dict(opacity=0.7, line=dict(width=1, color="white")))
            top = d.nlargest(6, "ingresos")
            for r in top.itertuples():
                fig.add_annotation(x=np.log10(r.unidades), y=r.precio_prom, text=r.categoria,
                                   showarrow=False, yshift=14, font=dict(size=10))
            return estilo(fig, 420)

    with ui.card(full_screen=True):
        ui.card_header("Tabla de categorías")

        @render.data_frame
        def t_categorias():
            a = art_f().groupby("categoria").agg(Unidades=("precio", "size"), Ingresos=("precio", "sum"),
                                                 Precio_promedio=("precio", "mean"), Flete_promedio=("flete", "mean"))
            e = ent_f().groupby("categoria_principal").agg(Retraso_pct=("retraso", "mean"),
                                                            Calificacion=("calificacion", "mean"))
            t = a.join(e).sort_values("Ingresos", ascending=False).reset_index()
            t["Retraso_pct"] = 100 * t.Retraso_pct
            t = t.round(2).rename(columns={"categoria": "Categoría", "Precio_promedio": "Precio prom. (R$)",
                                           "Flete_promedio": "Flete prom. (R$)", "Retraso_pct": "% retraso",
                                           "Calificacion": "Calificación", "Ingresos": "Ingresos (R$)"})
            return render.DataGrid(t, width="100%", height="420px", filters=True)

# =====================================================================
# 4. CLIENTES
# =====================================================================
with ui.nav_panel("Clientes"):
    ui.markdown(f"""
#### ¿Quiénes compran? Segmentación con K-Means (modelo RFM)
<div class="nota">Cada cliente se describe con tres variables: <b>Recencia</b> (días desde su última compra),
<b>Frecuencia</b> (número de pedidos) y <b>Monto</b> (gasto total). K-Means agrupa a los clientes en
4 segmentos. El hallazgo clave: <b>solo {100 * (CLI.frecuencia >= 2).mean():.1f}% de los clientes vuelve a comprar</b>,
por lo que la retención es la mayor oportunidad de negocio. (Los segmentos se calcularon con toda la base;
el filtro de año no aplica en esta página.)</div>
""")
    with ui.layout_columns(col_widths=[3, 3, 3, 3]):
        with ui.value_box():
            "Clientes"

            @render.text
            def kpi_cli_n():
                return f"{len(cli_f()):,}"

        with ui.value_box():
            "Clientes recurrentes"

            @render.text
            def kpi_cli_rec():
                return _pct(100 * (cli_f().frecuencia >= 2).mean())

        with ui.value_box():
            "Gasto promedio por cliente"

            @render.text
            def kpi_cli_gasto():
                return f"R$ {cli_f().monto_total.mean():,.2f}" if len(cli_f()) else "—"

        with ui.value_box():
            "Días desde la última compra"

            @render.text
            def kpi_cli_rec_dias():
                return f"{cli_f().recencia_dias.mean():,.0f}" if len(cli_f()) else "—"

    with ui.layout_columns(col_widths=[5, 7]):
        with ui.card(full_screen=True):
            ui.card_header("Clientes e ingresos por segmento")

            @render_plotly
            def g_segmentos():
                d = cli_f().groupby("segmento").agg(clientes=("cliente_id", "count"),
                                                    ingresos=("monto_total", "sum")).reset_index()
                d["% clientes"] = 100 * d.clientes / d.clientes.sum()
                d["% ingresos"] = 100 * d.ingresos / d.ingresos.sum()
                m = d.melt(id_vars="segmento", value_vars=["% clientes", "% ingresos"], var_name="Medida",
                           value_name="pct")
                fig = px.bar(m, x="pct", y="segmento", color="Medida", barmode="group", orientation="h",
                             text=m.pct.map(lambda x: f"{x:.0f}%"), labels={"pct": "%", "segmento": ""},
                             color_discrete_map={"% clientes": AZUL, "% ingresos": NARANJA})
                return estilo(fig, 380)

        with ui.card(full_screen=True):
            ui.card_header("Mapa de segmentos: recencia vs gasto (muestra de 4,000 clientes)")

            @render_plotly
            def g_rfm_scatter():
                d = cli_f()
                d = d.sample(min(4000, len(d)), random_state=1) if len(d) else d
                fig = px.scatter(d, x="recencia_dias", y="monto_total", color="segmento", log_y=True,
                                 color_discrete_map=COLOR_SEGMENTO, opacity=0.55,
                                 hover_data={"frecuencia": True, "estado": True},
                                 labels={"recencia_dias": "Recencia (días desde la última compra)",
                                         "monto_total": "Gasto total (R$, escala log)"})
                fig.update_traces(marker_size=6)
                return estilo(fig, 380)

    with ui.card(full_screen=True):
        ui.card_header("Perfil de cada segmento")

        @render.data_frame
        def t_segmentos():
            t = SEG[["segmento", "clientes", "pct_clientes", "recencia_prom_dias", "frecuencia_prom",
                     "monto_prom", "ticket_prom", "pct_ingresos", "calificacion_prom", "tasa_retraso",
                     "categoria_top", "pago_principal"]].copy()
            t.columns = ["Segmento", "Clientes", "% clientes", "Recencia (días)", "Pedidos prom.", "Gasto prom. (R$)",
                         "Ticket prom. (R$)", "% ingresos", "Calificación", "% retraso", "Categoría favorita",
                         "Pago principal"]
            return render.DataGrid(t, width="100%")

    ui.markdown("""
<div class="nota"><b>Cómo leer los segmentos:</b>
<b>Alto valor (compra única)</b> genera más de la mitad de los ingresos con un solo pedido caro: es el grupo
al que conviene invitar a una segunda compra. <b>Clientes frecuentes</b> son pocos pero leales (más de 2 pedidos
en promedio). <b>Recientes de bajo gasto</b> compraron hace poco con tickets pequeños: candidatos a venta cruzada.
<b>Inactivos</b> llevan más de un año sin comprar: campañas de reactivación.</div>
""")

    with ui.layout_columns(col_widths=[6, 6]):
        with ui.card(full_screen=True):
            ui.card_header("Clientes por estado")

            @render_plotly
            def g_cli_estado():
                d = cli_f().estado.value_counts().nlargest(15).reset_index()
                d.columns = ["estado", "clientes"]
                d["nombre"] = d.estado.map(NOMBRE_DE)
                fig = px.bar(d.sort_values("clientes"), x="clientes", y="nombre", orientation="h",
                             labels={"clientes": "Clientes", "nombre": ""}, color_discrete_sequence=[AZUL])
                return estilo(fig, 420)

        with ui.card(full_screen=True):
            ui.card_header("Selección de k: método del codo y silueta")

            @render_plotly
            def g_codo():
                fig = px.line(CODO, x="k", y="silueta", markers=True,
                              labels={"k": "Número de grupos (k)", "silueta": "Coeficiente de silueta"})
                fig.update_traces(line_color=AZUL, line_width=2, marker_size=8)
                fig.add_vline(x=4, line_dash="dot", line_color=GRIS,
                              annotation_text="k = 4 elegido", annotation_position="top right")
                return estilo(fig, 420)

# =====================================================================
# 5. ENTREGAS
# =====================================================================
with ui.nav_panel("Entregas"):
    ui.markdown("""
#### Logística: ¿llegan a tiempo los pedidos?
<div class="nota">Olist promete fechas de entrega muy holgadas, así que la mayoría de los pedidos llega
<b>antes</b> de lo estimado. Aun así, los retrasos se disparan en los <b>picos de demanda</b>
(Black Friday y febrero-marzo de 2018) y en los estados del <b>Norte y Nordeste</b>, lejos de los vendedores,
que se concentran en São Paulo.</div>
""")
    with ui.layout_columns(col_widths=[3, 3, 3, 3]):
        with ui.value_box():
            "Entregas a tiempo"

            @render.text
            def kpi_a_tiempo():
                return _pct(100 * (1 - ent_f().retraso.mean()))

        with ui.value_box():
            "Días reales de entrega (prom.)"

            @render.text
            def kpi_dias():
                return f"{ent_f().dias_entrega.mean():.1f}" if len(ent_f()) else "—"

        with ui.value_box():
            "Días prometidos (prom.)"

            @render.text
            def kpi_prom():
                return f"{ent_f().dias_prometidos.mean():.1f}" if len(ent_f()) else "—"

        with ui.value_box():
            "Días de atraso cuando hay retraso"

            @render.text
            def kpi_atraso():
                x = ent_f()[ent_f().retraso == 1].dias_vs_estimado.mean()
                return "—" if pd.isna(x) else f"{x:.1f}"

    with ui.layout_columns(col_widths=[6, 6]):
        with ui.card(full_screen=True):
            ui.card_header("% de pedidos con retraso por mes")

            @render_plotly
            def g_retraso_mes():
                d = ent_f().groupby("mes").agg(pct=("retraso", "mean"), n=("retraso", "size")).reset_index()
                d = d[d.n >= 30]
                d["pct"] *= 100
                fig = px.line(d, x="mes", y="pct", markers=True, labels={"mes": "", "pct": "% con retraso"})
                fig.update_traces(line_color=ROJO, line_width=2, marker_size=7,
                                  hovertemplate="%{x}<br>%{y:.1f}% con retraso<extra></extra>")
                return estilo(fig)

        with ui.card(full_screen=True):
            ui.card_header("% de retraso por estado del cliente")

            @render_plotly
            def g_retraso_estado():
                d = ent_f().groupby("estado_cliente").agg(pct=("retraso", "mean"), n=("retraso", "size")).reset_index()
                d = d[d.n >= 30]
                d["pct"] *= 100
                d["nombre"] = d.estado_cliente.map(NOMBRE_DE)
                fig = px.bar(d.sort_values("pct"), x="pct", y="nombre", orientation="h",
                             labels={"pct": "% con retraso", "nombre": ""}, color_discrete_sequence=[ROJO])
                fig.update_traces(hovertemplate="%{y}<br>%{x:.1f}%<extra></extra>")
                return estilo(fig, 560)

    with ui.layout_columns(col_widths=[6, 6]):
        with ui.card(full_screen=True):
            ui.card_header("Categorías con mayor % de retraso (mín. 100 pedidos entregados)")

            @render_plotly
            def g_retraso_cat():
                d = ent_f().groupby("categoria_principal").agg(pct=("retraso", "mean"),
                                                               n=("retraso", "size")).reset_index()
                d = d[d.n >= 100].nlargest(15, "pct")
                d["pct"] *= 100
                fig = px.bar(d.sort_values("pct"), x="pct", y="categoria_principal", orientation="h",
                             hover_data={"n": ":,"}, color_discrete_sequence=[ROJO],
                             labels={"pct": "% con retraso", "categoria_principal": "", "n": "Pedidos"})
                return estilo(fig, 480)

        with ui.card(full_screen=True):
            ui.card_header("Días de diferencia vs la fecha estimada")

            @render_plotly
            def g_hist_dias():
                d = ent_f().dias_vs_estimado.clip(-40, 30)
                d = pd.DataFrame({"dias": d, "Entrega": np.where(d > 0, "Con retraso", "A tiempo")})
                fig = px.histogram(d, x="dias", color="Entrega", nbins=70, color_discrete_map=COLOR_ENTREGA,
                                   labels={"dias": "Días (negativo = llegó antes de lo prometido)", "count": "Pedidos"})
                fig.update_layout(bargap=0.05, yaxis_title="Pedidos")
                fig.add_vline(x=0, line_dash="dot", line_color="#191919")
                return estilo(fig, 480)

    ui.markdown(f"""
#### Modelo predictivo: Random Forest para anticipar retrasos
<div class="nota">El modelo usa solo información disponible al momento de la compra (días prometidos, distancia
vendedor-cliente, estados, flete, peso, categoría, fecha y hora). Se entrenó con {RF['registros_entrenamiento']:,}
pedidos y se evaluó con {RF['registros_prueba']:,}. Como solo {RF['tasa_retraso_real']}% de los pedidos llega
tarde, se usaron pesos balanceados y un umbral de {RF['umbral']} para no ignorar la clase minoritaria.</div>
""")
    with ui.layout_columns(col_widths=[3, 3, 3, 3]):
        with ui.value_box():
            "ROC-AUC"
            f"{RF['roc_auc']:.3f}"
        with ui.value_box():
            "Recall (retrasos detectados)"
            f"{RF['recall'] * 100:.0f}%"
        with ui.value_box():
            "Precisión"
            f"{RF['precision'] * 100:.0f}%"
        with ui.value_box():
            "Exactitud (accuracy)"
            f"{RF['accuracy'] * 100:.0f}%"

    with ui.layout_columns(col_widths=[7, 5]):
        with ui.card(full_screen=True):
            ui.card_header("Importancia de las variables")

            @render_plotly
            def g_importancia():
                fig = px.bar(IMP.sort_values("importancia"), x="importancia", y="variable", orientation="h",
                             labels={"importancia": "Importancia", "variable": ""}, color_discrete_sequence=[AZUL])
                fig.update_xaxes(tickformat=".0%")
                return estilo(fig, 480)

        with ui.card(full_screen=True):
            ui.card_header("Matriz de confusión (pedidos de prueba)")

            @render_plotly
            def g_confusion():
                m = RF["matriz_confusion"]
                z = [[m["VN"], m["FP"]], [m["FN"], m["VP"]]]
                fig = go.Figure(go.Heatmap(z=z, x=["Predicho: a tiempo", "Predicho: retraso"],
                                           y=["Real: a tiempo", "Real: retraso"], text=[[f"{v:,}" for v in r] for r in z],
                                           texttemplate="%{text}", colorscale=[[0, "#eef4fc"], [1, AZUL]],
                                           showscale=False, hovertemplate="%{y} · %{x}<br>%{z:,}<extra></extra>"))
                fig.update_yaxes(autorange="reversed")
                return estilo(fig, 480)

# =====================================================================
# 6. SATISFACCIÓN
# =====================================================================
with ui.nav_panel("Satisfacción"):
    ui.markdown("""
#### La voz del cliente: reseñas y calificaciones
<div class="nota">La mayoría de los clientes califica con 5 estrellas, pero 1 de cada 7 deja una reseña negativa.
El <b>retraso en la entrega</b> es lo que más castiga la calificación, y en los comentarios negativos dominan
los problemas logísticos: pedidos que no llegan, que tardan o que llegan incompletos.</div>
""")
    with ui.layout_columns(col_widths=[3, 3, 3, 3]):
        with ui.value_box():
            "Calificación promedio"

            @render.text
            def kpi_s_prom():
                c = ped_f().calificacion.mean()
                return "—" if pd.isna(c) else f"{c:.2f} ★"

        with ui.value_box():
            "Reseñas de 5 estrellas"

            @render.text
            def kpi_s_5():
                c = ped_f().calificacion.dropna()
                return _pct(100 * (c == 5).mean()) if len(c) else "—"

        with ui.value_box():
            "Reseñas negativas (1-2★)"

            @render.text
            def kpi_s_neg():
                c = ped_f().calificacion.dropna()
                return _pct(100 * (c <= 2).mean()) if len(c) else "—"

        with ui.value_box():
            "Reseñas con comentario"

            @render.text
            def kpi_s_com():
                d = ped_f()[ped_f().calificacion.notna()]
                return _pct(100 * d.tiene_comentario.mean()) if len(d) else "—"

    with ui.layout_columns(col_widths=[6, 6]):
        with ui.card(full_screen=True):
            ui.card_header("Distribución de calificaciones")

            @render_plotly
            def g_dist_calif():
                d = ped_f().calificacion.dropna().astype(int).value_counts().reindex(range(1, 6), fill_value=0)
                d = d.reset_index()
                d.columns = ["estrellas", "resenas"]
                d["estrellas"] = d.estrellas.astype(str) + " ★"
                fig = px.bar(d, x="estrellas", y="resenas", labels={"estrellas": "", "resenas": "Reseñas"},
                             color_discrete_sequence=[AZUL], text_auto=",")
                return estilo(fig)

        with ui.card(full_screen=True):
            ui.card_header("Calificación promedio: a tiempo vs con retraso")

            @render_plotly
            def g_calif_retraso():
                d = ent_f().dropna(subset=["calificacion"])
                d = d.assign(Entrega=np.where(d.retraso == 1, "Con retraso", "A tiempo"))
                d = d.groupby("Entrega", as_index=False).calificacion.mean()
                fig = px.bar(d, x="Entrega", y="calificacion", color="Entrega", color_discrete_map=COLOR_ENTREGA,
                             text=d.calificacion.map(lambda x: f"{x:.2f} ★"),
                             labels={"calificacion": "Calificación promedio", "Entrega": ""})
                fig.update_yaxes(range=[0, 5])
                fig.update_layout(showlegend=False)
                return estilo(fig)

    with ui.layout_columns(col_widths=[6, 6]):
        with ui.card(full_screen=True):
            ui.card_header("Principales problemas en reseñas negativas (toda la base)")

            @render_plotly
            def g_problemas():
                fig = px.bar(PROB.sort_values("resenas"), x="resenas", y="tema", orientation="h",
                             text=PROB.sort_values("resenas").pct_resenas_negativas.map(lambda x: f"{x}%"),
                             labels={"resenas": "Reseñas negativas que lo mencionan", "tema": ""},
                             color_discrete_sequence=[ROJO])
                return estilo(fig, 400)

        with ui.card(full_screen=True):
            ui.card_header("Categorías con peor calificación (mín. 100 reseñas)")

            @render_plotly
            def g_peor_cat():
                d = ped_f().dropna(subset=["calificacion"]).groupby("categoria_principal").agg(
                    calif=("calificacion", "mean"), n=("calificacion", "size")).reset_index()
                d = d[d.n >= 100].nsmallest(12, "calif")
                fig = px.bar(d.sort_values("calif", ascending=False), x="calif", y="categoria_principal",
                             orientation="h", hover_data={"n": ":,"}, color_discrete_sequence=[NARANJA],
                             labels={"calif": "Calificación promedio", "categoria_principal": "", "n": "Reseñas"})
                fig.update_xaxes(range=[1, 5])
                return estilo(fig, 400)

    ui.markdown("""
<div class="nota">Los temas se detectaron buscando palabras clave en portugués dentro de los comentarios de
reseñas de 1 y 2 estrellas (por ejemplo <i>"não recebi"</i>, <i>"atraso"</i>, <i>"defeito"</i>, <i>"faltou"</i>).
Un mismo comentario puede mencionar varios temas.</div>
""")

# =====================================================================
# 7. ANALISTA IA (Chatbot Qwen3.5:4b)
# =====================================================================
historial = []  # memoria de la conversación de esta sesión

with ui.nav_panel("Analista IA"):
    ui.markdown(f"""
#### Analista comercial con IA · {MODELO}
<div class="nota">Pregunta en lenguaje natural sobre ventas, productos, clientes, entregas o satisfacción.
El modelo corre <b>localmente con Ollama</b> y solo conoce un resumen verificado de esta base de datos,
así que <b>no responde temas ajenos a Olist</b>. Usa las tarjetas para obtener respuestas al instante.</div>
""")
    with ui.layout_columns(col_widths=[4, 8]):
        with ui.card():
            ui.card_header("Preguntas rápidas")
            for i, pregunta in enumerate(PREGUNTAS):
                ui.input_action_button(f"q{i}", pregunta, class_="btn-outline-primary btn-pregunta")
            ui.hr()

            @render.ui
            def estado_modelo():
                input.revisar_ollama()
                conectado, listo, msg = estado_ollama()
                color = "success" if listo else ("warning" if conectado else "secondary")
                return ui.span(msg, class_=f"badge bg-{color}", style="white-space:normal; text-align:left;")

            ui.input_action_link("revisar_ollama", "Volver a revisar conexión")

        with ui.card():
            ui.card_header("Conversación")
            chat = ui.Chat(id="chat")
            # Versiones nuevas (shinychat) usan greeting=; las anteriores, messages=
            _saludo = ({"greeting": BIENVENIDA} if "greeting" in inspect.signature(chat.ui).parameters
                       else {"messages": [BIENVENIDA]})
            chat.ui(height="560px", placeholder="Escribe tu pregunta sobre la base de datos de Olist...",
                    **_saludo)


async def _responder(pregunta: str):
    historial.append({"role": "user", "content": pregunta})
    texto = []

    async def flujo():
        async for trozo in responder_stream(historial, pregunta):
            texto.append(trozo)
            yield trozo
        historial.append({"role": "assistant", "content": "".join(texto)})

    await chat.append_message_stream(flujo())


@chat.on_user_submit
async def _al_enviar(user_input: str):
    await _responder(user_input)


async def _preguntar(pregunta: str):
    """Envía la pregunta de una tarjeta como si el usuario la hubiera escrito."""
    try:
        r = chat.update_user_input(value=pregunta, submit=True)
        if inspect.isawaitable(r):
            await r
    except Exception:  # versiones de Shiny sin update_user_input(submit=...)
        await chat.append_message(f"**Pregunta:** {pregunta}")
        await _responder(pregunta)


def _tarjeta(i, pregunta):
    @reactive.effect
    @reactive.event(input[f"q{i}"])
    async def _():
        await _preguntar(pregunta)


for _i, _p in enumerate(PREGUNTAS):
    _tarjeta(_i, _p)

# =====================================================================
# 8. CONCLUSIONES
# =====================================================================
_ent = PED[PED.retraso.notna()]
_cal_ok, _cal_tarde = _ent[_ent.retraso == 0].calificacion.mean(), _ent[_ent.retraso == 1].calificacion.mean()
_rec = 100 * (CLI.frecuencia >= 2).mean()
_alto = SEG.set_index("segmento").loc["Alto valor (compra única)"]

with ui.nav_panel("Conclusiones"):
    ui.markdown(f"""
#### Conclusiones y recomendaciones

**1. Un negocio que creció rápido y depende de las temporadas.**
Olist pasó de unos cientos de pedidos a más de 6,000 al mes; de enero a agosto, los ingresos de 2018 más que
duplicaron los de 2017. El mes récord fue **noviembre de 2017 (Black Friday)**. La demanda se concentra de lunes a
miércoles y por la tarde, lo que sirve para programar campañas y personal de atención.

**2. Pocas categorías concentran el dinero.**
Belleza y salud, Relojes y regalos, Cama-mesa-baño, Deportes y Informática suman cerca del 40% de los ingresos.
*Recomendación:* priorizar inventario y promociones en esas categorías y usar las de alto volumen y bajo precio
(Cama, mesa y baño) para atraer tráfico.

**3. La retención es la gran oportunidad.**
Solo el **{_rec:.1f}%** de los clientes repite compra. El segmento **Alto valor (compra única)** aporta
**{_alto.pct_ingresos:.0f}%** de los ingresos con un solo pedido. *Recomendación:* programa de lealtad, cupones de
segunda compra y correos de reactivación para los clientes inactivos.

**4. La logística define la satisfacción.**
Un pedido que llega a tiempo promedia **{_cal_ok:.2f} ★**; uno con retraso, **{_cal_tarde:.2f} ★**.
Los retrasos se disparan en Black Friday y en feb-mar 2018, y en estados del Nordeste (Alagoas, Maranhão,
Sergipe) lejos de los vendedores, que están concentrados en São Paulo.
*Recomendación:* reforzar transportistas antes de los picos, abrir centros de distribución o atraer vendedores en el
Nordeste y avisar proactivamente al cliente cuando el modelo prevea un retraso.

**5. El modelo predictivo ya es útil como alerta temprana.**
El Random Forest (ROC-AUC {RF['roc_auc']:.2f}) detecta {RF['recall'] * 100:.0f}% de los retrasos usando solo datos
del momento de la compra. Las variables clave son la fecha de compra (temporada), los días prometidos, el estado del
cliente y la distancia al vendedor. Se puede mejorar con datos de transportistas y del tráfico de cada semana.

**6. Las quejas son operativas, no del producto.**
En las reseñas negativas predominan *pedido no recibido*, *retraso* y *pedido incompleto* (pedidos con varios
vendedores que llegan en partes). Los defectos de calidad pesan menos. Mejorar el seguimiento de envíos y consolidar
paquetes tendría el mayor impacto en la calificación.

---
<div class="nota">Fuente: Brazilian E-Commerce Public Dataset by Olist (Kaggle). Análisis en Python (pandas,
scikit-learn), panel en Shiny para Python, asistente con Qwen3.5:4b vía Ollama.</div>
""")
