"""
04_exportar_powerbi.py
--------------------------------------------------------------------
Exporta un modelo en estrella listo para Power BI:  powerbi/Olist_PowerBI.xlsx

Hojas (tablas):
  FactPedidos     1 fila por pedido (ventas, entrega, reseña, pago)
  FactArticulos   1 fila por artículo vendido (producto, vendedor, precio)
  DimFecha        calendario con temporadas de Brasil
  DimCliente      cliente único + segmento K-Means
  DimProducto     producto + categoría en español
  DimVendedor     vendedor + ubicación
  DimEstado       27 estados con región y coordenadas (para mapas)
  Problemas, Segmentos, ImportanciaRF   tablas de apoyo (ML y reseñas)

Ejecutar:  python 04_exportar_powerbi.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / "datos" / "originales"
PROC = BASE / "datos" / "procesados"
OUT = BASE / "powerbi"
OUT.mkdir(exist_ok=True)

# Reutilizamos solo los catálogos (sin volver a ejecutar todo el script)
src = (BASE / "01_preparar_datos.py").read_text(encoding="utf-8")
catalogos = {}
exec(src[src.index("CATEGORIAS_ES = {"):src.index("# ------------------------------------------------------------------\n# 1. Lectura")], catalogos)
ESTADOS, CATEGORIAS_ES = catalogos["ESTADOS"], catalogos["CATEGORIAS_ES"]

ped = pd.read_csv(PROC / "pedidos.csv.gz", parse_dates=["fecha_compra", "fecha"])
art = pd.read_csv(PROC / "articulos.csv.gz", parse_dates=["fecha"])
cli = pd.read_csv(PROC / "clientes_segmentos.csv.gz")
coords = pd.read_csv(PROC / "coordenadas_estados.csv", index_col=0)
products = pd.read_csv(RAW / "olist_products_dataset.csv")
sellers = pd.read_csv(RAW / "olist_sellers_dataset.csv")

# ---------------- Hechos ----------------
ped["estado_entrega"] = np.select([ped.retraso == 1, ped.retraso == 0], ["Con retraso", "A tiempo"], "No entregado")
fact_ped = ped[["pedido_id", "cliente_id", "fecha", "hora", "estatus", "valido", "n_articulos",
                "valor_productos", "valor_flete", "ingreso_total", "pago_total", "tipo_pago", "cuotas",
                "categoria_principal", "estado_vendedor", "mismo_estado", "distancia_km", "dias_prometidos",
                "dias_entrega", "dias_vs_estimado", "retraso", "estado_entrega", "calificacion"]].copy()
fact_ped["valido"] = fact_ped.valido.astype(int)
fact_ped["fecha"] = fact_ped.fecha.dt.date

fact_art = art[["pedido_id", "articulo_n", "producto_id", "vendedor_id", "cliente_id", "fecha", "categoria",
                "precio", "flete", "valido", "retraso", "calificacion"]].copy()
fact_art["valido"] = fact_art.valido.astype(int)
fact_art["fecha"] = fact_art.fecha.dt.date

# ---------------- Dimensiones ----------------
MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto", "Septiembre",
         "Octubre", "Noviembre", "Diciembre"]
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
f = pd.date_range("2016-09-01", "2018-10-31", freq="D")
dim_fecha = pd.DataFrame({"Fecha": f.date, "Anio": f.year, "Trimestre": "T" + f.quarter.astype(str),
                          "MesNum": f.month, "Mes": [MESES[m - 1] for m in f.month],
                          "AnioMes": f.strftime("%Y-%m"), "Dia": f.day, "DiaSemanaNum": f.dayofweek + 1,
                          "DiaSemana": [DIAS[d] for d in f.dayofweek]})
dim_fecha["EsFinDeSemana"] = (f.dayofweek >= 5).astype(int)
# Estaciones del hemisferio sur (Brasil)
mmdd = f.month * 100 + f.day
dim_fecha["EstacionBrasil"] = np.select(
    [(mmdd >= 1221) | (mmdd < 320), mmdd < 621, mmdd < 922], ["Verano", "Otoño", "Invierno"], "Primavera")
bf = pd.to_datetime(["2016-11-25", "2017-11-24"])
dim_fecha["Temporada"] = "Normal"
for d in bf:
    dim_fecha.loc[(f >= d - pd.Timedelta(days=3)) & (f <= d + pd.Timedelta(days=3)), "Temporada"] = "Black Friday"
dim_fecha.loc[(f.month == 12) & (f.day <= 24), "Temporada"] = "Navidad"

clientes_todos = ped.groupby("cliente_id").agg(estado=("estado_cliente", "first"),
                                               ciudad=("ciudad_cliente", "first")).reset_index()
dim_cli = clientes_todos.merge(cli[["cliente_id", "segmento", "recencia_dias", "frecuencia", "monto_total",
                                    "ticket_promedio", "calificacion_prom", "categoria_favorita"]],
                               on="cliente_id", how="left")
dim_cli["segmento"] = dim_cli.segmento.fillna("Sin compra válida")
dim_cli["tipo_cliente"] = np.where(dim_cli.frecuencia >= 2, "Recurrente", "Compra única")
dim_cli["ciudad"] = dim_cli.ciudad.str.title()

dim_prod = products.rename(columns={"product_id": "producto_id", "product_category_name": "categoria_original",
                                    "product_weight_g": "peso_g", "product_photos_qty": "fotos"})
dim_prod["categoria"] = dim_prod.categoria_original.map(CATEGORIAS_ES).fillna("Sin categoría")
dim_prod = dim_prod[["producto_id", "categoria", "categoria_original", "peso_g", "fotos"]]

dim_vend = sellers.rename(columns={"seller_id": "vendedor_id", "seller_city": "ciudad", "seller_state": "estado"})
dim_vend["ciudad"] = dim_vend.ciudad.str.title()
dim_vend["region"] = dim_vend.estado.map(lambda s: ESTADOS.get(s, ("", "Otro"))[1])
dim_vend = dim_vend[["vendedor_id", "ciudad", "estado", "region"]]

dim_est = pd.DataFrame([{"estado": k, "nombre_estado": n, "region": r} for k, (n, r) in ESTADOS.items()])
dim_est = dim_est.join(coords, on="estado").assign(pais="Brasil")

problemas = pd.read_csv(PROC / "problemas_satisfaccion.csv")
segmentos = pd.read_csv(PROC / "segmentos_resumen.csv")
importancia = pd.read_csv(PROC / "rf_importancias.csv")

# ---------------- Llaves sustitutas (enteros) ----------------
# Los IDs originales de Olist son hashes de 32 caracteres; en Power BI se relacionan
# mejor (y el archivo pesa mucho menos) con llaves numéricas.
k_ped = {p: i + 1 for i, p in enumerate(ped.pedido_id)}
k_cli = {c: i + 1 for i, c in enumerate(dim_cli.cliente_id)}
k_pro = {p: i + 1 for i, p in enumerate(dim_prod.producto_id)}
k_ven = {v: i + 1 for i, v in enumerate(dim_vend.vendedor_id)}
fact_ped.insert(0, "pedido_key", fact_ped.pedido_id.map(k_ped))
fact_ped.insert(1, "cliente_key", fact_ped.cliente_id.map(k_cli))
fact_ped = fact_ped.drop(columns=["pedido_id", "cliente_id"])
fact_art.insert(0, "pedido_key", fact_art.pedido_id.map(k_ped))
fact_art.insert(2, "producto_key", fact_art.producto_id.map(k_pro))
fact_art.insert(3, "vendedor_key", fact_art.vendedor_id.map(k_ven))
fact_art.insert(4, "cliente_key", fact_art.cliente_id.map(k_cli))
fact_art = fact_art.drop(columns=["pedido_id", "producto_id", "vendedor_id", "cliente_id"])
dim_cli.insert(0, "cliente_key", dim_cli.cliente_id.map(k_cli))
dim_cli = dim_cli.drop(columns=["cliente_id"])
dim_prod.insert(0, "producto_key", dim_prod.producto_id.map(k_pro))
dim_vend.insert(0, "vendedor_key", dim_vend.vendedor_id.map(k_ven))
for df in (fact_ped, fact_art, dim_cli):
    for c in df.select_dtypes("float").columns:
        df[c] = df[c].round(2)

# ---------------- Escritura ----------------
destino = OUT / "Olist_PowerBI.xlsx"
hojas = {"FactPedidos": fact_ped, "FactArticulos": fact_art, "DimFecha": dim_fecha, "DimCliente": dim_cli,
         "DimProducto": dim_prod, "DimVendedor": dim_vend, "DimEstado": dim_est,
         "Problemas": problemas, "Segmentos": segmentos, "ImportanciaRF": importancia}
with pd.ExcelWriter(destino, engine="openpyxl") as w:
    for nombre, df in hojas.items():
        df.to_excel(w, sheet_name=nombre, index=False)
        print(f"{nombre:<14} {len(df):>8,} filas")
print(f"\nGuardado: {destino}  ({destino.stat().st_size/1e6:.1f} MB)")
