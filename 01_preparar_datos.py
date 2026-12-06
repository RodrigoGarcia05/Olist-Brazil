"""
01_preparar_datos.py
--------------------------------------------------------------------
Sistema de Inteligencia Comercial - Olist (Brasil, 2016-2018)

Integra las 9 tablas originales de Olist y genera las tablas limpias que
usan el dashboard de Shiny, los modelos de Machine Learning, el chatbot
y Power BI.

Entrada : datos/originales/*.csv
Salida  : datos/procesados/pedidos.csv.gz     (1 fila por pedido)
          datos/procesados/articulos.csv.gz   (1 fila por artículo vendido)
          datos/procesados/problemas_satisfaccion.csv
          datos/procesados/resumen_eda.json

Ejecutar:  python 01_preparar_datos.py
"""
from pathlib import Path
import json
import re
import unicodedata

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / "datos" / "originales"
PROC = BASE / "datos" / "procesados"
PROC.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Catálogos en español
# ------------------------------------------------------------------
CATEGORIAS_ES = {
    "beleza_saude": "Belleza y salud", "informatica_acessorios": "Informática y accesorios",
    "automotivo": "Automotriz", "cama_mesa_banho": "Cama, mesa y baño",
    "moveis_decoracao": "Muebles y decoración", "esporte_lazer": "Deportes y ocio",
    "perfumaria": "Perfumería", "utilidades_domesticas": "Artículos para el hogar",
    "telefonia": "Telefonía", "relogios_presentes": "Relojes y regalos",
    "alimentos_bebidas": "Alimentos y bebidas", "bebes": "Bebés", "papelaria": "Papelería",
    "tablets_impressao_imagem": "Tablets e impresión", "brinquedos": "Juguetes",
    "telefonia_fixa": "Telefonía fija", "ferramentas_jardim": "Herramientas de jardín",
    "fashion_bolsas_e_acessorios": "Moda: bolsos y accesorios",
    "eletroportateis": "Electrodomésticos pequeños", "consoles_games": "Consolas y videojuegos",
    "audio": "Audio", "fashion_calcados": "Moda: calzado", "cool_stuff": "Artículos originales",
    "malas_acessorios": "Maletas y accesorios", "climatizacao": "Climatización",
    "construcao_ferramentas_construcao": "Construcción: herramientas",
    "moveis_cozinha_area_de_servico_jantar_e_jardim": "Muebles de cocina, comedor y jardín",
    "construcao_ferramentas_jardim": "Construcción: jardín", "fashion_roupa_masculina": "Moda: ropa de hombre",
    "pet_shop": "Mascotas", "moveis_escritorio": "Muebles de oficina", "market_place": "Marketplace",
    "eletronicos": "Electrónica", "eletrodomesticos": "Electrodomésticos",
    "artigos_de_festas": "Artículos de fiesta", "casa_conforto": "Confort del hogar",
    "construcao_ferramentas_ferramentas": "Construcción: herramientas manuales",
    "agro_industria_e_comercio": "Agroindustria y comercio",
    "moveis_colchao_e_estofado": "Colchones y tapicería", "livros_tecnicos": "Libros técnicos",
    "casa_construcao": "Construcción del hogar", "instrumentos_musicais": "Instrumentos musicales",
    "moveis_sala": "Muebles de sala", "construcao_ferramentas_iluminacao": "Construcción: iluminación",
    "industria_comercio_e_negocios": "Industria, comercio y negocios", "alimentos": "Alimentos",
    "artes": "Arte", "moveis_quarto": "Muebles de recámara", "livros_interesse_geral": "Libros de interés general",
    "construcao_ferramentas_seguranca": "Construcción: seguridad",
    "fashion_underwear_e_moda_praia": "Moda: ropa interior y playa", "fashion_esporte": "Moda deportiva",
    "sinalizacao_e_seguranca": "Señalización y seguridad", "pcs": "Computadoras",
    "artigos_de_natal": "Artículos navideños", "fashion_roupa_feminina": "Moda: ropa de mujer",
    "eletrodomesticos_2": "Electrodomésticos 2", "livros_importados": "Libros importados",
    "bebidas": "Bebidas", "cine_foto": "Cine y foto", "la_cuisine": "La cuisine", "musica": "Música",
    "casa_conforto_2": "Confort del hogar 2", "portateis_casa_forno_e_cafe": "Hornos y cafeteras",
    "cds_dvds_musicais": "CDs y DVDs musicales", "dvds_blu_ray": "DVDs y Blu-ray", "flores": "Flores",
    "artes_e_artesanato": "Artes y artesanías", "fraldas_higiene": "Pañales e higiene",
    "fashion_roupa_infanto_juvenil": "Moda: ropa infantil", "seguros_e_servicos": "Seguros y servicios",
    "pc_gamer": "PC gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "Procesadores de alimentos",
}

ESTADOS = {
    "AC": ("Acre", "Norte"), "AL": ("Alagoas", "Nordeste"), "AM": ("Amazonas", "Norte"),
    "AP": ("Amapá", "Norte"), "BA": ("Bahía", "Nordeste"), "CE": ("Ceará", "Nordeste"),
    "DF": ("Distrito Federal", "Centro-Oeste"), "ES": ("Espírito Santo", "Sudeste"),
    "GO": ("Goiás", "Centro-Oeste"), "MA": ("Maranhão", "Nordeste"), "MG": ("Minas Gerais", "Sudeste"),
    "MS": ("Mato Grosso del Sur", "Centro-Oeste"), "MT": ("Mato Grosso", "Centro-Oeste"),
    "PA": ("Pará", "Norte"), "PB": ("Paraíba", "Nordeste"), "PE": ("Pernambuco", "Nordeste"),
    "PI": ("Piauí", "Nordeste"), "PR": ("Paraná", "Sur"), "RJ": ("Río de Janeiro", "Sudeste"),
    "RN": ("Río Grande del Norte", "Nordeste"), "RO": ("Rondônia", "Norte"),
    "RR": ("Roraima", "Norte"), "RS": ("Río Grande del Sur", "Sur"), "SC": ("Santa Catarina", "Sur"),
    "SE": ("Sergipe", "Nordeste"), "SP": ("São Paulo", "Sudeste"), "TO": ("Tocantins", "Norte"),
}

ESTATUS_ES = {
    "delivered": "Entregado", "shipped": "Enviado", "canceled": "Cancelado",
    "unavailable": "No disponible", "invoiced": "Facturado", "processing": "En proceso",
    "created": "Creado", "approved": "Aprobado",
}
PAGO_ES = {"credit_card": "Tarjeta de crédito", "boleto": "Boleto bancario",
           "voucher": "Cupón", "debit_card": "Tarjeta de débito", "not_defined": "No definido"}
DIAS_ES = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

# ------------------------------------------------------------------
# 1. Lectura
# ------------------------------------------------------------------
print("Leyendo tablas originales...")
orders = pd.read_csv(RAW / "olist_orders_dataset.csv")
customers = pd.read_csv(RAW / "olist_customers_dataset.csv", dtype={"customer_zip_code_prefix": str})
items = pd.read_csv(RAW / "olist_order_items_dataset.csv")
payments = pd.read_csv(RAW / "olist_order_payments_dataset.csv")
reviews = pd.read_csv(RAW / "olist_order_reviews_dataset.csv")
products = pd.read_csv(RAW / "olist_products_dataset.csv")
sellers = pd.read_csv(RAW / "olist_sellers_dataset.csv", dtype={"seller_zip_code_prefix": str})
geo = pd.read_csv(RAW / "olist_geolocation_dataset.csv", dtype={"geolocation_zip_code_prefix": str})

for c in ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
          "order_delivered_customer_date", "order_estimated_delivery_date"]:
    orders[c] = pd.to_datetime(orders[c], errors="coerce")

# ------------------------------------------------------------------
# 2. Geolocalización: coordenada promedio por prefijo de código postal
#    (se filtran puntos fuera de Brasil)
# ------------------------------------------------------------------
geo = geo[geo.geolocation_lat.between(-34, 5.5) & geo.geolocation_lng.between(-74, -34)]
geo_zip = (geo.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
           .mean().rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"}))
geo_estado = (geo.groupby("geolocation_state")[["geolocation_lat", "geolocation_lng"]].mean()
              .rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"}))

customers = customers.join(geo_zip, on="customer_zip_code_prefix")
sellers = sellers.join(geo_zip, on="seller_zip_code_prefix")


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------------
# 3. Productos con categoría en español
# ------------------------------------------------------------------
products["categoria"] = products.product_category_name.map(CATEGORIAS_ES)
products.loc[products.categoria.isna() & products.product_category_name.notna(), "categoria"] = (
    products.product_category_name.str.replace("_", " ").str.capitalize())
products["categoria"] = products.categoria.fillna("Sin categoría")
products["volumen_cm3"] = products.product_length_cm * products.product_height_cm * products.product_width_cm
products = products.rename(columns={"product_weight_g": "peso_g", "product_photos_qty": "fotos"})

# ------------------------------------------------------------------
# 4. Artículos (1 fila por artículo vendido)
# ------------------------------------------------------------------
art = (items.merge(products[["product_id", "product_category_name", "categoria", "peso_g", "volumen_cm3", "fotos"]],
                   on="product_id", how="left")
       .merge(sellers[["seller_id", "seller_state", "seller_city", "lat", "lng"]]
              .rename(columns={"lat": "lat_v", "lng": "lng_v"}), on="seller_id", how="left"))

# ------------------------------------------------------------------
# 5. Pagos y reseñas agregados por pedido
# ------------------------------------------------------------------
pay = payments.groupby("order_id").agg(pago_total=("payment_value", "sum"),
                                       cuotas=("payment_installments", "max"))
pay_tipo = (payments.sort_values("payment_value", ascending=False)
            .drop_duplicates("order_id").set_index("order_id").payment_type.map(PAGO_ES)
            .rename("tipo_pago"))
pay = pay.join(pay_tipo)

reviews["review_answer_timestamp"] = pd.to_datetime(reviews.review_answer_timestamp)
rev = (reviews.sort_values("review_answer_timestamp").drop_duplicates("order_id", keep="last")
       .set_index("order_id"))
rev["comentario"] = (rev.review_comment_title.fillna("") + " " + rev.review_comment_message.fillna("")).str.strip()
rev = rev[["review_score", "comentario"]].rename(columns={"review_score": "calificacion"})

# ------------------------------------------------------------------
# 6. Tabla de pedidos (1 fila por pedido)
# ------------------------------------------------------------------
agg_items = art.groupby("order_id").agg(
    n_articulos=("order_item_id", "count"), n_vendedores=("seller_id", "nunique"),
    valor_productos=("price", "sum"), valor_flete=("freight_value", "sum"),
    peso_total_g=("peso_g", "sum"), volumen_total_cm3=("volumen_cm3", "sum"))
principal = (art.sort_values("price", ascending=False).drop_duplicates("order_id")
             .set_index("order_id")[["categoria", "seller_id", "seller_state", "lat_v", "lng_v"]]
             .rename(columns={"categoria": "categoria_principal", "seller_id": "vendedor_principal",
                              "seller_state": "estado_vendedor"}))

ped = (orders.merge(customers, on="customer_id", how="left")
       .join(agg_items, on="order_id").join(principal, on="order_id")
       .join(pay, on="order_id").join(rev, on="order_id"))

ped["fecha_compra"] = ped.order_purchase_timestamp
ped["fecha"] = ped.fecha_compra.dt.normalize()
ped["anio"] = ped.fecha_compra.dt.year
ped["mes_num"] = ped.fecha_compra.dt.month
ped["mes"] = ped.fecha_compra.dt.to_period("M").astype(str)
ped["trimestre"] = "T" + ped.fecha_compra.dt.quarter.astype(str)
ped["dia_semana_num"] = ped.fecha_compra.dt.dayofweek
ped["dia_semana"] = ped.dia_semana_num.map(dict(enumerate(DIAS_ES)))
ped["hora"] = ped.fecha_compra.dt.hour
ped["estatus"] = ped.order_status.map(ESTATUS_ES)
ped["valido"] = ~ped.order_status.isin(["canceled", "unavailable"])
ped["ingreso_total"] = ped.valor_productos.fillna(0) + ped.valor_flete.fillna(0)

entregado = ped.order_status.eq("delivered") & ped.order_delivered_customer_date.notna()
ped["dias_entrega"] = np.where(entregado, (ped.order_delivered_customer_date - ped.fecha_compra).dt.total_seconds() / 86400, np.nan)
ped["dias_prometidos"] = (ped.order_estimated_delivery_date - ped.fecha_compra).dt.total_seconds() / 86400
ped["dias_vs_estimado"] = np.where(entregado, (ped.order_delivered_customer_date.dt.normalize() - ped.order_estimated_delivery_date.dt.normalize()).dt.days, np.nan)
ped["retraso"] = np.where(entregado, (ped.dias_vs_estimado > 0).astype(float), np.nan)
ped["horas_aprobacion"] = (ped.order_approved_at - ped.fecha_compra).dt.total_seconds() / 3600
ped["distancia_km"] = haversine(ped.lat, ped.lng, ped.lat_v, ped.lng_v)
ped["mismo_estado"] = (ped.customer_state == ped.estado_vendedor).astype(int)
ped["tiene_comentario"] = ped.comentario.fillna("").str.len() > 0
ped["region_cliente"] = ped.customer_state.map(lambda s: ESTADOS.get(s, ("", ""))[1])
ped["nombre_estado"] = ped.customer_state.map(lambda s: ESTADOS.get(s, ("", ""))[0])

ped = ped.rename(columns={"customer_unique_id": "cliente_id", "customer_state": "estado_cliente",
                          "customer_city": "ciudad_cliente", "order_id": "pedido_id"})

# ------------------------------------------------------------------
# 7. Problemas de satisfacción (reseñas de 1-2 estrellas con comentario)
#    Clasificación por palabras clave en portugués
# ------------------------------------------------------------------
def normalizar(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    return "".join(c for c in t if not unicodedata.combining(c))


TEMAS = {
    "Pedido no recibido": r"nao recebi|nao chegou|ainda nao|nunca chegou|nao foi entregue|nao entreg|aguardando",
    "Retraso en la entrega": r"atras|demor|prazo|lento|ate agora|ainda esperando",
    "Producto defectuoso o dañado": r"defeit|quebrad|danific|nao funciona|estragad|avariad|rachad|amassad",
    "Producto equivocado o distinto al anunciado": r"errad|diferente|trocad|outro produto|nao e o mesmo|nao corresponde|cor errada|tamanho",
    "Pedido incompleto": r"falt|incomplet|apenas um|so recebi|somente um|veio so|1 dos|um dos",
    "Mala calidad": r"qualidade|ruim|pessim|horrivel|fragil|fraco|frageis",
    "Atención del vendedor / soporte": r"atendimento|resposta|nao responde|contato|sem retorno|descaso|suporte",
    "Devolución, reembolso o cancelación": r"devol|reembols|estorno|cancel|dinheiro de volta",
}
neg = ped[(ped.calificacion <= 2) & ped.tiene_comentario].copy()
neg["texto"] = neg.comentario.map(normalizar)
filas = []
for tema, patron in TEMAS.items():
    n = int(neg.texto.str.contains(patron, regex=True).sum())
    filas.append({"tema": tema, "resenas": n, "pct_resenas_negativas": round(100 * n / len(neg), 1)})
problemas = pd.DataFrame(filas).sort_values("resenas", ascending=False)
problemas.to_csv(PROC / "problemas_satisfaccion.csv", index=False, encoding="utf-8")

# ------------------------------------------------------------------
# 8. Exportar tablas procesadas
# ------------------------------------------------------------------
cols_ped = ["pedido_id", "cliente_id", "estado_cliente", "nombre_estado", "region_cliente", "ciudad_cliente",
            "estatus", "valido", "fecha_compra", "fecha", "anio", "mes", "mes_num", "trimestre",
            "dia_semana", "dia_semana_num", "hora", "n_articulos", "n_vendedores", "valor_productos",
            "valor_flete", "ingreso_total", "pago_total", "tipo_pago", "cuotas", "categoria_principal",
            "vendedor_principal", "estado_vendedor", "mismo_estado", "distancia_km", "peso_total_g",
            "volumen_total_cm3", "horas_aprobacion", "dias_prometidos", "dias_entrega", "dias_vs_estimado",
            "retraso", "calificacion", "tiene_comentario"]
ped = ped[cols_ped]
num = ped.select_dtypes("float").columns
ped[num] = ped[num].round(2)
ped.to_csv(PROC / "pedidos.csv.gz", index=False, compression="gzip")

art = art.merge(ped[["pedido_id", "cliente_id", "estado_cliente", "fecha", "anio", "mes", "valido",
                     "retraso", "dias_vs_estimado", "calificacion"]],
                left_on="order_id", right_on="pedido_id", how="left")
art = art.rename(columns={"product_id": "producto_id", "seller_id": "vendedor_id", "price": "precio",
                          "freight_value": "flete", "seller_state": "estado_vendedor", "order_item_id": "articulo_n"})
art = art[["pedido_id", "articulo_n", "producto_id", "vendedor_id", "categoria", "precio", "flete",
           "estado_vendedor", "cliente_id", "estado_cliente", "fecha", "anio", "mes", "valido",
           "retraso", "dias_vs_estimado", "calificacion"]]
art.to_csv(PROC / "articulos.csv.gz", index=False, compression="gzip")

geo_estado.loc[geo_estado.index.isin(ESTADOS.keys())].round(4).to_csv(PROC / "coordenadas_estados.csv")

# ------------------------------------------------------------------
# 9. Resumen del análisis exploratorio
# ------------------------------------------------------------------
v = ped[ped.valido]
ent = ped[ped.retraso.notna()]
mens = v.groupby("mes").agg(pedidos=("pedido_id", "count"), ingresos=("ingreso_total", "sum"))
cat = art[art.valido].groupby("categoria").agg(unidades=("producto_id", "count"), ingresos=("precio", "sum"))

resumen = {
    "periodo": f"{ped.fecha.min():%d/%m/%Y} - {ped.fecha.max():%d/%m/%Y}",
    "pedidos": int(len(ped)), "pedidos_validos": int(len(v)),
    "clientes_unicos": int(ped.cliente_id.nunique()), "vendedores": int(art.vendedor_id.nunique()),
    "productos": int(art.producto_id.nunique()), "categorias": int(art.categoria.nunique()),
    "ingresos_totales": round(float(v.ingreso_total.sum()), 2),
    "ticket_promedio": round(float(v.ingreso_total.mean()), 2),
    "pct_retraso": round(100 * float(ent.retraso.mean()), 2),
    "dias_entrega_prom": round(float(ent.dias_entrega.mean()), 1),
    "calificacion_prom": round(float(ped.calificacion.mean()), 2),
    "mes_mayores_ingresos": mens.ingresos.idxmax(), "mes_mas_pedidos": mens.pedidos.idxmax(),
    "categoria_mas_ingresos": cat.ingresos.idxmax(), "categoria_mas_unidades": cat.unidades.idxmax(),
}
(PROC / "resumen_eda.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")

print("\n=== RESUMEN EXPLORATORIO ===")
for k, val in resumen.items():
    print(f"{k:>24}: {val}")
print("\nProblemas de satisfacción:\n", problemas.to_string(index=False))
print(f"\nArchivos guardados en {PROC}")
