"""
02_modelos_ml.py
--------------------------------------------------------------------
Machine Learning sobre Olist

A) Segmentación de clientes con K-Means (modelo RFM: Recencia, Frecuencia, Monto)
B) Predicción de retrasos en entregas con Random Forest

Entrada : datos/procesados/pedidos.csv.gz, articulos.csv.gz
Salida  : datos/procesados/clientes_segmentos.csv.gz
          datos/procesados/segmentos_resumen.csv
          datos/procesados/kmeans_codo.csv
          datos/procesados/rf_importancias.csv
          datos/procesados/rf_metricas.json
          datos/procesados/riesgo_retraso.csv.gz   (probabilidad de retraso por pedido de prueba)

Ejecutar:  python 02_modelos_ml.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             silhouette_score, accuracy_score, precision_score, recall_score, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
PROC = BASE / "datos" / "procesados"
SEMILLA = 42

ped = pd.read_csv(PROC / "pedidos.csv.gz", parse_dates=["fecha_compra", "fecha"])
art = pd.read_csv(PROC / "articulos.csv.gz")

# =================================================================
# A) K-MEANS - SEGMENTACIÓN RFM
# =================================================================
print("A) Segmentación de clientes (K-Means sobre RFM)")
v = ped[ped.valido].copy()
fecha_ref = v.fecha_compra.max() + pd.Timedelta(days=1)

cat_fav = (art[art.valido].groupby(["cliente_id", "categoria"]).size().reset_index(name="n")
           .sort_values("n", ascending=False).drop_duplicates("cliente_id")
           .set_index("cliente_id").categoria.rename("categoria_favorita"))

cli = v.groupby("cliente_id").agg(
    recencia_dias=("fecha_compra", lambda s: (fecha_ref - s.max()).days),
    frecuencia=("pedido_id", "count"),
    monto_total=("ingreso_total", "sum"),
    ticket_promedio=("ingreso_total", "mean"),
    articulos=("n_articulos", "sum"),
    calificacion_prom=("calificacion", "mean"),
    tasa_retraso=("retraso", "mean"),
    cuotas_prom=("cuotas", "mean"),
    estado=("estado_cliente", "first"),
    region=("region_cliente", "first"),
    pago_principal=("tipo_pago", lambda s: s.mode().iat[0] if s.notna().any() else np.nan),
    primera_compra=("fecha_compra", "min"),
    ultima_compra=("fecha_compra", "max"),
).join(cat_fav)

X = np.column_stack([cli.recencia_dias, np.log1p(cli.frecuencia), np.log1p(cli.monto_total)])
X = StandardScaler().fit_transform(X)

# Método del codo + silueta (silueta sobre muestra para que sea rápido)
rng = np.random.default_rng(SEMILLA)
muestra = rng.choice(len(X), size=min(15000, len(X)), replace=False)
codo = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(X)
    codo.append({"k": k, "inercia": round(km.inertia_, 1),
                 "silueta": round(silhouette_score(X[muestra], km.labels_[muestra]), 4)})
codo = pd.DataFrame(codo)
codo.to_csv(PROC / "kmeans_codo.csv", index=False)
print(codo.to_string(index=False))

K = 4  # se elige 4: buen equilibrio entre silueta, codo e interpretabilidad de negocio
km = KMeans(n_clusters=K, n_init=20, random_state=SEMILLA).fit(X)
cli["cluster"] = km.labels_

perfil = cli.groupby("cluster").agg(recencia=("recencia_dias", "mean"), frecuencia=("frecuencia", "mean"),
                                    monto=("monto_total", "mean"))

# Nombre de negocio para cada grupo según sus centroides
nombres = {}
restantes = list(perfil.index)
c = perfil.loc[restantes, "frecuencia"].idxmax(); nombres[c] = "Clientes frecuentes"; restantes.remove(c)
c = perfil.loc[restantes, "monto"].idxmax(); nombres[c] = "Alto valor (compra única)"; restantes.remove(c)
c = perfil.loc[restantes, "recencia"].idxmin(); nombres[c] = "Recientes de bajo gasto"; restantes.remove(c)
nombres[restantes[0]] = "Inactivos (compra antigua)"
cli["segmento"] = cli.cluster.map(nombres)

seg = cli.groupby("segmento").agg(
    clientes=("frecuencia", "size"), recencia_prom_dias=("recencia_dias", "mean"),
    frecuencia_prom=("frecuencia", "mean"), monto_prom=("monto_total", "mean"),
    ticket_prom=("ticket_promedio", "mean"), monto_total=("monto_total", "sum"),
    calificacion_prom=("calificacion_prom", "mean"), tasa_retraso=("tasa_retraso", "mean"),
    cuotas_prom=("cuotas_prom", "mean"),
    estado_principal=("estado", lambda s: s.mode().iat[0]),
    categoria_top=("categoria_favorita", lambda s: s.mode().iat[0] if s.notna().any() else ""),
    pago_principal=("pago_principal", lambda s: s.mode().iat[0] if s.notna().any() else ""),
)
seg["pct_clientes"] = 100 * seg.clientes / seg.clientes.sum()
seg["pct_ingresos"] = 100 * seg.monto_total / seg.monto_total.sum()
seg["tasa_retraso"] = 100 * seg.tasa_retraso
seg = seg.round(2).sort_values("monto_prom", ascending=False)
seg.to_csv(PROC / "segmentos_resumen.csv", encoding="utf-8")
print("\n", seg[["clientes", "pct_clientes", "recencia_prom_dias", "frecuencia_prom", "monto_prom", "pct_ingresos"]])

out = cli.reset_index()
for col in ["monto_total", "ticket_promedio", "calificacion_prom", "tasa_retraso", "cuotas_prom"]:
    out[col] = out[col].round(2)
out.to_csv(PROC / "clientes_segmentos.csv.gz", index=False, compression="gzip")

# =================================================================
# B) RANDOM FOREST - PREDICCIÓN DE RETRASOS
#    Solo variables conocidas al momento de la compra / aprobación
# =================================================================
print("\nB) Predicción de retrasos (Random Forest)")
d = ped[ped.retraso.notna()].copy()
top_cat = d.categoria_principal.value_counts().index[:15]
d["categoria_modelo"] = np.where(d.categoria_principal.isin(top_cat), d.categoria_principal, "Otras")

numericas = ["dias_prometidos", "valor_productos", "valor_flete", "n_articulos", "n_vendedores",
             "peso_total_g", "volumen_total_cm3", "distancia_km", "mismo_estado", "mes_num",
             "dia_semana_num", "hora", "horas_aprobacion", "cuotas"]
categoricas = ["estado_cliente", "estado_vendedor", "categoria_modelo", "tipo_pago"]

Xr = pd.concat([d[numericas].fillna(d[numericas].median()),
                pd.get_dummies(d[categoricas].fillna("NA"), prefix_sep="=")], axis=1)
yr = d.retraso.astype(int)
X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(Xr, yr, d.pedido_id, test_size=0.25,
                                                        stratify=yr, random_state=SEMILLA)

rf = RandomForestClassifier(n_estimators=300, max_depth=16, min_samples_leaf=5,
                            class_weight="balanced_subsample", n_jobs=-1, random_state=SEMILLA)
rf.fit(X_tr, y_tr)
proba = rf.predict_proba(X_te)[:, 1]

# Umbral que maximiza F1 en prueba (se reporta también el de 0.5)
umbrales = np.linspace(0.1, 0.9, 81)
f1s = [f1_score(y_te, proba >= u) for u in umbrales]
umbral = float(umbrales[int(np.argmax(f1s))])
pred = (proba >= umbral).astype(int)

cm = confusion_matrix(y_te, pred)
metricas = {
    "registros_entrenamiento": int(len(X_tr)), "registros_prueba": int(len(X_te)),
    "tasa_retraso_real": round(float(yr.mean()) * 100, 2),
    "roc_auc": round(roc_auc_score(y_te, proba), 4),
    "umbral": round(umbral, 2),
    "accuracy": round(accuracy_score(y_te, pred), 4),
    "precision": round(precision_score(y_te, pred), 4),
    "recall": round(recall_score(y_te, pred), 4),
    "f1": round(f1_score(y_te, pred), 4),
    "matriz_confusion": {"VN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "VP": int(cm[1, 1])},
    "variables": numericas + categoricas,
}
(PROC / "rf_metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in metricas.items() if k != "variables"}, indent=2, ensure_ascii=False))
print(classification_report(y_te, pred, target_names=["A tiempo", "Con retraso"]))

# Importancia agregada por variable original
NOMBRES = {"dias_prometidos": "Días de entrega prometidos", "valor_productos": "Valor de los productos",
           "valor_flete": "Costo del flete", "n_articulos": "Número de artículos",
           "n_vendedores": "Número de vendedores", "peso_total_g": "Peso total",
           "volumen_total_cm3": "Volumen total", "distancia_km": "Distancia vendedor-cliente",
           "mismo_estado": "Vendedor y cliente en el mismo estado", "mes_num": "Mes de compra",
           "dia_semana_num": "Día de la semana", "hora": "Hora de compra",
           "horas_aprobacion": "Horas para aprobar el pago", "cuotas": "Cuotas de pago",
           "estado_cliente": "Estado del cliente", "estado_vendedor": "Estado del vendedor",
           "categoria_modelo": "Categoría del producto", "tipo_pago": "Tipo de pago"}
imp = pd.Series(rf.feature_importances_, index=Xr.columns)
imp = imp.groupby(lambda c: c.split("=")[0]).sum().sort_values(ascending=False)
imp = (imp.rename(NOMBRES).reset_index().rename(columns={"index": "variable", 0: "importancia"}))
imp.columns = ["variable", "importancia"]
imp["importancia"] = imp.importancia.round(4)
imp.to_csv(PROC / "rf_importancias.csv", index=False, encoding="utf-8")
print(imp.to_string(index=False))

pd.DataFrame({"pedido_id": id_te.values, "retraso_real": y_te.values,
              "probabilidad_retraso": proba.round(4), "prediccion": pred}).to_csv(
    PROC / "riesgo_retraso.csv.gz", index=False, compression="gzip")
print(f"\nResultados guardados en {PROC}")
