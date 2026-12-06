# Sistema de Inteligencia Comercial · Olist (Brasil 2016-2018)

Análisis de ventas, productos, clientes, entregas y satisfacción de la base pública
*Brazilian E-Commerce Public Dataset by Olist* (Kaggle, ~100,000 pedidos).

## Contenido de la carpeta

```
Brazil/
├── datos/
│   ├── originales/            9 CSV originales de Kaggle
│   └── procesados/            tablas limpias, resultados de ML y contexto del chatbot
├── 01_preparar_datos.py       limpieza, integración de tablas y análisis exploratorio
├── 02_modelos_ml.py           K-Means (segmentación RFM) + Random Forest (retrasos)
├── 03_contexto_chatbot.py     resumen verificado que usa el chatbot + respuestas rápidas
├── 04_exportar_powerbi.py     modelo en estrella para Power BI
├── shared.py                  datos y lógica del chatbot que usa la app
├── app.py                     dashboard en Shiny (8 páginas + Analista IA)
├── powerbi/
│   ├── Olist_PowerBI.xlsx     modelo listo para importar en Power BI
│   ├── Medidas_DAX.dax        medidas del dashboard gerencial
│   └── Guia_PowerBI.md        paso a paso: relaciones, medidas y páginas
└── requirements.txt
```

Los datos de `datos/procesados` ya están generados: el dashboard funciona sin volver a correr los scripts.

## 1. Instalar dependencias

```bash
cd "Desktop/Prog Ciencia de datos/Brazil"
python3 -m venv .venv && source .venv/bin/activate      # opcional
pip install -r requirements.txt
```

## 2. Abrir el dashboard de Shiny

```bash
shiny run --reload --launch-browser app.py
```

Se abre en http://127.0.0.1:8000. Barra superior de navegación:

| Página | Qué muestra |
|---|---|
| Resumen General | KPIs, ingresos mensuales, mapa por estado, top categorías |
| Ventas | evolución, estacionalidad 2017 vs 2018, día × hora, métodos de pago |
| Productos | categorías por ingresos y unidades, precio vs volumen, tabla con % retraso |
| Clientes | segmentos K-Means (RFM), mapa de segmentos, codo/silueta, clientes por estado |
| Entregas | % retraso por mes, estado y categoría; Random Forest (métricas, importancias, matriz) |
| Satisfacción | calificaciones, efecto del retraso, problemas en reseñas negativas |
| Analista IA | chatbot Qwen3.5:4b con tarjetas de preguntas rápidas |
| Conclusiones | hallazgos y recomendaciones de negocio |

Los filtros de la barra lateral (año, región, estado) actualizan las gráficas.

## 3. Activar el chatbot (Qwen3.5:4b con Ollama)

```bash
ollama pull qwen3.5:4b     # una sola vez
ollama serve               # si Ollama no está abierto ya como app
```

- El chatbot solo conoce `datos/procesados/contexto_chatbot.md` (cifras verificadas de esta base) y
  tiene instrucciones de **rechazar preguntas ajenas a Olist**.
- Las tarjetas de preguntas rápidas envían la pregunta con un clic. Si Ollama no está activo,
  esas preguntas muestran una respuesta precalculada, así el panel nunca se queda sin respuesta.
- Para usar otro modelo o servidor: `OLLAMA_MODEL=qwen3:4b OLLAMA_URL=http://localhost:11434 shiny run app.py`

## 4. Power BI

Abre Power BI Desktop → *Obtener datos → Excel* → `powerbi/Olist_PowerBI.xlsx` y sigue
`powerbi/Guia_PowerBI.md` (relaciones, medidas DAX y diseño de 4 páginas).

## 5. Volver a generar todo (opcional)

```bash
python 01_preparar_datos.py
python 02_modelos_ml.py
python 03_contexto_chatbot.py
python 04_exportar_powerbi.py
```

## Definiciones

- **Ingresos**: precio de los productos + flete, sin pedidos cancelados ni "no disponibles".
- **Retraso**: pedido entregado después de la fecha estimada prometida al cliente.
- **Segmentos (K-Means, k=4)** sobre Recencia, log(Frecuencia) y log(Monto) estandarizados.
- **Random Forest**: 300 árboles, pesos balanceados, solo variables conocidas al comprar;
  evaluación con 25% de los pedidos entregados.
