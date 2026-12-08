# Predictor de Retención y Conversión de Donantes de Sangre (UMT)

Sistema 100% en Python diseñado para Unidades de Medicina Transfusional (UMT) y Bancos de Sangre. Combina reglas clínicas estrictas de Medicina Transfusional con modelos estadísticos calibrados para priorizar la reconversión de donantes de reposición hacia donación altruista y acelerar la respuesta ante quiebres de inventario.

---

## 1. Propósito del Sistema

- **Optimización de Listas en Cascada (*e-Delphyn*):** organiza automáticamente a los donantes de **Reposición** elegibles en sus tramos operativos (`4to_mes`, `4to_mes_rellamado`, `5to_mes`, `5to_mes_rellamado`, `8vo_mes`, `8vo_mes_rellamado`), priorizándolos de mayor a menor **probabilidad de retorno** y mostrando su **estimación de conversión a altruista** directamente junto al teléfono.
- **Respuesta Rápida ante Quiebres (`STOCK CRÍTICO > 50%`):** genera una lista inmediata con filtro por grupo sanguíneo y descarga CSV que reúne a donantes elegibles de **Reposición y Altruista** con probabilidad estimada de retorno estrictamente superior al 50%, ordenados para maximizar el éxito del llamado telefónico.
- **Auditoría Clínica de la Cohorte:** resume la salud de la base ampliada (porcentaje de atenciones aceptadas vs. rechazadas, desglose entre diferimientos temporales y exclusiones definitivas, y disponibilidad por grupo sanguíneo).

---

## 2. Reglas Clínicas Implementadas (`src/domain_rules.py`)

Todas las reglas se aplican de forma centralizada tanto en la generación de datos, la ingesta mensual CSV, la puntuación predictiva y las vistas de Streamlit:

- **Intervalo mínimo entre donaciones efectivas (criterio hematológico por género):**
  - Género **Masculino** (incluye hombres trans): mínimo **3 meses (90 días)**.
  - Género **Femenino** y **No binario**: mínimo **4 meses (120 días)**.
  - Ningún donante que haya donado hace menos de su intervalo mínimo aparece disponible en listas regulares ni en `STOCK CRÍTICO`.
  - En las listas regulares en cascada (`4to_mes`, `5to_mes`, `8vo_mes` y re-llamados) se exige además un mínimo de **4 meses (120 días)** desde la última donación efectiva.
- **Límite etario de donación:**
  - Edad habilitada para donar: **17 a 70 años** (inclusive).
  - Ninguna persona mayor de **70 años** ni con exclusión médica/serológica permanente (`Excluido_Definitivo`) es aceptada ni aparece como candidata a llamado.
- **Foco de reconversión altruista:**
  - El tramo objetivo prioritario para reconversión a altruista es **hasta los 60 años** (`Foco reconversión (≤60a)`).
  - Entre **61 y 70 años**, los donantes elegibles pueden continuar donando pero se señalizan explícitamente como `Fuera de foco reconversión (>60a)`.
- **Alcance de la conversión altruista y exclusiones operativas:**
  - La probabilidad de conversión a altruista aplica **exclusivamente a donantes de Reposición**; quienes ya donan en modalidad `Altruista` se muestran explícitamente como `Ya es Altruista` (sin porcentaje de conversión).
  - Se excluyen automáticamente donantes con diferimiento temporal vigente, `preferencia_no_llamar = True` o `Cita_Agendada` activa.

---

## 3. Flujo Operativo Mensual (Integración con e-Delphyn)

El registro individual de gestiones telefónicas se realiza directamente en **e-Delphyn**. El ciclo mensual de actualización en esta aplicación sigue 3 pasos:

1. **Exportación desde e-Delphyn:** descargar el o los archivos CSV mensuales de atenciones/donantes.
2. **Carga Incremental Deduplicada (Pestaña *Actualización Mensual CSV*):** subir uno o varios CSV (o indicar una ruta local), revisar el mapeo flexible autodetectado de columnas e incorporarlos a la base ampliada (`data/db/donantes_umt.db`) y respaldos planos (`data/raw/`). El motor (`src/ingestion.py`) omite duplicados por `donante_id`, `atencion_id` y clave clínica natural `(donante_id, fecha_atencion)`, recalcula el estado de elegibilidad y reporta cualquier fila con error de formato o regla clínica.
3. **Priorización y Acción Telefónica:** las tablas de **Listas en Cascada (Reposición)** y **STOCK CRÍTICO (>50%)** se refrescan automáticamente para priorizar llamados y exportar listas en CSV compatibles con Excel.

### Simulador de Cierre Mensual (Modo Demo / Pruebas)

Dentro de la pestaña **Actualización Mensual CSV (*e-Delphyn*)** se incluye un bloque interactivo para probar la evolución mes a mes sin requerir exportaciones reales:

- **`Simular cierre del mes siguiente`:** avanza automáticamente 1 mes calendario desde la última fecha registrada en SQLite, genera un lote sintético realista (~800–900 atenciones combinando donantes nuevos y retornos que ya cumplieron su intervalo de 90/120 días y límite ≤70 años), lo ingesta a través del pipeline deduplicado y refresca de inmediato las listas en cascada, `STOCK CRÍTICO (>50%)` y la fecha de corte operativa.
- **`Descargar CSV mensual de prueba`:** genera en memoria un archivo CSV sintético compatible con *e-Delphyn* **sin modificar la base de datos**, permitiendo probar manualmente el cargador de archivos y el mapeo de columnas.

---

## 4. Arquitectura del Proyecto

```text
predictor-donantes/
├── app.py                   # Aplicación web multipestaña en Streamlit (interfaz UMT)
├── main_generate.py         # Generación de cohorte sintética (4 años, ~40.000 atenciones)
├── main_train.py            # Entrenamiento, validación temporal y persistencia de modelos
├── requirements.txt         # Dependencias Python del proyecto
├── data/
│   ├── db/donantes_umt.db   # Base relacional SQLite ampliada (donantes, atenciones, gestion_llamadas)
│   └── raw/                 # Respaldos planos en CSV y Parquet
├── models/                  # Modelos calibrados (.joblib) y resumen de métricas (.json)
├── src/
│   ├── config.py            # Constantes clínicas, distribuciones Chile, horizontes y parámetros ML
│   ├── domain_rules.py      # Reglas clínicas puras de elegibilidad, intervalos y cascada
│   ├── data_generator.py    # Simulador longitudinal sintético
│   ├── database.py          # Esquema SQLite y persistencia parametrizada + CSV/Parquet
│   ├── features.py          # Ingeniería de variables libre de data leakage temporal
│   ├── models.py            # Entrenamiento calibrado (LogReg / HistGradientBoosting) y score_donantes
│   ├── call_manager.py      # Cartera operativa de listas en cascada y STOCK CRÍTICO
│   ├── ingestion.py         # Ingesta mensual incremental de CSV con deduplicación y validación
│   └── ui_helpers.py        # Formateo visual, tooltips (column_config), filtros y resumen clínico
└── tests/
    ├── test_domain_rules.py # Pruebas de reglas clínicas, invariantes y persistencia
    ├── test_models.py       # Pruebas de no-leakage, calibración, puntuación y guardas clínicas
    ├── test_call_manager.py # Pruebas de cascada (solo Reposición), STOCK CRÍTICO y tooltips UI
    └── test_ingestion.py    # Pruebas E2E de carga mensual CSV, deduplicación y exclusiones
```

### Comandos de Ejecución

1. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Generar la base sintética inicial (SQLite + CSV/Parquet):**
   ```bash
   python main_generate.py
   ```
3. **Entrenar y actualizar los modelos predictivos (`models/`):**
   ```bash
   python main_train.py
   ```
4. **Iniciar la aplicación web interactiva en Streamlit:**
   ```bash
   streamlit run app.py
   ```
5. **Ejecutar la suite completa de pruebas unitarias:**
   ```bash
   pytest -v
   ```

---

## 5. Nota Metodológica

El conjunto de datos inicial incluido en el proyecto corresponde a una **simulación longitudinal sintética de 4 años (`2023–2026`) con ~40.000 atenciones totales (~10.000 atenciones/año)** construida con parámetros epidemiológicos y clínicos realistas de Chile (distribución de grupos sanguíneos, proporciones de aceptación/rechazo temporal y definitivo, estructura demográfica y diversidad de género, y teléfonos ficticios `+56 9 0000 XXXX`). **No contiene datos de personas reales** y ha sido diseñada exclusivamente con fines de análisis, validación de arquitectura y apoyo a la gestión operativa en Medicina Transfusional.
