"""Aplicación web interactiva UMT: Predictor de Retención y Conversión de Donantes.

Interfaz clínica sobria y ágil para Banco de Sangre / Unidad de Medicina Transfusional:
1. Listas en Cascada (e-Delphyn · solo Reposición) priorizadas por retorno y conversión.
2. Modo STOCK CRÍTICO (>50% retorno, Reposición y Altruista) con acceso rápido por grupo.
3. Actualización Mensual Incremental vía CSV y Simulador de Cierre Mensual (Modo Demo).

El seguimiento individual de llamadas se gestiona directamente en e-Delphyn.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src.call_manager import (
    construir_cartera_llamados,
    filtrar_lista_cascada,
    filtrar_stock_critico,
)
from src.config import (
    BLOOD_GROUPS_ORDER,
    CONVERSION_MODEL_PATH,
    CRITICAL_STOCK_DEFAULT_THRESHOLD,
    DB_PATH,
    DEFAULT_CUTOFF_DATE,
    RAW_DATA_DIR,
    REGULAR_CASCADE_LISTS,
    RETENTION_MODEL_PATH,
)
from src.data_generator import calcular_siguiente_mes_calendario
from src.database import load_table_from_sqlite
from src.ingestion import (
    OPTIONAL_INGESTION_FIELDS,
    REQUIRED_INGESTION_FIELDS,
    IngestionReport,
    MonthlySimulationResult,
    generar_csv_mensual_prueba,
    ingestar_dataframes_incrementales,
    leer_csv_flexible,
    simular_cierre_mensual,
    sugerir_mapeo_columnas,
)
from src.models import TrainedModelBundle, load_model_bundle
from src.ui_helpers import (
    aplicar_filtros_cascada,
    construir_column_config_donantes,
    construir_resumen_clinico_atenciones,
    construir_texto_trazabilidad_cierre,
    dataframe_a_csv_bytes,
    etiqueta_lista_legible,
    formatear_porcentaje,
    preparar_tabla_cascada_display,
    preparar_tabla_stock_critico_display,
    resumen_stock_critico_por_grupo,
)

# ---------------------------------------------------------------------------
# Configuración de página y tema visual clínico sobrio (Teal / Slate)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="UMT · Priorización de Donantes de Sangre",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Espaciado general limpio (tema base definido nativamente en .streamlit/config.toml) */
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.2rem;
        max-width: 1420px;
    }

    /* Encabezado clínico sobrio con alto contraste garantizado */
    .umt-header {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #0e7490;
        border-radius: 12px;
        padding: 1.05rem 1.35rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        flex-wrap: wrap;
    }
    .umt-header h1.umt-header-title {
        font-size: 1.4rem !important;
        font-weight: 700 !important;
        color: #0f172a !important;
        margin: 0 0 0.2rem 0 !important;
        padding: 0 !important;
        letter-spacing: -0.01em;
    }
    .umt-header p.umt-header-sub {
        font-size: 0.9rem !important;
        color: #334155 !important;
        margin: 0 !important;
    }
    .umt-status-pill {
        background-color: #ecfeff;
        color: #155e75 !important;
        border: 1px solid #a5f3fc;
        border-radius: 999px;
        padding: 0.35rem 0.85rem;
        font-size: 0.82rem;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Barra discreta de trazabilidad del último cierre / carga CSV */
    .umt-trace-bar {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 0.5rem 0.9rem;
        margin-bottom: 0.95rem;
        font-size: 0.84rem;
        color: #1e293b !important;
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }
    .umt-trace-bar span {
        color: #1e293b !important;
    }
    .umt-trace-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #0e7490;
        display: inline-block;
        flex-shrink: 0;
    }

    /* Tarjetas KPI integradas con alto contraste */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-top: 3px solid #0e7490;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] {
        font-size: 0.82rem !important;
        color: #334155 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] div,
    [data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        color: #0f172a !important;
        font-weight: 700 !important;
    }

    /* Pestañas limpias con contraste claro */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background-color: #ffffff;
        padding: 0.35rem;
        border-radius: 10px;
        border: 1px solid #cbd5e1;
        margin-bottom: 0.9rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 7px;
        padding: 0.45rem 1rem;
        font-weight: 600;
        color: #334155 !important;
    }
    .stTabs [data-baseweb="tab"] p {
        color: #334155 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ecfeff !important;
        color: #0e7490 !important;
    }
    .stTabs [aria-selected="true"] p {
        color: #0e7490 !important;
    }

    /* Alerta sobria para STOCK CRÍTICO */
    .stock-alert {
        background-color: #fef2f2;
        border: 1px solid #fca5a5;
        border-left: 4px solid #b91c1c;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.9rem;
        color: #7f1d1d !important;
        font-size: 0.88rem;
    }
    .stock-alert strong {
        color: #7f1d1d !important;
    }

    /* Tarjeta de criterios clínicos en sidebar */
    .clinical-card {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.85rem 0.95rem;
        font-size: 0.83rem;
        color: #1e293b !important;
        line-height: 1.5;
    }
    .clinical-card-title {
        font-size: 0.8rem;
        font-weight: 700;
        color: #0e7490 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.45rem;
    }
    .clinical-row {
        display: flex;
        justify-content: space-between;
        border-bottom: 1px dashed #cbd5e1;
        padding: 0.28rem 0;
        gap: 0.5rem;
    }
    .clinical-row:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }
    .clinical-key {
        color: #475569 !important;
    }
    .clinical-val {
        color: #0f172a !important;
        font-weight: 600;
        text-align: right;
    }

    /* Tarjeta de contexto de cascada y simulador demo */
    .section-note {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #0e7490;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.85rem;
        font-size: 0.88rem;
        color: #1e293b !important;
    }
    .section-note strong {
        color: #0f172a !important;
    }
    .demo-card {
        background-color: #f0f9ff;
        border: 1px solid #7dd3fc;
        border-left: 4px solid #0369a1;
        padding: 0.9rem 1.05rem;
        border-radius: 10px;
        margin-bottom: 0.85rem;
        color: #0c4a6e !important;
        font-size: 0.88rem;
    }
    .demo-card strong {
        color: #0c4a6e !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

FIELD_LABELS_ES: Dict[str, str] = {
    "donante_id": "ID Donante *",
    "telefono": "Teléfono *",
    "fecha_nacimiento": "Fecha de Nacimiento *",
    "grupo_sanguineo": "Grupo Sanguíneo *",
    "genero": "Género *",
    "sexo_biologico": "Sexo Biológico",
    "nivel_estudio": "Nivel de Estudio",
    "estado_elegibilidad_actual": "Estado de Elegibilidad",
    "preferencia_no_llamar": "Preferencia No Llamar",
    "atencion_id": "ID Atención",
    "fecha_atencion": "Fecha de Atención / Donación",
    "estado_atencion": "Estado de Atención (Aceptado/Rechazado)",
    "tipo_rechazo": "Tipo de Rechazo (Ninguno/Temporal/Definitivo)",
    "motivo_rechazo": "Motivo de Rechazo",
    "dias_diferimiento": "Días de Diferimiento",
    "tipo_donacion": "Tipo de Donación (Reposición/Altruista)",
}


# ---------------------------------------------------------------------------
# Capa de caché: modelos en recurso persistente y datos con invalidación rápida
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando motor predictivo...")
def cargar_modelos() -> Tuple[TrainedModelBundle, TrainedModelBundle]:
    """Carga una sola vez los modelos entrenados en memoria."""
    modelo_ret = load_model_bundle(RETENTION_MODEL_PATH)
    modelo_conv = load_model_bundle(CONVERSION_MODEL_PATH)
    return modelo_ret, modelo_conv


@st.cache_data(ttl=300, show_spinner="Leyendo base de donantes...")
def cargar_tablas_sqlite(
    db_path_str: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lee donantes, atenciones e historial desde SQLite."""
    path = Path(db_path_str)
    donantes = load_table_from_sqlite("donantes", db_path=path)
    atenciones = load_table_from_sqlite("atenciones", db_path=path)
    llamadas = load_table_from_sqlite("gestion_llamadas", db_path=path)
    return donantes, atenciones, llamadas


@st.cache_data(ttl=300, show_spinner="Calculando elegibilidad y priorización...")
def cargar_cartera_operativa(
    db_path_str: str,
    fecha_corte: date,
) -> pd.DataFrame:
    """Construye la cartera elegible, puntuada y filtrada para llamadas."""
    donantes, atenciones, llamadas = cargar_tablas_sqlite(db_path_str)
    modelo_ret, modelo_conv = cargar_modelos()
    return construir_cartera_llamados(
        donantes_df=donantes,
        atenciones_df=atenciones,
        llamadas_df=llamadas,
        fecha_corte=fecha_corte,
        modelo_retorno=modelo_ret,
        modelo_conversion=modelo_conv,
    )


@st.cache_data(ttl=300, show_spinner=False)
def obtener_csv_mensual_demo(
    db_path_str: str,
    fecha_max_iso: str,
) -> Tuple[str, bytes, date, date, int]:
    """Prepara en memoria un CSV mensual sintético de prueba sin modificar SQLite."""
    _ = fecha_max_iso
    return generar_csv_mensual_prueba(db_path=Path(db_path_str))


def _invalidar_cache_datos() -> None:
    """Limpia caché de datos tras una carga mensual CSV sin recargar los modelos."""
    st.cache_data.clear()


def _obtener_fecha_corte_sugerida(atenciones_df: pd.DataFrame) -> date:
    """Usa la fecha más reciente entre el corte por defecto y la última atención en BD."""
    if atenciones_df.empty or atenciones_df["fecha_atencion"].dropna().empty:
        return DEFAULT_CUTOFF_DATE
    max_fecha = max(atenciones_df["fecha_atencion"].dropna())
    return max(DEFAULT_CUTOFF_DATE, max_fecha)


# ---------------------------------------------------------------------------
# Componentes de interfaz
# ---------------------------------------------------------------------------
def _render_sidebar(fecha_sugerida: date) -> date:
    """Renderiza controles laterales y ficha concisa de criterios clínicos."""
    # Aplicar cualquier actualización pendiente ANTES de instanciar el widget
    fecha_pendiente = st.session_state.pop("pendiente_fecha_corte_operativa", None)
    if fecha_pendiente is not None:
        st.session_state["fecha_corte_operativa"] = fecha_pendiente
    elif "fecha_corte_operativa" not in st.session_state:
        st.session_state["fecha_corte_operativa"] = fecha_sugerida

    with st.sidebar:
        st.markdown("### Panel Operativo UMT")
        fecha_corte = st.date_input(
            "Fecha de corte operativa",
            key="fecha_corte_operativa",
            help="Fecha de referencia para evaluar elegibilidad clínica y listas activas.",
        )

        if st.button("🔄 Refrescar base y puntuaciones", width="stretch"):
            _invalidar_cache_datos()
            st.rerun()

        st.markdown("")
        st.markdown(
            """
            <div class="clinical-card">
                <div class="clinical-card-title">Criterios Clínicos Activos</div>
                <div class="clinical-row">
                    <span class="clinical-key">Edad habilitada</span>
                    <span class="clinical-val">17 a 70 años</span>
                </div>
                <div class="clinical-row">
                    <span class="clinical-key">Foco reconversión</span>
                    <span class="clinical-val">Hasta 60 años</span>
                </div>
                <div class="clinical-row">
                    <span class="clinical-key">Intervalo Masculino</span>
                    <span class="clinical-val">≥ 90 días (3m)</span>
                </div>
                <div class="clinical-row">
                    <span class="clinical-key">Intervalo Fem. / NB</span>
                    <span class="clinical-val">≥ 120 días (4m)</span>
                </div>
                <div class="clinical-row">
                    <span class="clinical-key">Listas en cascada</span>
                    <span class="clinical-val">Solo Reposición (≥4m)</span>
                </div>
                <div class="clinical-row">
                    <span class="clinical-key">STOCK CRÍTICO</span>
                    <span class="clinical-val">Todos &gt; 50% retorno</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Seguimiento de llamados gestionado directamente en e-Delphyn.")

    return fecha_corte


def _render_encabezado_y_trazabilidad(
    fecha_corte: date,
    fecha_max_bd: date,
) -> None:
    """Renderiza el encabezado clínico sobrio y la barra discreta de trazabilidad."""
    st.markdown(
        f"""
        <div class="umt-header">
            <div>
                <h1 class="umt-header-title">🩸 Predictor de Retención y Conversión de Donantes</h1>
                <p class="umt-header-sub">
                    Unidad de Medicina Transfusional (UMT) · Priorización clínica de listas e-Delphyn y respuesta ante quiebres de stock
                </p>
            </div>
            <div class="umt-status-pill">Corte activo: {fecha_corte.isoformat()}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    texto_traza = construir_texto_trazabilidad_cierre(
        ultimo_cierre=st.session_state.get("ultimo_cierre_simulado"),
        ultimo_reporte=st.session_state.get("ultimo_reporte_ingesta"),
        fecha_max_bd=fecha_max_bd,
    )
    st.markdown(
        f"""
        <div class="umt-trace-bar">
            <span class="umt-trace-dot"></span>
            <span>{texto_traza}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpis_globales(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    cartera_df: pd.DataFrame,
) -> None:
    """Muestra indicadores ejecutivos de la base ampliada y disponibilidad clínica."""
    en_cascada = filtrar_lista_cascada(cartera_df, lista_seleccionada="Todas")
    stock_crit = filtrar_stock_critico(
        cartera_df,
        umbral_retorno=CRITICAL_STOCK_DEFAULT_THRESHOLD,
        grupo_sanguineo="Todos",
    )
    en_foco = (
        int((en_cascada["foco_reconversion_activo"] == 1).sum())
        if not en_cascada.empty
        else 0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Base ampliada (donantes / atenciones)",
        f"{len(donantes_df):,} / {len(atenciones_df):,}",
        help="Total acumulado de donantes únicos y atenciones históricas en SQLite.",
    )
    c2.metric(
        "Elegibles en cascada (Reposición)",
        f"{len(en_cascada):,}",
        help="Donantes de Reposición habilitados (>=4 meses desde última donación) y contactables.",
    )
    c3.metric(
        "Disponibles STOCK CRÍTICO (>50%)",
        f"{len(stock_crit):,}",
        help="Donantes elegibles (Reposición y Altruista) con probabilidad de retorno mayor a 50%.",
    )
    c4.metric(
        "En foco reconversión (≤60 años)",
        f"{en_foco:,}",
        help="Donantes en listas de cascada dentro del tramo ideal de reconversión altruista.",
    )


def _render_tab_listas_cascada(
    cartera_df: pd.DataFrame,
    fecha_corte: date,
) -> None:
    """Pestaña 1: Listas en Cascada (e-Delphyn) exclusivamente para donantes de Reposición."""
    todas_cascada = filtrar_lista_cascada(cartera_df, lista_seleccionada="Todas")
    conteos_lista = todas_cascada["tramo_lista_cascada"].value_counts().to_dict()

    st.markdown(
        """
        <div class="section-note">
            <strong>Cascada de Reconversión (solo donantes de Reposición):</strong>
            prioriza a quienes donaron por reposición hace ≥ 4 meses para invitarlos a volver
            y convertirse en donantes altruistas. Pase el cursor sobre los encabezados de probabilidad
            para ver el detalle de cada indicador.
        </div>
        """,
        unsafe_allow_html=True,
    )

    opciones_lista = ["Todas"] + list(REGULAR_CASCADE_LISTS)

    def _formato_opcion_lista(codigo: str) -> str:
        if codigo == "Todas":
            return f"Todas las listas de Reposición ({len(todas_cascada):,})"
        return f"{etiqueta_lista_legible(codigo)} ({conteos_lista.get(codigo, 0):,})"

    with st.container(border=True):
        f1, f2, f3 = st.columns([2.2, 1.2, 1.8])
        lista_sel = f1.selectbox(
            "Lista en cascada (e-Delphyn · Reposición)",
            options=opciones_lista,
            format_func=_formato_opcion_lista,
        )
        grupo_sel = f2.selectbox(
            "Grupo sanguíneo",
            options=["Todos"] + list(BLOOD_GROUPS_ORDER),
            key="cascada_grupo",
        )
        busqueda = f3.text_input(
            "Buscar ID o teléfono",
            placeholder="Ej. DON-002485 o 0000 1234",
            key="cascada_busqueda",
        )
        solo_foco = st.checkbox(
            "Mostrar solo foco ideal de reconversión (hasta 60 años)",
            value=False,
            help="Al desmarcar, los elegibles entre 61 y 70 años aparecen señalados como fuera de foco.",
        )

    df_lista = filtrar_lista_cascada(cartera_df, lista_seleccionada=lista_sel)
    df_filtrado = aplicar_filtros_cascada(
        df=df_lista,
        grupo_sanguineo=grupo_sel,
        modalidad_previa="Reposición",
        solo_foco_reconversion=solo_foco,
        texto_busqueda=busqueda,
    )

    if df_filtrado.empty:
        st.info(
            "No se encontraron donantes elegibles para los filtros seleccionados. "
            "Pruebe ampliar la lista de cascada, el grupo sanguíneo o limpiar la búsqueda."
        )
        return

    col_info, col_dl = st.columns([3.2, 1.0])
    col_info.caption(
        f"Mostrando **{len(df_filtrado):,}** donantes de Reposición ordenados de mayor a menor "
        "probabilidad de retorno."
    )
    tabla_display = preparar_tabla_cascada_display(df_filtrado)
    col_dl.download_button(
        "⬇️ Descargar lista (CSV)",
        data=dataframe_a_csv_bytes(tabla_display),
        file_name=f"lista_cascada_{lista_sel}_{fecha_corte.isoformat()}.csv",
        mime="text/csv",
        width="stretch",
    )

    st.dataframe(
        tabla_display,
        width="stretch",
        hide_index=True,
        height=470,
        column_config=construir_column_config_donantes(list(tabla_display.columns)),
    )


def _render_tab_stock_critico(
    cartera_df: pd.DataFrame,
    fecha_corte: date,
) -> None:
    """Pestaña 2: STOCK CRÍTICO (>50% retorno, Reposición y Altruista) con acceso rápido por grupo."""
    st.markdown(
        """
        <div class="stock-alert">
            <strong>Modo STOCK CRÍTICO:</strong> Lista de acción rápida ante quiebre o baja crítica de
            inventario. Incluye a <strong>ambos tipos de donantes (Reposición y Altruista)</strong>
            clínicamente elegibles (edad ≤ 70 años, intervalo mínimo cumplido por género, sin preferencia
            de no llamar ni cita activa) con <strong>probabilidad de retorno superior al umbral
            seleccionado (por defecto &gt; 50%)</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        top_c1, top_c2 = st.columns([2.2, 1.1])
        umbral_pct = top_c1.slider(
            "Probabilidad mínima de retorno (estrictamente mayor a)",
            min_value=30,
            max_value=80,
            value=int(CRITICAL_STOCK_DEFAULT_THRESHOLD * 100),
            step=5,
            format="%d%%",
            help="Por defecto muestra exclusivamente donantes con probabilidad de retorno > 50%.",
        )
        umbral_prob = umbral_pct / 100.0

        df_critico_todos = filtrar_stock_critico(
            cartera_df=cartera_df,
            umbral_retorno=umbral_prob,
            grupo_sanguineo="Todos",
        )
        conteos_grp = resumen_stock_critico_por_grupo(df_critico_todos)
        opciones_grp = ["Todos"] + list(BLOOD_GROUPS_ORDER)

        grupo_sel = st.pills(
            "Acceso rápido por grupo sanguíneo (conteo disponible > umbral)",
            options=opciones_grp,
            default="Todos",
            selection_mode="single",
            format_func=lambda g: f"{g} ({conteos_grp.get(g, 0):,})",
            key="critico_grupo_pills",
        )
        grupo_crit = grupo_sel or "Todos"

        df_critico = (
            df_critico_todos
            if grupo_crit == "Todos"
            else df_critico_todos[df_critico_todos["grupo_sanguineo"] == grupo_crit]
            .reset_index(drop=True)
        )
        tabla_crit_display = preparar_tabla_stock_critico_display(df_critico)

        top_c2.write("")
        top_c2.download_button(
            f"⬇️ Descargar STOCK CRÍTICO · {grupo_crit} (CSV)",
            data=dataframe_a_csv_bytes(tabla_crit_display),
            file_name=f"stock_critico_{grupo_crit}_{umbral_pct}pct_{fecha_corte.isoformat()}.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
            disabled=df_critico.empty,
        )

    if df_critico.empty:
        st.warning(
            f"No hay donantes elegibles y contactables con probabilidad de retorno mayor a {umbral_pct}% "
            f"para el grupo sanguíneo '{grupo_crit}'. Puede seleccionar 'Todos' o ajustar el umbral."
        )
        return

    k1, k2, k3 = st.columns(3)
    k1.metric("Donantes listos para llamar", f"{len(df_critico):,}")
    k2.metric(
        "Retorno estimado promedio",
        formatear_porcentaje(float(df_critico["prob_retorno"].mean())),
    )
    k3.metric(
        "En foco reconversión (≤60a)",
        f"{int((df_critico['foco_reconversion_activo'] == 1).sum()):,}",
    )

    st.dataframe(
        tabla_crit_display,
        width="stretch",
        hide_index=True,
        height=470,
        column_config=construir_column_config_donantes(list(tabla_crit_display.columns)),
    )


def _render_reporte_ingesta(reporte: IngestionReport) -> None:
    """Muestra el resumen estructurado de la última actualización mensual de CSV."""
    st.success(
        f"Actualización completada sobre **{reporte.archivos_procesados}** archivo(s) "
        f"({reporte.filas_leidas:,} filas procesadas). Base ampliada actual: "
        f"**{reporte.total_donantes_bd:,}** donantes y **{reporte.total_atenciones_bd:,}** atenciones."
    )
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Donantes nuevos", f"{reporte.donantes_nuevos:,}")
    r2.metric("Atenciones nuevas", f"{reporte.atenciones_nuevas:,}")
    r3.metric(
        "Donantes omitidos (duplic.)",
        f"{reporte.donantes_omitidos_duplicado:,}",
        delta=(
            f"{reporte.donantes_actualizados:,} actualizados"
            if reporte.donantes_actualizados
            else None
        ),
    )
    r4.metric("Atenciones omitidas (duplic.)", f"{reporte.atenciones_omitidas_duplicado:,}")
    r5.metric("Filas con error", f"{reporte.filas_con_error:,}")

    if reporte.errores:
        with st.expander(
            f"⚠️ Detalle de {len(reporte.errores)} fila(s) omitida(s) por formato/validación",
            expanded=True,
        ):
            st.dataframe(
                reporte.errores_como_dataframe(),
                width="stretch",
                hide_index=True,
            )


def _render_bloque_simulador_mensual(atenciones_df: pd.DataFrame) -> None:
    """Renderiza la tarjeta del Simulador de Cierre Mensual (Modo Demo / Pruebas)."""
    fecha_max_bd = _obtener_fecha_corte_sugerida(atenciones_df)
    prox_ini, prox_fin = calcular_siguiente_mes_calendario(fecha_max_bd)
    prox_mes_str = f"{prox_ini.year:04d}-{prox_ini.month:02d}"

    st.markdown(
        f"""
        <div class="demo-card">
            <strong>🧪 Simulador de Cierre Mensual (Modo Demo / Pruebas)</strong><br/>
            Pruebe la actualización incremental y el cambio dinámico en las
            <strong>Listas en Cascada</strong> y <strong>STOCK CRÍTICO (&gt;50%)</strong> sin
            necesitar una exportación real de e-Delphyn.<br/>
            Próximo mes calendario disponible: <strong>{prox_mes_str}</strong>
            ({prox_ini.isoformat()} a {prox_fin.isoformat()} · ~800–900 atenciones sintéticas).
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "ultimo_cierre_simulado" in st.session_state:
        sim: MonthlySimulationResult = st.session_state["ultimo_cierre_simulado"]
        st.success(
            f"Cierre simulado **{sim.mes_etiqueta}** incorporado a la base ampliada "
            f"(nueva fecha de corte: **{sim.fecha_fin_mes.isoformat()}**)."
        )
        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Mes simulado", sim.mes_etiqueta)
        sm2.metric("Atenciones agregadas", f"{sim.reporte_ingesta.atenciones_nuevas:,}")
        sm3.metric(
            "Nuevos vs. Retornos",
            f"{sim.donantes_nuevos_en_lote:,} / {sim.retornos_existentes_en_lote:,}",
            help="Donantes nuevos incorporados / donantes existentes que retornaron cumpliendo intervalo.",
        )
        sm4.metric("Nueva fecha de corte", sim.fecha_fin_mes.isoformat())

    b1, b2 = st.columns([1.4, 1.4])
    ejecutar_sim = b1.button(
        f"🗓️ Simular cierre del mes siguiente ({prox_mes_str})",
        type="primary",
        width="stretch",
        help="Genera ~800–900 atenciones del mes siguiente y las anexa a SQLite y respaldos.",
    )

    nombre_csv_demo, bytes_csv_demo, _, _, n_filas_demo = obtener_csv_mensual_demo(
        str(DB_PATH), fecha_max_bd.isoformat()
    )
    b2.download_button(
        f"⬇️ Descargar CSV mensual de prueba ({prox_mes_str} · {n_filas_demo:,} filas)",
        data=bytes_csv_demo,
        file_name=nombre_csv_demo,
        mime="text/csv",
        width="stretch",
        help="Descarga un CSV sintético compatible con e-Delphyn SIN modificar la base actual.",
    )

    if ejecutar_sim:
        with st.spinner(f"Simulando cierre mensual {prox_mes_str} e incorporando a SQLite..."):
            resultado_sim = simular_cierre_mensual(
                db_path=DB_PATH,
                actualizar_respaldos=True,
                raw_output_dir=RAW_DATA_DIR,
            )
        st.session_state["ultimo_cierre_simulado"] = resultado_sim
        st.session_state["ultimo_reporte_ingesta"] = resultado_sim.reporte_ingesta
        st.session_state["pendiente_fecha_corte_operativa"] = resultado_sim.fecha_fin_mes
        _invalidar_cache_datos()
        st.rerun()


def _render_tab_actualizacion_mensual(
    atenciones_df: pd.DataFrame,
    cartera_df: pd.DataFrame,
    fecha_corte: date,
) -> None:
    """Pestaña 3: Simulador de Cierre Mensual, Actualización CSV (e-Delphyn) y Resumen."""
    _render_bloque_simulador_mensual(atenciones_df)

    st.divider()
    st.subheader("Actualización Mensual Incremental desde e-Delphyn (CSV)")
    st.caption(
        "Cargue uno o varios archivos CSV mensuales exportados desde e-Delphyn para anexarlos "
        "a la base de datos ampliada (`donantes_umt.db`). Los donantes y atenciones ya existentes "
        "se deduplican automáticamente y las listas y STOCK CRÍTICO se refrescan al instante."
    )

    if "ultimo_reporte_ingesta" in st.session_state:
        _render_reporte_ingesta(st.session_state["ultimo_reporte_ingesta"])

    with st.container(border=True):
        modo_origen = st.radio(
            "Origen de los archivos CSV mensuales",
            options=["Subir uno o más archivos CSV", "Indicar ruta local de archivo o carpeta CSV"],
            horizontal=True,
        )

        fuentes_cargadas: List[Tuple[str, pd.DataFrame]] = []

        if modo_origen == "Subir uno o más archivos CSV":
            archivos = st.file_uploader(
                "Seleccionar uno o varios archivos CSV mensuales (.csv)",
                type=["csv"],
                accept_multiple_files=True,
            )
            if archivos:
                for arch in archivos:
                    try:
                        df_leido = leer_csv_flexible(arch.getvalue())
                        fuentes_cargadas.append((arch.name, df_leido))
                    except Exception as exc:
                        st.error(f"No se pudo leer '{arch.name}': {exc}")
        else:
            ruta_texto = st.text_input(
                "Ruta local de un archivo .csv o carpeta con CSV mensuales",
                placeholder=r"Ej. D:\Proyectos\predictor-donantes\data\raw\mensual_2027_01.csv",
            )
            if ruta_texto.strip():
                ruta = Path(ruta_texto.strip())
                if not ruta.exists():
                    st.warning(f"La ruta indicada no existe: `{ruta}`")
                elif ruta.is_dir():
                    for csv_file in sorted(ruta.glob("*.csv")):
                        try:
                            fuentes_cargadas.append((csv_file.name, leer_csv_flexible(csv_file)))
                        except Exception as exc:
                            st.error(f"Error leyendo '{csv_file.name}': {exc}")
                elif ruta.suffix.lower() == ".csv":
                    try:
                        fuentes_cargadas.append((ruta.name, leer_csv_flexible(ruta)))
                    except Exception as exc:
                        st.error(f"Error leyendo '{ruta.name}': {exc}")
                else:
                    st.warning("Indique un archivo `.csv` o una carpeta con archivos `.csv`.")

        if fuentes_cargadas:
            total_filas_preview = sum(len(df) for _, df in fuentes_cargadas)
            st.info(
                f"Listos **{len(fuentes_cargadas)}** archivo(s) con **{total_filas_preview:,}** filas totales "
                f"({', '.join(n for n, _ in fuentes_cargadas)})."
            )

            cols_csv = list(fuentes_cargadas[0][1].columns)
            sugerido = sugerir_mapeo_columnas(cols_csv)
            cols_opc = ["(No incluir)"] + cols_csv

            with st.expander("⚙️ Mapeo flexible de columnas CSV (autodetectado)", expanded=True):
                st.caption(
                    "Los campos con asterisco (*) son obligatorios. Si el CSV incluye "
                    "`Fecha de Atención / Donación`, las nuevas atenciones se anexarán y "
                    "actualizarán la elegibilidad de cada donante."
                )
                mapeo_usuario: Dict[str, Optional[str]] = {}

                req_cols = st.columns(3)
                for idx, campo in enumerate(REQUIRED_INGESTION_FIELDS):
                    default_col = sugerido.get(campo)
                    default_idx = cols_csv.index(default_col) if default_col in cols_csv else 0
                    mapeo_usuario[campo] = req_cols[idx % 3].selectbox(
                        FIELD_LABELS_ES[campo],
                        options=cols_csv,
                        index=default_idx,
                        key=f"map_req_{campo}",
                    )

                opt_cols = st.columns(3)
                for idx, campo in enumerate(OPTIONAL_INGESTION_FIELDS):
                    default_col = sugerido.get(campo)
                    default_idx = (
                        cols_opc.index(default_col) if default_col in cols_opc else 0
                    )
                    sel = opt_cols[idx % 3].selectbox(
                        FIELD_LABELS_ES[campo],
                        options=cols_opc,
                        index=default_idx,
                        key=f"map_opt_{campo}",
                    )
                    mapeo_usuario[campo] = None if sel == "(No incluir)" else sel

            actualizar_respaldos = st.checkbox(
                "Actualizar también los archivos planos de respaldo en `data/raw/` (CSV y Parquet)",
                value=True,
            )

            if st.button("📥 Incorporar CSV(s) a la base de datos ampliada", type="primary"):
                reporte = ingestar_dataframes_incrementales(
                    fuentes=fuentes_cargadas,
                    mapeo_columnas=mapeo_usuario,
                    db_path=DB_PATH,
                    actualizar_respaldos=actualizar_respaldos,
                    raw_output_dir=RAW_DATA_DIR,
                    fecha_referencia_estado=fecha_corte,
                )
                st.session_state["ultimo_reporte_ingesta"] = reporte
                st.session_state.pop("ultimo_cierre_simulado", None)
                _invalidar_cache_datos()
                st.rerun()

    st.divider()
    st.subheader("Resumen Operacional de la Base Ampliada")

    salud = construir_resumen_clinico_atenciones(atenciones_df)
    st.markdown("**Indicadores clínicos de atenciones (Aceptadas vs. Rechazadas)**")
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric(
        "Atenciones Aceptadas",
        formatear_porcentaje(salud["pct_aceptadas"]),
        delta=f"{salud['aceptadas']:,} de {salud['total']:,}",
        delta_color="off",
    )
    sc2.metric(
        "Atenciones Rechazadas / Diferidas",
        formatear_porcentaje(salud["pct_rechazadas"]),
        delta=f"{salud['rechazadas']:,} atenciones",
        delta_color="off",
    )
    sc3.metric(
        "Rechazos Temporales",
        formatear_porcentaje(salud["pct_temporales_total"]),
        delta=f"{salud['temporales']:,} ({formatear_porcentaje(salud['pct_temporales_rechazos'])} de rechazos)",
        delta_color="off",
    )
    sc4.metric(
        "Rechazos Definitivos",
        formatear_porcentaje(salud["pct_definitivos_total"]),
        delta=f"{salud['definitivos']:,} ({formatear_porcentaje(salud['pct_definitivos_rechazos'])} de rechazos)",
        delta_color="off",
    )

    en_cascada = filtrar_lista_cascada(cartera_df, lista_seleccionada="Todas")
    stock_crit = filtrar_stock_critico(
        cartera_df,
        umbral_retorno=CRITICAL_STOCK_DEFAULT_THRESHOLD,
        grupo_sanguineo="Todos",
    )

    st.markdown("")
    r1, r2 = st.columns(2)
    with r1:
        st.markdown("**Candidatos habilitados por lista de cascada (Reposición)**")
        resumen_listas = pd.DataFrame(
            [
                {
                    "Lista en Cascada": etiqueta_lista_legible(lista),
                    "Donantes Disponibles": int(
                        (en_cascada["tramo_lista_cascada"] == lista).sum()
                    ),
                }
                for lista in REGULAR_CASCADE_LISTS
            ]
        )
        st.dataframe(resumen_listas, width="stretch", hide_index=True)

    with r2:
        st.markdown("**Disponibilidad por grupo sanguíneo (Cascada y STOCK CRÍTICO >50%)**")
        resumen_grupos = pd.DataFrame(
            [
                {
                    "Grupo": g,
                    "En Cascada": int((en_cascada["grupo_sanguineo"] == g).sum()),
                    "STOCK CRÍTICO (>50%)": int((stock_crit["grupo_sanguineo"] == g).sum()),
                }
                for g in BLOOD_GROUPS_ORDER
            ]
        )
        st.dataframe(resumen_grupos, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Punto de entrada principal
# ---------------------------------------------------------------------------
def main() -> None:
    """Renderiza la aplicación principal multipestaña de gestión UMT."""
    if not DB_PATH.exists():
        st.error(
            f"No se encontró la base de datos en `{DB_PATH}`. "
            "Ejecute primero `python main_generate.py` para generar los datos."
        )
        return

    if not RETENTION_MODEL_PATH.exists() or not CONVERSION_MODEL_PATH.exists():
        st.error(
            "No se encontraron los modelos entrenados en `models/`. "
            "Ejecute primero `python main_train.py`."
        )
        return

    db_path_str = str(DB_PATH)
    donantes_df, atenciones_df, _ = cargar_tablas_sqlite(db_path_str)
    fecha_sugerida = _obtener_fecha_corte_sugerida(atenciones_df)
    fecha_corte = _render_sidebar(fecha_sugerida)

    _render_encabezado_y_trazabilidad(fecha_corte, fecha_sugerida)

    cartera_df = cargar_cartera_operativa(db_path_str, fecha_corte)

    _render_kpis_globales(donantes_df, atenciones_df, cartera_df)

    tab_cascada, tab_critico, tab_carga = st.tabs(
        [
            "📞 Listas en Cascada (e-Delphyn)",
            "🚨 STOCK CRÍTICO",
            "📥 Actualización Mensual CSV (e-Delphyn)",
        ]
    )

    with tab_cascada:
        _render_tab_listas_cascada(cartera_df, fecha_corte)

    with tab_critico:
        _render_tab_stock_critico(cartera_df, fecha_corte)

    with tab_carga:
        _render_tab_actualizacion_mensual(atenciones_df, cartera_df, fecha_corte)


if __name__ == "__main__":
    main()
