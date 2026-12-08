"""Utilidades de formateo visual, filtros interactivos y exportación CSV para Streamlit.

Mantiene la presentación desacoplada de las reglas clínicas, la ingesta y el
motor predictivo: formatea porcentajes legibles, badges sencillos, tablas listas
para operación diaria en UMT y descarga CSV compatible con Excel.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, Final, Optional, Sequence

import pandas as pd
import streamlit as st

from src.config import (
    BLOOD_GROUPS_ORDER,
    CASCADE_LIST_LABELS,
    CONVERSION_BAND_HIGH,
    CONVERSION_BAND_MEDIUM,
    CONVERSION_HORIZON_DAYS,
    RETENTION_BAND_HIGH,
    RETENTION_BAND_MEDIUM,
    RETENTION_HORIZON_DAYS,
)

DONOR_TABLE_COLUMN_HELP: Final[Dict[str, str]] = {
    "Prob. Retorno": (
        f"Probabilidad estimada de que la persona vuelva a acercarse a donar dentro de "
        f"los próximos {RETENTION_HORIZON_DAYS} días, sin importar si lo hace por "
        f"reposición o de forma altruista."
    ),
    "Nivel Retorno": (
        f"Clasificación orientativa del retorno esperado: "
        f"Alta (≥ {int(RETENTION_BAND_HIGH * 100)}%), "
        f"Media ({int(RETENTION_BAND_MEDIUM * 100)}% a {RETENTION_BAND_HIGH * 100 - 0.1:.1f}%) "
        f"y Baja (< {int(RETENTION_BAND_MEDIUM * 100)}%)."
    ),
    "Prob. Conversión Altruista": (
        f"Aplica solo a donantes de Reposición: indica la probabilidad estimada de "
        f"adoptar la modalidad altruista en el tiempo (horizonte de {CONVERSION_HORIZON_DAYS} días), "
        f"lo cual es distinto a volver a donar por reposición. Quienes ya donan como Altruista "
        f"se muestran como 'Ya es Altruista'."
    ),
    "Nivel Conversión": (
        f"Clasificación orientativa de conversión altruista para donantes de Reposición: "
        f"Alta (≥ {int(CONVERSION_BAND_HIGH * 100)}%), "
        f"Media ({int(CONVERSION_BAND_MEDIUM * 100)}% a {CONVERSION_BAND_HIGH * 100 - 0.1:.1f}%) "
        f"y Baja (< {int(CONVERSION_BAND_MEDIUM * 100)}%). Quienes ya donan de forma altruista "
        f"se identifican como 'Ya es Altruista'."
    ),
    "Foco Reconversión": (
        "El foco ideal de reconversión a altruista es hasta los 60 años. Entre 61 y 70 años "
        "la persona sigue siendo elegible para donar si cumple requisitos clínicos."
    ),
}


def formatear_porcentaje(probabilidad: float) -> str:
    """Convierte una probabilidad en [0, 1] a porcentaje legible (ej. `60.9%`)."""
    if pd.isna(probabilidad):
        return "0.0%"
    return f"{float(probabilidad) * 100.0:.1f}%"


def formatear_conversion_altruista(probabilidad: Any, modalidad_previa: Any) -> str:
    """Formatea la conversión altruista: porcentaje para Reposición y 'Ya es Altruista' si ya lo es."""
    if str(modalidad_previa) == "Altruista" or pd.isna(probabilidad):
        return "Ya es Altruista"
    return formatear_porcentaje(float(probabilidad))


def etiqueta_lista_legible(codigo_lista: str) -> str:
    """Traduce un código interno de lista de cascada a nombre amigable en español."""
    return CASCADE_LIST_LABELS.get(codigo_lista, codigo_lista)


def formatear_badge_nivel(nivel: str) -> str:
    """Agrega un indicador visual sencillo para etiquetas Alta / Media / Baja / Ya es Altruista."""
    iconos = {
        "Alta": "🟢 Alta",
        "Media": "🟡 Media",
        "Baja": "⚪ Baja",
        "Ya es Altruista": "💙 Ya es Altruista",
    }
    return iconos.get(nivel, nivel)


def formatear_dias_donacion(valor: Any) -> str:
    """Formatea los días transcurridos desde la última donación efectiva."""
    if valor is None or pd.isna(valor):
        return "Sin donación previa"
    return f"{int(valor)} días"


def aplicar_filtros_cascada(
    df: pd.DataFrame,
    grupo_sanguineo: str = "Todos",
    modalidad_previa: str = "Todas",
    solo_foco_reconversion: bool = False,
    texto_busqueda: str = "",
) -> pd.DataFrame:
    """Aplica los filtros interactivos de la pestaña de Listas en Cascada."""
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)

    if grupo_sanguineo != "Todos":
        mask &= df["grupo_sanguineo"] == grupo_sanguineo

    if modalidad_previa != "Todas":
        mask &= df["modalidad_previa"] == modalidad_previa

    if solo_foco_reconversion:
        mask &= df["foco_reconversion_activo"] == 1

    consulta = texto_busqueda.strip().lower()
    if consulta:
        mask_id = (
            df["donante_id"].astype(str).str.lower().str.contains(consulta, regex=False)
        )
        mask_tel = (
            df["telefono"].astype(str).str.lower().str.contains(consulta, regex=False)
        )
        mask &= mask_id | mask_tel

    return df[mask].reset_index(drop=True)


def preparar_tabla_cascada_display(df: pd.DataFrame) -> pd.DataFrame:
    """Prepara la tabla priorizada de Listas en Cascada lista para el equipo UMT.

    Ubica la probabilidad de retorno (%) y conversión altruista (%) inmediatamente
    junto al teléfono para acelerar la gestión diaria en e-Delphyn.
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "ID Donante",
                "Teléfono",
                "Prob. Retorno",
                "Nivel Retorno",
                "Prob. Conversión Altruista",
                "Nivel Conversión",
                "Grupo",
                "Edad",
                "Género",
                "Modalidad Previa",
                "Días Últ. Donación",
                "Lista Cascada",
                "Foco Reconversión",
            ]
        )

    return pd.DataFrame(
        {
            "ID Donante": df["donante_id"],
            "Teléfono": df["telefono"],
            "Prob. Retorno": df["prob_retorno"].map(formatear_porcentaje),
            "Nivel Retorno": df["etiqueta_retorno"].map(formatear_badge_nivel),
            "Prob. Conversión Altruista": [
                formatear_conversion_altruista(p, m)
                for p, m in zip(df["prob_conversion_altruista"], df["modalidad_previa"])
            ],
            "Nivel Conversión": df["etiqueta_conversion"].map(formatear_badge_nivel),
            "Grupo": df["grupo_sanguineo"],
            "Edad": df["edad_actual"].astype(int),
            "Género": df["genero"],
            "Modalidad Previa": df["modalidad_previa"],
            "Días Últ. Donación": df["recencia_ultima_donacion_dias"].map(
                formatear_dias_donacion
            ),
            "Lista Cascada": df["tramo_lista_cascada"].map(etiqueta_lista_legible),
            "Foco Reconversión": df["foco_reconversion_texto"],
        }
    )


def preparar_tabla_stock_critico_display(df: pd.DataFrame) -> pd.DataFrame:
    """Prepara la tabla enfocada en acción rápida para momentos de STOCK CRÍTICO."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "ID Donante",
                "Teléfono",
                "Prob. Retorno",
                "Prob. Conversión Altruista",
                "Grupo",
                "Edad",
                "Días Últ. Donación",
                "Modalidad Previa",
                "Foco Reconversión",
            ]
        )

    return pd.DataFrame(
        {
            "ID Donante": df["donante_id"],
            "Teléfono": df["telefono"],
            "Prob. Retorno": df["prob_retorno"].map(formatear_porcentaje),
            "Prob. Conversión Altruista": [
                formatear_conversion_altruista(p, m)
                for p, m in zip(df["prob_conversion_altruista"], df["modalidad_previa"])
            ],
            "Grupo": df["grupo_sanguineo"],
            "Edad": df["edad_actual"].astype(int),
            "Días Últ. Donación": df["recencia_ultima_donacion_dias"].map(
                formatear_dias_donacion
            ),
            "Modalidad Previa": df["modalidad_previa"],
            "Foco Reconversión": df["foco_reconversion_texto"],
        }
    )


def dataframe_a_csv_bytes(df: pd.DataFrame) -> bytes:
    """Exporta un DataFrame a bytes CSV UTF-8 con BOM (compatible con Excel en español)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def construir_column_config_donantes(columnas: Sequence[str]) -> Dict[str, Any]:
    """Construye `column_config` con ayudas emergentes (`help`) para tablas de donantes.

    Reutiliza el diccionario centralizado `DONOR_TABLE_COLUMN_HELP` para evitar
    duplicación entre las tablas de Listas en Cascada y STOCK CRÍTICO.
    """
    config: Dict[str, Any] = {}
    for col in columnas:
        texto_ayuda = DONOR_TABLE_COLUMN_HELP.get(col)
        if texto_ayuda:
            config[col] = st.column_config.TextColumn(col, help=texto_ayuda)
    return config


def construir_resumen_clinico_atenciones(atenciones_df: pd.DataFrame) -> Dict[str, Any]:
    """Calcula el desglose clínico de atenciones Aceptadas vs. Rechazadas (Temporal/Definitivo).

    Permite auditar la salud clínica de la cohorte en el Resumen Operacional sin
    saturar la interfaz con estadísticas técnicas.
    """
    total = int(len(atenciones_df))
    if total == 0:
        return {
            "total": 0,
            "aceptadas": 0,
            "rechazadas": 0,
            "temporales": 0,
            "definitivos": 0,
            "pct_aceptadas": 0.0,
            "pct_rechazadas": 0.0,
            "pct_temporales_total": 0.0,
            "pct_temporales_rechazos": 0.0,
            "pct_definitivos_total": 0.0,
            "pct_definitivos_rechazos": 0.0,
        }

    aceptadas = int((atenciones_df["estado_atencion"] == "Aceptado").sum())
    rechazadas_df = atenciones_df[atenciones_df["estado_atencion"] == "Rechazado"]
    rechazadas = int(len(rechazadas_df))
    temporales = int((rechazadas_df["tipo_rechazo"] == "Temporal").sum())
    definitivos = int((rechazadas_df["tipo_rechazo"] == "Definitivo").sum())

    return {
        "total": total,
        "aceptadas": aceptadas,
        "rechazadas": rechazadas,
        "temporales": temporales,
        "definitivos": definitivos,
        "pct_aceptadas": aceptadas / total,
        "pct_rechazadas": rechazadas / total,
        "pct_temporales_total": temporales / total,
        "pct_temporales_rechazos": (temporales / rechazadas) if rechazadas > 0 else 0.0,
        "pct_definitivos_total": definitivos / total,
        "pct_definitivos_rechazos": (definitivos / rechazadas) if rechazadas > 0 else 0.0,
    }


def resumen_stock_critico_por_grupo(
    stock_critico_todos_df: pd.DataFrame,
) -> Dict[str, int]:
    """Devuelve conteos rápidos por grupo sanguíneo (más 'Todos') para STOCK CRÍTICO."""
    conteos: Dict[str, int] = {"Todos": int(len(stock_critico_todos_df))}
    if stock_critico_todos_df.empty:
        for grupo in BLOOD_GROUPS_ORDER:
            conteos[grupo] = 0
        return conteos

    vc = stock_critico_todos_df["grupo_sanguineo"].value_counts().to_dict()
    for grupo in BLOOD_GROUPS_ORDER:
        conteos[grupo] = int(vc.get(grupo, 0))
    return conteos


def construir_texto_trazabilidad_cierre(
    ultimo_cierre: Optional[Any],
    ultimo_reporte: Optional[Any],
    fecha_max_bd: date,
) -> str:
    """Genera una línea discreta de trazabilidad del último cierre mensual o carga CSV."""
    if ultimo_cierre is not None:
        rep = ultimo_cierre.reporte_ingesta
        return (
            f"Último cierre simulado: {ultimo_cierre.mes_etiqueta} "
            f"(+{rep.atenciones_nuevas:,} atenciones · "
            f"{ultimo_cierre.donantes_nuevos_en_lote:,} nuevos / "
            f"{ultimo_cierre.retornos_existentes_en_lote:,} retornos · "
            f"base actual: {rep.total_atenciones_bd:,} atenciones)"
        )
    if ultimo_reporte is not None:
        return (
            f"Última carga CSV: {ultimo_reporte.archivos_procesados} archivo(s) · "
            f"+{ultimo_reporte.atenciones_nuevas:,} atenciones nuevas · "
            f"+{ultimo_reporte.donantes_nuevos:,} donantes nuevos · "
            f"{ultimo_reporte.atenciones_omitidas_duplicado:,} duplicados omitidos"
        )
    return (
        f"Base ampliada sincronizada hasta {fecha_max_bd.isoformat()} · "
        "Lista para carga mensual CSV desde e-Delphyn"
    )
