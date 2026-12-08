"""Construcción y filtrado clínico de listas en cascada y STOCK CRÍTICO.

Orquesta la cartera priorizada de donantes elegibles y contactables a partir de
la base ampliada (SQLite) y los modelos predictivos, aplicando estrictamente:
- Límite máximo de donación: 70 años (excluidos definitivos y >70 nunca aparecen).
- Foco ideal de reconversión altruista: hasta 60 años (61–70 se marcan claramente).
- Intervalo mínimo por género: 90 días Masculino / 120 días Femenino y No binario.
- Listas regulares en cascada: mínimo 4 meses (120 días) desde última donación.
- Exclusión de `preferencia_no_llamar = True` y `Cita_Agendada` activa.

El seguimiento manual de llamadas se gestiona directamente en e-Delphyn.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, Optional, Set

import pandas as pd

from src.config import (
    ACTIVE_APPOINTMENT_WINDOW_DAYS,
    CRITICAL_STOCK_DEFAULT_THRESHOLD,
    DEFAULT_CUTOFF_DATE,
    MAX_DONATION_AGE,
    REGULAR_CASCADE_LISTS,
    REGULAR_LIST_MIN_DAYS,
)
from src.domain_rules import es_foco_reconversion_altruista
from src.models import TrainedModelBundle, score_donantes


def _asegurar_fecha(valor: Any) -> Optional[date]:
    """Convierte fecha/Timestamp/str ISO a `datetime.date`."""
    if valor is None or pd.isna(valor):
        return None
    if isinstance(valor, pd.Timestamp):
        return valor.date()
    if isinstance(valor, date):
        return valor
    return date.fromisoformat(str(valor))


def obtener_donantes_con_cita_activa(
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    fecha_corte: date = DEFAULT_CUTOFF_DATE,
    ventana_dias: int = ACTIVE_APPOINTMENT_WINDOW_DAYS,
) -> Set[str]:
    """Identifica donantes con `Cita_Agendada` activa registrada en historial."""
    if llamadas_df.empty:
        return set()

    ultima_aceptada: Dict[str, date] = {}
    if not atenciones_df.empty:
        acept = atenciones_df[atenciones_df["estado_atencion"] == "Aceptado"]
        for row in acept[["donante_id", "fecha_atencion"]].to_dict(orient="records"):
            d_id = str(row["donante_id"])
            f_at = _asegurar_fecha(row["fecha_atencion"])
            if f_at is not None and f_at <= fecha_corte:
                prev = ultima_aceptada.get(d_id)
                if prev is None or f_at > prev:
                    ultima_aceptada[d_id] = f_at

    citas = llamadas_df[llamadas_df["resultado_llamada"] == "Cita_Agendada"]
    activos: Set[str] = set()
    for row in citas[["donante_id", "fecha_llamada"]].to_dict(orient="records"):
        d_id = str(row["donante_id"])
        f_ll = _asegurar_fecha(row["fecha_llamada"])
        if f_ll is None:
            continue
        f_ult = ultima_aceptada.get(d_id)
        if f_ult is not None and f_ll <= f_ult:
            continue
        if (fecha_corte - f_ll).days <= ventana_dias:
            activos.add(d_id)

    return activos


def construir_cartera_llamados(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    fecha_corte: date = DEFAULT_CUTOFF_DATE,
    modelo_retorno: Optional[TrainedModelBundle] = None,
    modelo_conversion: Optional[TrainedModelBundle] = None,
) -> pd.DataFrame:
    """Construye la cartera operativa de donantes elegibles, puntuados y contactables.

    Garantiza estrictamente:
    - Exclusión de mayores de 70 años y excluidos definitivos.
    - Exclusión de diferimientos temporales vigentes e intervalos mínimos incumplidos
      (90d Masculino / 120d Femenino y No binario).
    - Exclusión de donantes con `preferencia_no_llamar = True` o `Cita_Agendada` activa.
    - Incorporación de teléfono, bandera legible de foco de reconversión
      (<= 60 años vs > 60 años) y probabilidades de retorno y conversión altruista.
    """
    scored = score_donantes(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
        fecha_corte=fecha_corte,
        modelo_retorno=modelo_retorno,
        modelo_conversion=modelo_conversion,
        solo_elegibles=True,
        incluir_no_llamar=False,
    )
    if scored.empty:
        scored["telefono"] = pd.Series(dtype="object")
        scored["foco_reconversion_texto"] = pd.Series(dtype="object")
        scored["en_lista_regular"] = pd.Series(dtype="bool")
        return scored

    con_cita_activa = obtener_donantes_con_cita_activa(
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
        fecha_corte=fecha_corte,
    )
    if con_cita_activa:
        scored = scored[~scored["donante_id"].isin(con_cita_activa)].copy()

    telefonos = donantes_df[["donante_id", "telefono"]].drop_duplicates(
        subset=["donante_id"]
    )
    cartera = scored.merge(telefonos, on="donante_id", how="left")

    # Doble verificación clínica defensiva
    cartera = cartera[cartera["edad_actual"] <= MAX_DONATION_AGE].copy()

    cartera["foco_reconversion_texto"] = cartera["edad_actual"].map(
        lambda e: (
            "Foco reconversión (≤60a)"
            if es_foco_reconversion_altruista(int(e))
            else "Fuera de foco reconversión (>60a)"
        )
    )
    cartera["en_lista_regular"] = (
        cartera["tramo_lista_cascada"].isin(REGULAR_CASCADE_LISTS)
        & (cartera["modalidad_previa"] == "Reposición")
    )

    return cartera.sort_values(
        by=["prob_retorno", "prob_conversion_altruista", "donante_id"],
        ascending=[False, False, True],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)


def filtrar_lista_cascada(
    cartera_df: pd.DataFrame,
    lista_seleccionada: str = "Todas",
) -> pd.DataFrame:
    """Filtra la cartera a listas regulares en cascada (solo Reposición y >= 4 meses).

    Las listas en cascada se enfocan exclusivamente en reconversión y recordatorio
    de donantes cuya modalidad previa sea `Reposición`, garantizando además que
    hayan transcurrido al menos 120 días desde su última donación efectiva.
    """
    if cartera_df.empty:
        return cartera_df.copy()

    mask_regular = (
        (cartera_df["modalidad_previa"] == "Reposición")
        & cartera_df["tramo_lista_cascada"].isin(REGULAR_CASCADE_LISTS)
        & (cartera_df["recencia_ultima_donacion_dias"].fillna(-1) >= REGULAR_LIST_MIN_DAYS)
    )
    df = cartera_df[mask_regular].copy()

    if lista_seleccionada != "Todas":
        df = df[df["tramo_lista_cascada"] == lista_seleccionada].copy()

    return df.sort_values(
        by=["prob_retorno", "prob_conversion_altruista", "donante_id"],
        ascending=[False, False, True],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)


def filtrar_stock_critico(
    cartera_df: pd.DataFrame,
    umbral_retorno: float = CRITICAL_STOCK_DEFAULT_THRESHOLD,
    grupo_sanguineo: str = "Todos",
) -> pd.DataFrame:
    """Genera la lista de STOCK CRÍTICO (Reposición y Altruista con `prob_retorno > umbral`).

    Incluye ambos tipos de donantes (`Reposición` y `Altruista`) que cumplan
    elegibilidad clínica y `prob_retorno > umbral_retorno` (por defecto > 0.50),
    priorizados por probabilidad de retorno.
    """
    if cartera_df.empty:
        return cartera_df.copy()

    mask = cartera_df["prob_retorno"] > float(umbral_retorno)
    if grupo_sanguineo != "Todos":
        mask &= cartera_df["grupo_sanguineo"] == grupo_sanguineo

    return (
        cartera_df[mask]
        .sort_values(
            by=["prob_retorno", "prob_conversion_altruista", "donante_id"],
            ascending=[False, False, True],
            kind="mergesort",
            na_position="last",
        )
        .reset_index(drop=True)
    )
