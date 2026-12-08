"""Ingeniería de características libre de fuga de datos (data leakage).

Construye variables explicativas consistentes tanto a nivel de atención/trayectoria
histórica como a nivel de donante en una fecha de corte para inferencia en vivo,
reutilizando exclusivamente las reglas clínicas de `src/domain_rules.py`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CASCADE_TRANCHE_OUTSIDE,
    CONVERSION_HORIZON_DAYS,
    MAX_DONATION_AGE,
    MIN_DONATION_AGE,
    MODEL_FEATURE_COLUMNS,
    RETENTION_HORIZON_DAYS,
)
from src.domain_rules import (
    calcular_edad,
    clasificar_lista_cascada,
    contar_llamadas_en_tramo_actual,
    es_foco_reconversion_altruista,
    evaluar_elegibilidad,
    obtener_intervalo_minimo_dias,
)


def _asegurar_fecha(valor: Any) -> Optional[date]:
    """Normaliza un valor de fecha (date, Timestamp, str ISO o nulo) a `datetime.date`."""
    if valor is None or pd.isna(valor):
        return None
    if isinstance(valor, pd.Timestamp):
        return valor.date()
    if isinstance(valor, date):
        return valor
    return date.fromisoformat(str(valor))


def _reconstruir_estado_historico_en_corte(
    atenciones_previas: Sequence[Dict[str, Any]],
    llamadas_previas: Sequence[Dict[str, Any]],
    fecha_nacimiento: date,
    fecha_corte: date,
    estado_tabla_actual: Optional[str] = None,
    fin_dif_tabla_actual: Optional[date] = None,
    no_llamar_tabla_actual: Optional[bool] = None,
    usar_estado_actual_tabla: bool = False,
) -> Tuple[str, Optional[date], bool]:
    """Reconstruye estado de elegibilidad, fin de diferimiento y no-llamar al corte.

    Para evitar fuga temporal al entrenar sobre cortes históricos pasados, cuando
    `usar_estado_actual_tabla=False` el estado se deriva EXCLUSIVAMENTE de los
    eventos ocurridos con fecha <= `fecha_corte`. En inferencia en vivo
    (`usar_estado_actual_tabla=True`), se aplica la unión más restrictiva con
    la tabla `donantes` para respetar exclusiones o preferencias manuales vigentes.
    """
    edad = calcular_edad(fecha_nacimiento, fecha_corte)
    excluido_def = edad > MAX_DONATION_AGE
    fecha_fin_dif: Optional[date] = None

    for at in atenciones_previas:
        tipo_rech = str(at["tipo_rechazo"])
        if tipo_rech == "Definitivo":
            excluido_def = True
            fecha_fin_dif = None
        elif tipo_rech == "Temporal":
            dias_dif = at["dias_diferimiento"]
            if dias_dif is not None and not pd.isna(dias_dif):
                f_at = _asegurar_fecha(at["fecha_atencion"])
                if f_at is not None:
                    candidata = f_at + timedelta(days=int(dias_dif))
                    if fecha_fin_dif is None or candidata > fecha_fin_dif:
                        fecha_fin_dif = candidata
        elif str(at["estado_atencion"]) == "Aceptado":
            # Una donación aceptada confirma que cualquier diferimiento previo concluyó
            fecha_fin_dif = None

    pref_no_llamar = any(
        str(ll["resultado_llamada"]) == "No_Volver_A_Llamar"
        for ll in llamadas_previas
    )

    if usar_estado_actual_tabla:
        if estado_tabla_actual == "Excluido_Definitivo":
            excluido_def = True
        if fin_dif_tabla_actual is not None and (
            fecha_fin_dif is None or fin_dif_tabla_actual > fecha_fin_dif
        ):
            fecha_fin_dif = fin_dif_tabla_actual
        if no_llamar_tabla_actual:
            pref_no_llamar = True

    if excluido_def:
        return "Excluido_Definitivo", None, pref_no_llamar

    if fecha_fin_dif is not None and fecha_corte < fecha_fin_dif:
        return "Diferido_Temporal", fecha_fin_dif, pref_no_llamar

    if usar_estado_actual_tabla and estado_tabla_actual == "Diferido_Temporal":
        return "Diferido_Temporal", fin_dif_tabla_actual, pref_no_llamar

    return "Elegible", None, pref_no_llamar


def _construir_fila_features(
    donante_row: Dict[str, Any],
    atenciones_previas: Sequence[Dict[str, Any]],
    llamadas_previas: Sequence[Dict[str, Any]],
    fecha_eval: date,
    usar_estado_actual_tabla: bool = False,
) -> Dict[str, Any]:
    """Construye el vector de features y metadatos clínicos para un donante en `fecha_eval`."""
    donante_id = str(donante_row["donante_id"])
    fecha_nac = _asegurar_fecha(donante_row["fecha_nacimiento"])
    assert fecha_nac is not None
    genero = str(donante_row["genero"])
    sexo_bio = str(donante_row["sexo_biologico"])
    grupo_sang = str(donante_row["grupo_sanguineo"])
    nivel_est = str(donante_row["nivel_estudio"])

    edad = calcular_edad(fecha_nac, fecha_eval)
    intervalo_min = obtener_intervalo_minimo_dias(genero)

    estado_eval, fin_dif_eval, pref_no_llamar = _reconstruir_estado_historico_en_corte(
        atenciones_previas=atenciones_previas,
        llamadas_previas=llamadas_previas,
        fecha_nacimiento=fecha_nac,
        fecha_corte=fecha_eval,
        estado_tabla_actual=str(donante_row.get("estado_elegibilidad_actual", "Elegible")),
        fin_dif_tabla_actual=_asegurar_fecha(donante_row.get("fecha_fin_diferimiento")),
        no_llamar_tabla_actual=bool(donante_row.get("preferencia_no_llamar", False)),
        usar_estado_actual_tabla=usar_estado_actual_tabla,
    )

    aceptadas = [a for a in atenciones_previas if str(a["estado_atencion"]) == "Aceptado"]
    rechazos_temp = [
        a for a in atenciones_previas if str(a["tipo_rechazo"]) == "Temporal"
    ]
    total_atenciones = len(atenciones_previas)
    total_aceptadas = len(aceptadas)
    total_rech_temp = len(rechazos_temp)
    total_rechazos = total_atenciones - total_aceptadas
    prop_rechazos = float(total_rechazos / total_atenciones) if total_atenciones > 0 else 0.0

    ultima_atencion_fecha: Optional[date] = None
    if atenciones_previas:
        ultima_atencion_fecha = _asegurar_fecha(atenciones_previas[-1]["fecha_atencion"])

    ultima_aceptada_fecha: Optional[date] = None
    modalidad_previa = "Sin_Donacion_Previa"
    ya_es_altruista = False
    tuvo_reposicion = False

    if aceptadas:
        ultima_aceptada = aceptadas[-1]
        ultima_aceptada_fecha = _asegurar_fecha(ultima_aceptada["fecha_atencion"])
        modalidad_previa = str(ultima_aceptada["tipo_donacion"])
        ya_es_altruista = any(str(a["tipo_donacion"]) == "Altruista" for a in aceptadas)
        tuvo_reposicion = any(str(a["tipo_donacion"]) == "Reposición" for a in aceptadas)

    recencia_donacion: float = (
        float((fecha_eval - ultima_aceptada_fecha).days)
        if ultima_aceptada_fecha is not None
        else float("nan")
    )
    recencia_atencion: float = (
        float((fecha_eval - ultima_atencion_fecha).days)
        if ultima_atencion_fecha is not None
        else float("nan")
    )

    es_nuevo_eval = 1 if total_aceptadas <= 1 else 0
    sin_donacion_previa = 1 if total_aceptadas == 0 else 0
    foco_reconversion = 1 if es_foco_reconversion_altruista(edad) else 0

    # Llamadas registradas estrictamente después de la última donación aceptada (<= fecha_eval)
    pares_llamadas: List[Tuple[date, str]] = []
    llamadas_post_donacion = 0
    tuvo_cita_previa = 0
    for ll in llamadas_previas:
        f_ll = _asegurar_fecha(ll["fecha_llamada"])
        if f_ll is None:
            continue
        pares_llamadas.append((f_ll, str(ll["lista_origen"])))
        if ultima_aceptada_fecha is None or f_ll > ultima_aceptada_fecha:
            llamadas_post_donacion += 1
        if str(ll["resultado_llamada"]) == "Cita_Agendada":
            tuvo_cita_previa = 1

    llamadas_en_tramo = contar_llamadas_en_tramo_actual(
        llamadas_donante=pares_llamadas,
        ultima_donacion_aceptada=ultima_aceptada_fecha,
        fecha_corte=fecha_eval,
    )

    eval_clinica = evaluar_elegibilidad(
        fecha_nacimiento=fecha_nac,
        genero=genero,
        estado_elegibilidad_actual=estado_eval,
        fecha_fin_diferimiento=fin_dif_eval,
        ultima_donacion_aceptada=ultima_aceptada_fecha,
        fecha_corte=fecha_eval,
    )

    lista_cascada = clasificar_lista_cascada(
        fecha_nacimiento=fecha_nac,
        genero=genero,
        estado_elegibilidad_actual=estado_eval,
        fecha_fin_diferimiento=fin_dif_eval,
        ultima_donacion_aceptada=ultima_aceptada_fecha,
        preferencia_no_llamar=pref_no_llamar,
        fecha_corte=fecha_eval,
        llamadas_en_tramo_actual=llamadas_en_tramo,
        permitir_stock_critico=False,
    )
    tramo_cascada = (
        lista_cascada if lista_cascada is not None else CASCADE_TRANCHE_OUTSIDE
    )

    mes = fecha_eval.month
    angulo_mes = 2.0 * math.pi * (mes - 1) / 12.0

    return {
        # Metadatos e identificadores
        "donante_id": donante_id,
        "fecha_evaluacion": fecha_eval,
        "estado_elegibilidad_en_corte": estado_eval,
        "fecha_fin_diferimiento_en_corte": fin_dif_eval,
        "preferencia_no_llamar": pref_no_llamar,
        "es_elegible_en_corte": eval_clinica.elegible,
        "motivo_no_elegible": eval_clinica.motivo_no_elegible,
        "ya_es_altruista": ya_es_altruista,
        "tuvo_reposicion": tuvo_reposicion,
        # Features numéricas
        "recencia_ultima_donacion_dias": recencia_donacion,
        "recencia_ultima_atencion_dias": recencia_atencion,
        "total_donaciones_aceptadas": int(total_aceptadas),
        "total_rechazos_temporales": int(total_rech_temp),
        "proporcion_rechazos": prop_rechazos,
        "edad_actual": int(edad),
        "es_nuevo_en_evaluacion": int(es_nuevo_eval),
        "foco_reconversion_activo": int(foco_reconversion),
        "sin_donacion_aceptada_previa": int(sin_donacion_previa),
        "mes_evaluacion": int(mes),
        "mes_sin": math.sin(angulo_mes),
        "mes_cos": math.cos(angulo_mes),
        "llamadas_previas_post_donacion": int(llamadas_post_donacion),
        "tuvo_cita_agendada_previa": int(tuvo_cita_previa),
        "intervalo_minimo_dias": int(intervalo_min),
        # Features categóricas
        "modalidad_previa": modalidad_previa,
        "grupo_sanguineo": grupo_sang,
        "sexo_biologico": sexo_bio,
        "genero": genero,
        "nivel_estudio": nivel_est,
        "tramo_lista_cascada": tramo_cascada,
    }


def _agrupar_eventos_por_donante(
    df: pd.DataFrame,
    col_fecha: str,
) -> Dict[str, List[Dict[str, Any]]]:
    """Indexa registros ordenados cronológicamente por `donante_id`."""
    if df.empty:
        return {}
    ordenado = df.sort_values(by=["donante_id", col_fecha], kind="mergesort")
    agrupado: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in ordenado.to_dict(orient="records"):
        row_copy = dict(row)
        row_copy[col_fecha] = _asegurar_fecha(row[col_fecha])
        agrupado[str(row["donante_id"])].append(row_copy)
    return agrupado


def construir_features_donantes_en_corte(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    fecha_corte: date,
    solo_con_historial: bool = False,
    usar_estado_actual_tabla: bool = True,
    _donantes_records: Optional[Sequence[Dict[str, Any]]] = None,
    _atenciones_por_donante: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    _llamadas_por_donante: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> pd.DataFrame:
    """Construye la tabla de features a nivel de donante en una fecha de corte dada.

    Utiliza estrictamente atenciones y llamadas con fecha <= `fecha_corte`.

    Args:
        donantes_df: Tabla de donantes únicos.
        atenciones_df: Historial de atenciones.
        llamadas_df: Historial de gestión de llamadas.
        fecha_corte: Fecha de corte de evaluación.
        solo_con_historial: Si es True, incluye solo donantes con >= 1 atención <= corte.
        usar_estado_actual_tabla: True para inferencia en vivo; False para snapshots
            históricos de entrenamiento (evita fuga temporal de columnas futuras).

    Returns:
        DataFrame con metadatos de elegibilidad y todas las `MODEL_FEATURE_COLUMNS`.
    """
    if donantes_df.empty:
        cols = [
            "donante_id",
            "fecha_evaluacion",
            "estado_elegibilidad_en_corte",
            "fecha_fin_diferimiento_en_corte",
            "preferencia_no_llamar",
            "es_elegible_en_corte",
            "motivo_no_elegible",
            "ya_es_altruista",
            "tuvo_reposicion",
            *MODEL_FEATURE_COLUMNS,
        ]
        return pd.DataFrame(columns=cols)

    atenciones_por_donante = (
        _atenciones_por_donante
        if _atenciones_por_donante is not None
        else _agrupar_eventos_por_donante(atenciones_df, "fecha_atencion")
    )
    llamadas_por_donante = (
        _llamadas_por_donante
        if _llamadas_por_donante is not None
        else _agrupar_eventos_por_donante(llamadas_df, "fecha_llamada")
    )
    donantes_records = (
        _donantes_records
        if _donantes_records is not None
        else donantes_df.to_dict(orient="records")
    )

    filas: List[Dict[str, Any]] = []
    for d_row in donantes_records:
        donante_id = str(d_row["donante_id"])
        at_prev = [
            a
            for a in atenciones_por_donante.get(donante_id, [])
            if a["fecha_atencion"] is not None and a["fecha_atencion"] <= fecha_corte
        ]
        if solo_con_historial and not at_prev:
            continue

        ll_prev = [
            l
            for l in llamadas_por_donante.get(donante_id, [])
            if l["fecha_llamada"] is not None and l["fecha_llamada"] <= fecha_corte
        ]
        filas.append(
            _construir_fila_features(
                donante_row=d_row,
                atenciones_previas=at_prev,
                llamadas_previas=ll_prev,
                fecha_eval=fecha_corte,
                usar_estado_actual_tabla=usar_estado_actual_tabla,
            )
        )

    return pd.DataFrame(filas)


def construir_features_por_atencion(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
) -> pd.DataFrame:
    """Construye features libres de fuga a nivel de cada atención histórica.

    Para cada atención en fecha `t`, usa únicamente información disponible hasta `t`
    (sin incluir atenciones ni llamadas posteriores a `t`).

    Args:
        donantes_df: Tabla de donantes.
        atenciones_df: Tabla de atenciones.
        llamadas_df: Tabla de gestión de llamadas.

    Returns:
        DataFrame con `atencion_id`, metadatos y todas las `MODEL_FEATURE_COLUMNS`.
    """
    if donantes_df.empty or atenciones_df.empty:
        return pd.DataFrame(columns=["atencion_id", "donante_id", *MODEL_FEATURE_COLUMNS])

    donantes_map = {
        str(r["donante_id"]): r for r in donantes_df.to_dict(orient="records")
    }
    atenciones_por_donante = _agrupar_eventos_por_donante(atenciones_df, "fecha_atencion")
    llamadas_por_donante = _agrupar_eventos_por_donante(llamadas_df, "fecha_llamada")

    filas: List[Dict[str, Any]] = []
    for donante_id, lista_at in atenciones_por_donante.items():
        d_row = donantes_map.get(donante_id)
        if d_row is None:
            continue
        ll_donante = llamadas_por_donante.get(donante_id, [])

        for idx, at_actual in enumerate(lista_at):
            fecha_at = at_actual["fecha_atencion"]
            if fecha_at is None:
                continue
            at_hasta_ahora = lista_at[: idx + 1]
            ll_hasta_ahora = [
                l
                for l in ll_donante
                if l["fecha_llamada"] is not None and l["fecha_llamada"] <= fecha_at
            ]
            fila = _construir_fila_features(
                donante_row=d_row,
                atenciones_previas=at_hasta_ahora,
                llamadas_previas=ll_hasta_ahora,
                fecha_eval=fecha_at,
                usar_estado_actual_tabla=False,
            )
            fila["atencion_id"] = str(at_actual["atencion_id"])
            fila["es_nuevo_en_evaluacion"] = int(bool(at_actual["es_nuevo"]))
            filas.append(fila)

    return pd.DataFrame(filas)


def construir_dataset_entrenamiento_retorno(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    cutoffs: Iterable[date],
    horizonte_dias: int = RETENTION_HORIZON_DAYS,
) -> pd.DataFrame:
    """Construye dataset supervisado libre de fuga para el Modelo 1 (Retorno).

    Para cada fecha de corte histórica `t`:
    - Features: construidas estrictamente con eventos <= `t`.
    - Población: donantes con >= 1 atención previa que NO están excluidos
      definitivamente ni superan el tope etario (>70 años) en `t`.
    - Etiqueta `target_retorno`: 1 si el donante vuelve a presentarse en
      `(t, t + horizonte_dias]`, 0 en caso contrario.
    """
    donantes_records = donantes_df.to_dict(orient="records")
    atenciones_por_donante = _agrupar_eventos_por_donante(atenciones_df, "fecha_atencion")
    llamadas_por_donante = _agrupar_eventos_por_donante(llamadas_df, "fecha_llamada")
    partes: List[pd.DataFrame] = []

    for fecha_corte in cutoffs:
        snap = construir_features_donantes_en_corte(
            donantes_df=donantes_df,
            atenciones_df=atenciones_df,
            llamadas_df=llamadas_df,
            fecha_corte=fecha_corte,
            solo_con_historial=True,
            usar_estado_actual_tabla=False,
            _donantes_records=donantes_records,
            _atenciones_por_donante=atenciones_por_donante,
            _llamadas_por_donante=llamadas_por_donante,
        )
        if snap.empty:
            continue

        # Excluir donantes definitivamente excluidos o fuera de rango etario en el corte
        mask_activos = (
            (snap["estado_elegibilidad_en_corte"] != "Excluido_Definitivo")
            & (snap["edad_actual"] >= MIN_DONATION_AGE)
            & (snap["edad_actual"] <= MAX_DONATION_AGE)
        )
        snap = snap[mask_activos].copy()
        if snap.empty:
            continue

        fecha_fin_ventana = fecha_corte + timedelta(days=horizonte_dias)
        targets: List[int] = []
        for donante_id in snap["donante_id"].tolist():
            eventos_futuros = [
                a
                for a in atenciones_por_donante.get(str(donante_id), [])
                if a["fecha_atencion"] is not None
                and fecha_corte < a["fecha_atencion"] <= fecha_fin_ventana
            ]
            targets.append(1 if eventos_futuros else 0)

        snap["target_retorno"] = np.array(targets, dtype=int)
        partes.append(snap)

    if not partes:
        return pd.DataFrame(columns=["donante_id", "fecha_evaluacion", *MODEL_FEATURE_COLUMNS, "target_retorno"])
    return pd.concat(partes, ignore_index=True)


def construir_dataset_entrenamiento_conversion(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    cutoffs: Iterable[date],
    horizonte_dias: int = CONVERSION_HORIZON_DAYS,
) -> pd.DataFrame:
    """Construye dataset supervisado libre de fuga para el Modelo 2 (Conversión Altruista).

    Para cada fecha de corte histórica `t`:
    - Features: construidas estrictamente con eventos <= `t`.
    - Población: donantes con historial de `Reposición` que aún NO han registrado
      ninguna donación `Altruista` hasta `t`, y no están excluidos definitivamente
      ni superan los 70 años en `t`.
    - Etiqueta `target_conversion_altruista`: 1 si logra al menos una donación
      aceptada de tipo `Altruista` en `(t, t + horizonte_dias]`, 0 en caso contrario.
    """
    donantes_records = donantes_df.to_dict(orient="records")
    atenciones_por_donante = _agrupar_eventos_por_donante(atenciones_df, "fecha_atencion")
    llamadas_por_donante = _agrupar_eventos_por_donante(llamadas_df, "fecha_llamada")
    partes: List[pd.DataFrame] = []

    for fecha_corte in cutoffs:
        snap = construir_features_donantes_en_corte(
            donantes_df=donantes_df,
            atenciones_df=atenciones_df,
            llamadas_df=llamadas_df,
            fecha_corte=fecha_corte,
            solo_con_historial=True,
            usar_estado_actual_tabla=False,
            _donantes_records=donantes_records,
            _atenciones_por_donante=atenciones_por_donante,
            _llamadas_por_donante=llamadas_por_donante,
        )
        if snap.empty:
            continue

        mask_candidatos = (
            (snap["estado_elegibilidad_en_corte"] != "Excluido_Definitivo")
            & (snap["edad_actual"] >= MIN_DONATION_AGE)
            & (snap["edad_actual"] <= MAX_DONATION_AGE)
            & (snap["tuvo_reposicion"])
            & (~snap["ya_es_altruista"])
        )
        snap = snap[mask_candidatos].copy()
        if snap.empty:
            continue

        fecha_fin_ventana = fecha_corte + timedelta(days=horizonte_dias)
        targets: List[int] = []
        for donante_id in snap["donante_id"].tolist():
            altruistas_futuras = [
                a
                for a in atenciones_por_donante.get(str(donante_id), [])
                if a["fecha_atencion"] is not None
                and fecha_corte < a["fecha_atencion"] <= fecha_fin_ventana
                and str(a["estado_atencion"]) == "Aceptado"
                and str(a["tipo_donacion"]) == "Altruista"
            ]
            targets.append(1 if altruistas_futuras else 0)

        snap["target_conversion_altruista"] = np.array(targets, dtype=int)
        partes.append(snap)

    if not partes:
        return pd.DataFrame(
            columns=[
                "donante_id",
                "fecha_evaluacion",
                *MODEL_FEATURE_COLUMNS,
                "target_conversion_altruista",
            ]
        )
    return pd.concat(partes, ignore_index=True)
