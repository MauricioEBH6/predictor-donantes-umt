"""Motor de simulación longitudinal de donantes de sangre (4,5 a 5 años).

Genera cohortes sintéticas realistas con trayectorias individuales de atenciones,
diferimientos temporales/definitivos, conversión de Reposición a Altruista y
gestión de llamados en cascada, garantizando el cumplimiento estricto de todas
las reglas clínicas definidas en `src/domain_rules.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import calendar
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ALTRUIST_STAY_PROB,
    BASE_REJECTION_PROB_NEW,
    BASE_REJECTION_PROB_REPEAT,
    BIOLOGICAL_SEX_WEIGHTS,
    BLOOD_GROUP_WEIGHTS,
    CALL_ATTEMPT_PROB_PER_TRANCHE,
    CALL_OPERATORS,
    CALL_OUTCOME_WEIGHTS,
    CONVERSION_TO_ALTRUIST_PROB_GT_60,
    CONVERSION_TO_ALTRUIST_PROB_LE_60,
    CRITICAL_STOCK_CALL_PROB,
    DEFINITIVE_DEFERRAL_CATALOG,
    DEFINITIVE_SHARE_OF_SCREENING_REJECTIONS,
    EDUCATION_LEVEL_WEIGHTS,
    EIGHTH_MONTH_MIN_DAYS,
    ENTRY_AGE_BRACKETS,
    FEMALE_LOW_HB_MULTIPLIER,
    FIFTH_MONTH_MIN_DAYS,
    GENDER_GIVEN_SEX_WEIGHTS,
    INITIAL_ALTRUIST_PROB,
    INITIAL_DONOR_POOL_SIZE,
    MAX_DONATION_AGE,
    POST_SCHEDULED_CALL_RETURN_BOOST,
    PREMATURE_INTERVAL_ATTEMPT_PROB,
    RANDOM_SEED,
    REASON_AGE_OVER_LIMIT,
    REASON_INTERVAL_NOT_MET,
    REASON_LOW_HEMOGLOBIN,
    REGULAR_LIST_MIN_DAYS,
    RETURN_AGE_GT_60_MULTIPLIER,
    RETURN_PROB_AFTER_ACCEPTED_ALTRUIST,
    RETURN_PROB_AFTER_ACCEPTED_REPOSICION,
    RETURN_PROB_AFTER_TEMPORAL_DEFERRAL,
    SIMULATION_END_DATE,
    SIMULATION_START_DATE,
    SYNTHETIC_PHONE_PREFIX,
    TEMPORAL_DEFERRAL_CATALOG,
    DeferralReasonSpec,
)
from src.domain_rules import (
    calcular_edad,
    es_elegible_para_donar,
    es_foco_reconversion_altruista,
    obtener_intervalo_minimo_dias,
)


@dataclass(frozen=True)
class SyntheticDataset:
    """Contenedor tipado con las tres tablas normalizadas generadas."""

    donantes: pd.DataFrame
    atenciones: pd.DataFrame
    gestion_llamadas: pd.DataFrame


def _sample_weighted_key(rng: np.random.Generator, weights: Dict[str, float]) -> str:
    """Muestrea una clave de un diccionario de pesos probabilísticos."""
    keys = list(weights.keys())
    probs = np.array(list(weights.values()), dtype=float)
    probs = probs / probs.sum()
    idx = int(rng.choice(len(keys), p=probs))
    return keys[idx]


def _generar_telefono_sintetico(indice_donante: int) -> str:
    """Genera un número telefónico chileno sintético (+56 9 0000 XXXX)."""
    return f"{SYNTHETIC_PHONE_PREFIX} {indice_donante % 10000:04d}"


def _generar_fecha_nacimiento(
    rng: np.random.Generator,
    fecha_primera_atencion: date,
) -> date:
    """Genera una fecha de nacimiento coherente con la distribución etaria de ingreso."""
    pesos = np.array([b[2] for b in ENTRY_AGE_BRACKETS], dtype=float)
    pesos = pesos / pesos.sum()
    idx = int(rng.choice(len(ENTRY_AGE_BRACKETS), p=pesos))
    edad_min, edad_max, _ = ENTRY_AGE_BRACKETS[idx]
    edad_objetivo = int(rng.integers(edad_min, edad_max + 1))

    # Seleccionar desplazamiento de días dentro del año de edad objetivo
    dias_extra = int(rng.integers(1, 365))
    anio_nac = fecha_primera_atencion.year - edad_objetivo
    dia_clamped = min(fecha_primera_atencion.day, 28)
    fecha_aniversario = date(anio_nac, fecha_primera_atencion.month, dia_clamped)
    fecha_nac = fecha_aniversario - timedelta(days=dias_extra)

    # Ajuste exacto en caso de años bisiestos o bordes de mes
    while calcular_edad(fecha_nac, fecha_primera_atencion) > edad_objetivo:
        fecha_nac += timedelta(days=1)
    while calcular_edad(fecha_nac, fecha_primera_atencion) < edad_objetivo:
        fecha_nac -= timedelta(days=1)

    return fecha_nac


def _elegir_motivo_temporal(
    rng: np.random.Generator,
    sexo_biologico: str,
) -> DeferralReasonSpec:
    """Selecciona un motivo de rechazo temporal ajustado por sexo biológico."""
    pesos: List[float] = []
    for spec in TEMPORAL_DEFERRAL_CATALOG:
        peso = spec.peso_base
        if spec.motivo == REASON_LOW_HEMOGLOBIN and sexo_biologico == "Femenino":
            peso *= FEMALE_LOW_HB_MULTIPLIER
        pesos.append(peso)

    probs = np.array(pesos, dtype=float)
    probs = probs / probs.sum()
    idx = int(rng.choice(len(TEMPORAL_DEFERRAL_CATALOG), p=probs))
    return TEMPORAL_DEFERRAL_CATALOG[idx]


def _elegir_motivo_definitivo(rng: np.random.Generator) -> DeferralReasonSpec:
    """Selecciona un motivo de rechazo definitivo de entrevista clínica."""
    probs = np.array([s.peso_base for s in DEFINITIVE_DEFERRAL_CATALOG], dtype=float)
    probs = probs / probs.sum()
    idx = int(rng.choice(len(DEFINITIVE_DEFERRAL_CATALOG), p=probs))
    return DEFINITIVE_DEFERRAL_CATALOG[idx]


def _simular_llamadas_en_ventana(
    rng: np.random.Generator,
    donante_id: str,
    fecha_nacimiento: date,
    genero: str,
    grupo_sanguineo: str,
    ultima_donacion_aceptada: date,
    fecha_fin_diferimiento: Optional[date],
    preferencia_no_llamar: bool,
    fecha_limite: date,
) -> Tuple[List[Dict[str, Any]], bool, Optional[date]]:
    """Simula gestiones de llamado en cascada en la ventana tras una donación aceptada.

    Respeta rigurosamente todas las reglas de elegibilidad en cada `fecha_llamada`
    y nunca genera llamadas regulares antes de 120 días ni tras `No_Volver_A_Llamar`.

    Returns:
        Tupla `(registros_llamadas, nueva_preferencia_no_llamar, fecha_cita_agendada)`.
    """
    if preferencia_no_llamar or fecha_limite <= ultima_donacion_aceptada:
        return [], preferencia_no_llamar, None

    registros: List[Dict[str, Any]] = []
    intervalo_min = obtener_intervalo_minimo_dias(genero)
    no_llamar = preferencia_no_llamar
    fecha_cita: Optional[date] = None

    def _intentar_llamada(fecha_llamada: date, lista_origen: str) -> Optional[str]:
        nonlocal no_llamar, fecha_cita
        if no_llamar or fecha_llamada > fecha_limite:
            return None
        estado_eval = (
            "Diferido_Temporal"
            if (fecha_fin_diferimiento is not None and fecha_llamada < fecha_fin_diferimiento)
            else "Elegible"
        )
        if not es_elegible_para_donar(
            fecha_nacimiento=fecha_nacimiento,
            genero=genero,
            estado_elegibilidad_actual=estado_eval,
            fecha_fin_diferimiento=fecha_fin_diferimiento,
            ultima_donacion_aceptada=ultima_donacion_aceptada,
            fecha_corte=fecha_llamada,
        ):
            return None

        dias_transcurridos = (fecha_llamada - ultima_donacion_aceptada).days
        if lista_origen != "stock_critico" and dias_transcurridos < REGULAR_LIST_MIN_DAYS:
            return None

        resultado = _sample_weighted_key(rng, CALL_OUTCOME_WEIGHTS)
        operador = CALL_OPERATORS[int(rng.integers(0, len(CALL_OPERATORS)))]
        registros.append(
            {
                "donante_id": donante_id,
                "fecha_llamada": fecha_llamada,
                "lista_origen": lista_origen,
                "resultado_llamada": resultado,
                "usuario_registro": operador,
            }
        )
        if resultado == "No_Volver_A_Llamar":
            no_llamar = True
        elif resultado == "Cita_Agendada":
            fecha_cita = fecha_llamada
        return resultado

    # 1. Posible llamado excepcional por stock crítico (O-/O+/A-) en ventana 90-119d
    if (
        grupo_sanguineo in ("O-", "O+", "A-")
        and intervalo_min < REGULAR_LIST_MIN_DAYS
        and rng.random() < CRITICAL_STOCK_CALL_PROB
    ):
        dia_critico = int(rng.integers(intervalo_min, REGULAR_LIST_MIN_DAYS))
        res_critico = _intentar_llamada(
            ultima_donacion_aceptada + timedelta(days=dia_critico),
            "stock_critico",
        )
        if no_llamar or res_critico == "Cita_Agendada":
            return registros, no_llamar, fecha_cita

    # 2. Cascada regular: 4to_mes (120-149), 5to_mes (150-239), 8vo_mes (>=240)
    tramos: Tuple[Tuple[str, int, int, int, int], ...] = (
        ("4to_mes", REGULAR_LIST_MIN_DAYS, FIFTH_MONTH_MIN_DAYS - 1, 7, 14),
        ("5to_mes", FIFTH_MONTH_MIN_DAYS, EIGHTH_MONTH_MIN_DAYS - 1, 14, 30),
        ("8vo_mes", EIGHTH_MONTH_MIN_DAYS, 420, 20, 45),
    )

    for nombre_base, d_ini, d_fin, rell_min, rell_max in tramos:
        if no_llamar or fecha_cita is not None:
            break
        fecha_ini_tramo = ultima_donacion_aceptada + timedelta(days=d_ini)
        if fecha_ini_tramo > fecha_limite:
            break

        if rng.random() >= CALL_ATTEMPT_PROB_PER_TRANCHE:
            continue

        max_offset = min(d_fin, (fecha_limite - ultima_donacion_aceptada).days)
        if max_offset < d_ini:
            continue

        dia_llamada_1 = int(rng.integers(d_ini, max_offset + 1))
        fecha_llamada_1 = ultima_donacion_aceptada + timedelta(days=dia_llamada_1)
        res_1 = _intentar_llamada(fecha_llamada_1, nombre_base)

        if res_1 in ("No_Contesta", "Rechaza_Por_Ahora") and not no_llamar:
            if rng.random() < 0.55:
                delta_rell = int(rng.integers(rell_min, rell_max + 1))
                dia_llamada_2 = dia_llamada_1 + delta_rell
                if dia_llamada_2 <= d_fin:
                    fecha_llamada_2 = ultima_donacion_aceptada + timedelta(
                        days=dia_llamada_2
                    )
                    _intentar_llamada(fecha_llamada_2, f"{nombre_base}_rellamado")

    return registros, no_llamar, fecha_cita


def _decidir_tipo_donacion(
    rng: np.random.Generator,
    ya_tuvo_aceptada: bool,
    es_altruista_actual: bool,
    edad: int,
    vino_por_cita: bool,
) -> Tuple[str, bool]:
    """Determina si la donación aceptada es Altruista o Reposición."""
    if not ya_tuvo_aceptada:
        if rng.random() < INITIAL_ALTRUIST_PROB:
            return "Altruista", True
        return "Reposición", False

    if es_altruista_actual:
        if rng.random() < ALTRUIST_STAY_PROB:
            return "Altruista", True
        return "Reposición", True

    prob_conversion = (
        CONVERSION_TO_ALTRUIST_PROB_LE_60
        if es_foco_reconversion_altruista(edad)
        else CONVERSION_TO_ALTRUIST_PROB_GT_60
    )
    if vino_por_cita:
        prob_conversion = min(0.85, prob_conversion + 0.18)

    if rng.random() < prob_conversion:
        return "Altruista", True
    return "Reposición", False


def _simular_trayectoria_donante(
    rng: np.random.Generator,
    indice_donante: int,
    start_date: date,
    end_date: date,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Simula el perfil demográfico y la historia longitudinal completa de un donante."""
    donante_id = f"DON-{indice_donante:06d}"
    telefono = _generar_telefono_sintetico(indice_donante)
    sexo_biologico = _sample_weighted_key(rng, BIOLOGICAL_SEX_WEIGHTS)
    genero = _sample_weighted_key(rng, GENDER_GIVEN_SEX_WEIGHTS[sexo_biologico])
    grupo_sanguineo = _sample_weighted_key(rng, BLOOD_GROUP_WEIGHTS)
    nivel_estudio = _sample_weighted_key(rng, EDUCATION_LEVEL_WEIGHTS)

    total_dias_ventana = (end_date - start_date).days
    # Sesgo leve hacia la primera mitad para permitir trayectorias longitudinales ricas
    u = float(rng.beta(0.85, 1.15))
    fecha_actual = start_date + timedelta(days=int(u * total_dias_ventana))
    fecha_nacimiento = _generar_fecha_nacimiento(rng, fecha_actual)

    intervalo_min = obtener_intervalo_minimo_dias(genero)

    atenciones: List[Dict[str, Any]] = []
    llamadas: List[Dict[str, Any]] = []

    ultima_donacion_aceptada: Optional[date] = None
    fecha_fin_diferimiento: Optional[date] = None
    excluido_definitivo = False
    ya_tuvo_aceptada = False
    es_altruista_actual = False
    preferencia_no_llamar = False
    vino_por_cita = False

    while fecha_actual <= end_date and not excluido_definitivo:
        edad = calcular_edad(fecha_nacimiento, fecha_actual)

        # Regla clínica 1: tope etario estricto >70 años -> rechazo definitivo
        if edad > MAX_DONATION_AGE:
            atenciones.append(
                {
                    "donante_id": donante_id,
                    "fecha_atencion": fecha_actual,
                    "edad_en_atencion": edad,
                    "es_nuevo": False,
                    "estado_atencion": "Rechazado",
                    "tipo_rechazo": "Definitivo",
                    "motivo_rechazo": REASON_AGE_OVER_LIMIT,
                    "dias_diferimiento": None,
                    "tipo_donacion": "No_Aplica",
                }
            )
            excluido_definitivo = True
            fecha_fin_diferimiento = None
            break

        # Regla clínica 2: intervalo mínimo por género no cumplido -> rechazo temporal
        if ultima_donacion_aceptada is not None:
            dias_desde_ult = (fecha_actual - ultima_donacion_aceptada).days
            if dias_desde_ult < intervalo_min:
                dias_restantes = intervalo_min - dias_desde_ult
                atenciones.append(
                    {
                        "donante_id": donante_id,
                        "fecha_atencion": fecha_actual,
                        "edad_en_atencion": edad,
                        "es_nuevo": False,
                        "estado_atencion": "Rechazado",
                        "tipo_rechazo": "Temporal",
                        "motivo_rechazo": REASON_INTERVAL_NOT_MET,
                        "dias_diferimiento": dias_restantes,
                        "tipo_donacion": "No_Aplica",
                    }
                )
                fecha_fin_diferimiento = ultima_donacion_aceptada + timedelta(
                    days=intervalo_min
                )
                # Evaluar posible retorno posterior tras cumplir intervalo
                prob_ret = RETURN_PROB_AFTER_TEMPORAL_DEFERRAL
                if edad > 60:
                    prob_ret *= RETURN_AGE_GT_60_MULTIPLIER
                if rng.random() >= prob_ret:
                    break
                espera = int(rng.integers(dias_restantes + 5, dias_restantes + 160))
                fecha_actual = fecha_actual + timedelta(days=espera)
                vino_por_cita = False
                continue

        # Evaluación clínica estándar (entrevista + hemoglobina)
        prob_rechazo = (
            BASE_REJECTION_PROB_REPEAT if ya_tuvo_aceptada else BASE_REJECTION_PROB_NEW
        )
        if sexo_biologico == "Femenino":
            prob_rechazo += 0.025  # Ligera mayor prevalencia de Hb baja
        else:
            prob_rechazo -= 0.025

        if rng.random() < prob_rechazo:
            if rng.random() < DEFINITIVE_SHARE_OF_SCREENING_REJECTIONS:
                spec_def = _elegir_motivo_definitivo(rng)
                atenciones.append(
                    {
                        "donante_id": donante_id,
                        "fecha_atencion": fecha_actual,
                        "edad_en_atencion": edad,
                        "es_nuevo": False,
                        "estado_atencion": "Rechazado",
                        "tipo_rechazo": "Definitivo",
                        "motivo_rechazo": spec_def.motivo,
                        "dias_diferimiento": None,
                        "tipo_donacion": "No_Aplica",
                    }
                )
                excluido_definitivo = True
                fecha_fin_diferimiento = None
                break

            spec_temp = _elegir_motivo_temporal(rng, sexo_biologico)
            assert spec_temp.dias_diferimiento is not None
            atenciones.append(
                {
                    "donante_id": donante_id,
                    "fecha_atencion": fecha_actual,
                    "edad_en_atencion": edad,
                    "es_nuevo": False,
                    "estado_atencion": "Rechazado",
                    "tipo_rechazo": "Temporal",
                    "motivo_rechazo": spec_temp.motivo,
                    "dias_diferimiento": spec_temp.dias_diferimiento,
                    "tipo_donacion": "No_Aplica",
                }
            )
            fecha_fin_diferimiento = fecha_actual + timedelta(
                days=spec_temp.dias_diferimiento
            )

            prob_ret = RETURN_PROB_AFTER_TEMPORAL_DEFERRAL
            if edad > 60:
                prob_ret *= RETURN_AGE_GT_60_MULTIPLIER
            if rng.random() >= prob_ret:
                break

            extra_dias = int(rng.integers(7, 240))
            fecha_actual = fecha_fin_diferimiento + timedelta(days=extra_dias)
            vino_por_cita = False
            continue

        # Atención ACEPTADA
        es_nuevo = not ya_tuvo_aceptada
        tipo_donacion, es_altruista_actual = _decidir_tipo_donacion(
            rng=rng,
            ya_tuvo_aceptada=ya_tuvo_aceptada,
            es_altruista_actual=es_altruista_actual,
            edad=edad,
            vino_por_cita=vino_por_cita,
        )
        atenciones.append(
            {
                "donante_id": donante_id,
                "fecha_atencion": fecha_actual,
                "edad_en_atencion": edad,
                "es_nuevo": es_nuevo,
                "estado_atencion": "Aceptado",
                "tipo_rechazo": "Ninguno",
                "motivo_rechazo": None,
                "dias_diferimiento": 0,
                "tipo_donacion": tipo_donacion,
            }
        )
        ya_tuvo_aceptada = True
        ultima_donacion_aceptada = fecha_actual
        fecha_fin_diferimiento = None

        # Simular probabilidad de retorno y eventual intento prematuro
        prob_retorno = (
            RETURN_PROB_AFTER_ACCEPTED_ALTRUIST
            if es_altruista_actual
            else RETURN_PROB_AFTER_ACCEPTED_REPOSICION
        )
        if edad > 60:
            prob_retorno *= RETURN_AGE_GT_60_MULTIPLIER
        if nivel_estudio in ("Universitaria", "Postgrado"):
            prob_retorno = min(0.92, prob_retorno + 0.05)

        if rng.random() >= prob_retorno:
            # No vuelve espontáneamente; simular cascada de llamadas en la cola abierta
            nuevas_llamadas, preferencia_no_llamar, fecha_cita = (
                _simular_llamadas_en_ventana(
                    rng=rng,
                    donante_id=donante_id,
                    fecha_nacimiento=fecha_nacimiento,
                    genero=genero,
                    grupo_sanguineo=grupo_sanguineo,
                    ultima_donacion_aceptada=ultima_donacion_aceptada,
                    fecha_fin_diferimiento=fecha_fin_diferimiento,
                    preferencia_no_llamar=preferencia_no_llamar,
                    fecha_limite=end_date,
                )
            )
            llamadas.extend(nuevas_llamadas)

            # Si una llamada logró agendar cita, puede reactivarse y volver
            if (
                fecha_cita is not None
                and rng.random() < POST_SCHEDULED_CALL_RETURN_BOOST + 0.45
            ):
                fecha_proxima = fecha_cita + timedelta(days=int(rng.integers(3, 21)))
                if fecha_proxima <= end_date:
                    fecha_actual = fecha_proxima
                    vino_por_cita = True
                    continue
            break

        # Calcular próxima fecha de visita (ocasionalmente prematura antes de intervalo)
        if rng.random() < PREMATURE_INTERVAL_ATTEMPT_PROB:
            delta_dias = int(rng.integers(35, intervalo_min))
            fecha_actual = ultima_donacion_aceptada + timedelta(days=delta_dias)
            vino_por_cita = False
        else:
            if es_altruista_actual:
                extra = int(rng.gamma(shape=1.8, scale=55.0))
            else:
                extra = int(rng.gamma(shape=2.0, scale=110.0))
            delta_dias = intervalo_min + max(3, min(extra, 540))
            fecha_candidata = ultima_donacion_aceptada + timedelta(days=delta_dias)

            # Simular posibles llamados previos a esta visita de retorno
            fecha_limite_llamadas = min(
                end_date, fecha_candidata - timedelta(days=1)
            )
            nuevas_llamadas, preferencia_no_llamar, fecha_cita = (
                _simular_llamadas_en_ventana(
                    rng=rng,
                    donante_id=donante_id,
                    fecha_nacimiento=fecha_nacimiento,
                    genero=genero,
                    grupo_sanguineo=grupo_sanguineo,
                    ultima_donacion_aceptada=ultima_donacion_aceptada,
                    fecha_fin_diferimiento=fecha_fin_diferimiento,
                    preferencia_no_llamar=preferencia_no_llamar,
                    fecha_limite=fecha_limite_llamadas,
                )
            )
            llamadas.extend(nuevas_llamadas)

            if fecha_cita is not None:
                fecha_actual = fecha_cita + timedelta(days=int(rng.integers(3, 18)))
                vino_por_cita = True
            else:
                fecha_actual = fecha_candidata
                vino_por_cita = False

    # Estado final del donante al corte (`end_date`)
    edad_al_corte = calcular_edad(fecha_nacimiento, end_date)
    if excluido_definitivo or edad_al_corte > MAX_DONATION_AGE:
        estado_actual = "Excluido_Definitivo"
        fin_dif_actual: Optional[date] = None
    elif fecha_fin_diferimiento is not None and end_date < fecha_fin_diferimiento:
        estado_actual = "Diferido_Temporal"
        fin_dif_actual = fecha_fin_diferimiento
    else:
        estado_actual = "Elegible"
        fin_dif_actual = None

    donante_row = {
        "donante_id": donante_id,
        "telefono": telefono,
        "sexo_biologico": sexo_biologico,
        "genero": genero,
        "fecha_nacimiento": fecha_nacimiento,
        "grupo_sanguineo": grupo_sanguineo,
        "nivel_estudio": nivel_estudio,
        "estado_elegibilidad_actual": estado_actual,
        "fecha_fin_diferimiento": fin_dif_actual,
        "preferencia_no_llamar": bool(preferencia_no_llamar),
    }
    return donante_row, atenciones, llamadas


def generar_dataset_sintetico(
    n_donantes: int = INITIAL_DONOR_POOL_SIZE,
    start_date: date = SIMULATION_START_DATE,
    end_date: date = SIMULATION_END_DATE,
    seed: int = RANDOM_SEED,
) -> SyntheticDataset:
    """Genera las tablas sintéticas normalizadas de donantes, atenciones y llamadas.

    Args:
        n_donantes: Cantidad de donantes únicos a simular en la ventana histórica.
        start_date: Fecha de inicio de la simulación.
        end_date: Fecha de término / fecha de corte de la simulación.
        seed: Semilla aleatoria para reproducibilidad exacta.

    Returns:
        `SyntheticDataset` con los tres DataFrames validados y ordenados.
    """
    rng = np.random.default_rng(seed)

    donantes_rows: List[Dict[str, Any]] = []
    atenciones_rows: List[Dict[str, Any]] = []
    llamadas_rows: List[Dict[str, Any]] = []

    for idx in range(1, n_donantes + 1):
        donante, atencs, llams = _simular_trayectoria_donante(
            rng=rng,
            indice_donante=idx,
            start_date=start_date,
            end_date=end_date,
        )
        donantes_rows.append(donante)
        atenciones_rows.extend(atencs)
        llamadas_rows.extend(llams)

    donantes_df = pd.DataFrame(donantes_rows)
    atenciones_df = pd.DataFrame(atenciones_rows)
    llamadas_df = pd.DataFrame(llamadas_rows)

    # Ordenar cronológicamente y asignar identificadores correlativos limpios
    atenciones_df = (
        atenciones_df.sort_values(
            by=["fecha_atencion", "donante_id"], kind="mergesort"
        )
        .reset_index(drop=True)
    )
    atenciones_df.insert(
        0,
        "atencion_id",
        [f"ATE-{i:06d}" for i in range(1, len(atenciones_df) + 1)],
    )
    atenciones_df["edad_en_atencion"] = atenciones_df["edad_en_atencion"].astype("int64")
    atenciones_df["es_nuevo"] = atenciones_df["es_nuevo"].astype(bool)
    atenciones_df["dias_diferimiento"] = atenciones_df["dias_diferimiento"].astype("Int64")

    if not llamadas_df.empty:
        llamadas_df = (
            llamadas_df.sort_values(
                by=["fecha_llamada", "donante_id"], kind="mergesort"
            )
            .reset_index(drop=True)
        )
        llamadas_df.insert(
            0,
            "llamada_id",
            [f"LLA-{i:06d}" for i in range(1, len(llamadas_df) + 1)],
        )
    else:
        llamadas_df = pd.DataFrame(
            columns=[
                "llamada_id",
                "donante_id",
                "fecha_llamada",
                "lista_origen",
                "resultado_llamada",
                "usuario_registro",
            ]
        )

    donantes_df["preferencia_no_llamar"] = donantes_df["preferencia_no_llamar"].astype(bool)

    return SyntheticDataset(
        donantes=donantes_df,
        atenciones=atenciones_df,
        gestion_llamadas=llamadas_df,
    )


def calcular_siguiente_mes_calendario(fecha_referencia: date) -> Tuple[date, date]:
    """Calcula el primer y último día del mes calendario siguiente a `fecha_referencia`."""
    if fecha_referencia.month == 12:
        anio, mes = fecha_referencia.year + 1, 1
    else:
        anio, mes = fecha_referencia.year, fecha_referencia.month + 1
    ultimo_dia = calendar.monthrange(anio, mes)[1]
    return date(anio, mes, 1), date(anio, mes, ultimo_dia)


def _siguiente_indice_donante(donantes_df: pd.DataFrame) -> int:
    """Obtiene el mayor índice numérico existente en `donante_id` (`DON-XXXXXX`)."""
    if donantes_df.empty:
        return 0
    max_idx = 0
    for d_id in donantes_df["donante_id"].astype(str):
        if d_id.startswith("DON-"):
            parte = d_id[4:]
            if parte.isdigit():
                max_idx = max(max_idx, int(parte))
    return max_idx


def generar_lote_mensual_sintetico(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    n_atenciones_objetivo: Optional[int] = None,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, date, date, Dict[str, int]]:
    """Genera un lote mensual sintético (~800–900 atenciones) compatible con e-Delphyn.

    Avanza exactamente 1 mes calendario desde la fecha máxima presente en `atenciones_df`,
    combinando retornos de donantes existentes que ya cumplieron su intervalo mínimo por
    género (90d Masculino / 120d Femenino y No binario) con ingresos de donantes nuevos,
    manteniendo estacionalidad mensual, rechazos temporales/definitivos y límite de 70 años.

    Args:
        donantes_df: Tabla actual de donantes en la base ampliada.
        atenciones_df: Tabla actual de atenciones en la base ampliada.
        n_atenciones_objetivo: Volumen objetivo de atenciones (si es None, usa
            estacionalidad realista entre 805 y 895 atenciones/mes).
        seed: Semilla opcional para reproducibilidad determinista.

    Returns:
        Tupla `(lote_df, fecha_inicio_mes, fecha_fin_mes, resumen_composicion)`.
    """
    if not atenciones_df.empty and not atenciones_df["fecha_atencion"].dropna().empty:
        fechas_norm = [
            f.date() if isinstance(f, pd.Timestamp) else (
                f if isinstance(f, date) else date.fromisoformat(str(f))
            )
            for f in atenciones_df["fecha_atencion"].dropna()
        ]
        fecha_max_actual = max(fechas_norm)
    else:
        fecha_max_actual = SIMULATION_END_DATE

    fecha_inicio, fecha_fin = calcular_siguiente_mes_calendario(fecha_max_actual)
    semilla_efectiva = (
        seed
        if seed is not None
        else (RANDOM_SEED + fecha_inicio.year * 100 + fecha_inicio.month)
    )
    rng = np.random.default_rng(semilla_efectiva)

    # Estacionalidad mensual realista (~805–895 atenciones/mes -> ~10.000/año)
    factores_mes = {
        1: 0.96, 2: 0.95, 3: 1.03, 4: 1.02, 5: 1.01, 6: 0.99,
        7: 0.97, 8: 1.02, 9: 1.00, 10: 1.04, 11: 1.03, 12: 0.98,
    }
    if n_atenciones_objetivo is None:
        base_mes = 845.0 * factores_mes.get(fecha_inicio.month, 1.0)
        n_total = int(np.clip(round(rng.normal(base_mes, 18.0)), 800, 900))
    else:
        n_total = max(1, int(n_atenciones_objetivo))

    # Indexar historial por donante existente para validar intervalos y modalidad previa
    ultima_aceptada_map: Dict[str, date] = {}
    modalidad_previa_map: Dict[str, str] = {}
    ya_tuvo_aceptada_set: set[str] = set()
    excluido_hist_set: set[str] = set()
    fin_dif_map: Dict[str, date] = {}

    if not atenciones_df.empty:
        at_ord = atenciones_df.sort_values(by=["fecha_atencion"], kind="mergesort")
        for row in at_ord.to_dict(orient="records"):
            d_id = str(row["donante_id"])
            f_raw = row["fecha_atencion"]
            if f_raw is None or pd.isna(f_raw):
                continue
            f_at = (
                f_raw.date()
                if isinstance(f_raw, pd.Timestamp)
                else (f_raw if isinstance(f_raw, date) else date.fromisoformat(str(f_raw)))
            )
            if str(row["tipo_rechazo"]) == "Definitivo":
                excluido_hist_set.add(d_id)
                fin_dif_map.pop(d_id, None)
            elif str(row["estado_atencion"]) == "Aceptado":
                ultima_aceptada_map[d_id] = f_at
                modalidad_previa_map[d_id] = str(row["tipo_donacion"])
                ya_tuvo_aceptada_set.add(d_id)
                fin_dif_map.pop(d_id, None)
            elif str(row["tipo_rechazo"]) == "Temporal":
                dias_dif = row["dias_diferimiento"]
                if dias_dif is not None and not pd.isna(dias_dif):
                    fin_dif_map[d_id] = f_at + timedelta(days=int(dias_dif))

    # Seleccionar pool de donantes existentes elegibles para retornar durante el mes
    candidatos_retorno: List[Tuple[Dict[str, Any], date, float]] = []
    for d_row in donantes_df.to_dict(orient="records"):
        d_id = str(d_row["donante_id"])
        if (
            str(d_row["estado_elegibilidad_actual"]) == "Excluido_Definitivo"
            or d_id in excluido_hist_set
        ):
            continue

        f_nac_raw = d_row["fecha_nacimiento"]
        f_nac = (
            f_nac_raw.date()
            if isinstance(f_nac_raw, pd.Timestamp)
            else (
                f_nac_raw
                if isinstance(f_nac_raw, date)
                else date.fromisoformat(str(f_nac_raw))
            )
        )
        if calcular_edad(f_nac, fecha_inicio) > MAX_DONATION_AGE:
            continue

        genero = str(d_row["genero"])
        intervalo_min = obtener_intervalo_minimo_dias(genero)

        fecha_min_habilitada = fecha_inicio
        ult_acept = ultima_aceptada_map.get(d_id)
        if ult_acept is not None:
            fecha_habilitada_int = ult_acept + timedelta(days=intervalo_min)
            if fecha_habilitada_int > fecha_min_habilitada:
                fecha_min_habilitada = fecha_habilitada_int

        fin_dif = fin_dif_map.get(d_id)
        fin_dif_tabla = d_row.get("fecha_fin_diferimiento")
        if fin_dif_tabla is not None and not pd.isna(fin_dif_tabla):
            f_dt = (
                fin_dif_tabla.date()
                if isinstance(fin_dif_tabla, pd.Timestamp)
                else (
                    fin_dif_tabla
                    if isinstance(fin_dif_tabla, date)
                    else date.fromisoformat(str(fin_dif_tabla))
                )
            )
            if fin_dif is None or f_dt > fin_dif:
                fin_dif = f_dt
        if fin_dif is not None and fin_dif > fecha_min_habilitada:
            fecha_min_habilitada = fin_dif

        if fecha_min_habilitada > fecha_fin:
            continue

        # Peso realista de retorno: mayor en Altruistas y recencias recientes (4to/5to mes)
        mod_prev = modalidad_previa_map.get(d_id, "Sin_Donacion_Previa")
        peso = 2.4 if mod_prev == "Altruista" else 1.0
        if ult_acept is not None:
            dias_rec = (fecha_inicio - ult_acept).days
            if dias_rec <= 210:
                peso *= 2.5
            elif dias_rec <= 365:
                peso *= 1.3
            else:
                peso *= 0.45
        if calcular_edad(f_nac, fecha_inicio) > 60:
            peso *= RETURN_AGE_GT_60_MULTIPLIER

        candidatos_retorno.append((d_row, fecha_min_habilitada, peso))

    objetivo_retornos = min(int(round(n_total * 0.47)), len(candidatos_retorno))
    objetivo_nuevos = n_total - objetivo_retornos

    filas_lote: List[Dict[str, Any]] = []

    # 1. Generar atenciones de donantes existentes que retornan
    if objetivo_retornos > 0:
        pesos_arr = np.array([c[2] for c in candidatos_retorno], dtype=float)
        pesos_arr = pesos_arr / pesos_arr.sum()
        indices_sel = rng.choice(
            len(candidatos_retorno), size=objetivo_retornos, replace=False, p=pesos_arr
        )
        for idx in indices_sel:
            d_row, fecha_min_hab, _ = candidatos_retorno[int(idx)]
            d_id = str(d_row["donante_id"])
            f_nac_raw = d_row["fecha_nacimiento"]
            f_nac = (
                f_nac_raw.date()
                if isinstance(f_nac_raw, pd.Timestamp)
                else (
                    f_nac_raw
                    if isinstance(f_nac_raw, date)
                    else date.fromisoformat(str(f_nac_raw))
                )
            )
            rango_dias = (fecha_fin - fecha_min_hab).days
            fecha_at = fecha_min_hab + timedelta(
                days=int(rng.integers(0, rango_dias + 1))
            )
            edad = calcular_edad(f_nac, fecha_at)
            sexo_bio = str(d_row["sexo_biologico"])

            # Regla clínica estricta: >70 años siempre rechazo definitivo
            if edad > MAX_DONATION_AGE:
                estado_at = "Rechazado"
                tipo_rech = "Definitivo"
                motivo_rech: Optional[str] = REASON_AGE_OVER_LIMIT
                dias_dif: Optional[int] = None
                tipo_don = "No_Aplica"
            else:
                prob_rech = BASE_REJECTION_PROB_REPEAT + (
                    0.025 if sexo_bio == "Femenino" else -0.025
                )
                if rng.random() < prob_rech:
                    estado_at = "Rechazado"
                    if rng.random() < DEFINITIVE_SHARE_OF_SCREENING_REJECTIONS:
                        spec_def = _elegir_motivo_definitivo(rng)
                        tipo_rech = "Definitivo"
                        motivo_rech = spec_def.motivo
                        dias_dif = None
                    else:
                        spec_temp = _elegir_motivo_temporal(rng, sexo_bio)
                        tipo_rech = "Temporal"
                        motivo_rech = spec_temp.motivo
                        dias_dif = spec_temp.dias_diferimiento
                    tipo_don = "No_Aplica"
                else:
                    estado_at = "Aceptado"
                    tipo_rech = "Ninguno"
                    motivo_rech = None
                    dias_dif = 0
                    ya_acept = d_id in ya_tuvo_aceptada_set
                    es_alt_prev = modalidad_previa_map.get(d_id) == "Altruista"
                    tipo_don, _ = _decidir_tipo_donacion(
                        rng=rng,
                        ya_tuvo_aceptada=ya_acept,
                        es_altruista_actual=es_alt_prev,
                        edad=edad,
                        vino_por_cita=False,
                    )

            filas_lote.append(
                {
                    "donante_id": d_id,
                    "telefono": str(d_row["telefono"]),
                    "sexo_biologico": sexo_bio,
                    "genero": str(d_row["genero"]),
                    "fecha_nacimiento": f_nac.isoformat(),
                    "grupo_sanguineo": str(d_row["grupo_sanguineo"]),
                    "nivel_estudio": str(d_row["nivel_estudio"]),
                    "fecha_atencion": fecha_at.isoformat(),
                    "estado_atencion": estado_at,
                    "tipo_rechazo": tipo_rech,
                    "motivo_rechazo": motivo_rech or "",
                    "dias_diferimiento": "" if dias_dif is None else str(dias_dif),
                    "tipo_donacion": tipo_don,
                }
            )

    # 2. Generar atenciones de donantes nuevos en el mes
    seq_donante = _siguiente_indice_donante(donantes_df)
    dias_mes = (fecha_fin - fecha_inicio).days
    for _ in range(objetivo_nuevos):
        seq_donante += 1
        d_id = f"DON-{seq_donante:06d}"
        telefono = _generar_telefono_sintetico(seq_donante)
        sexo_bio = _sample_weighted_key(rng, BIOLOGICAL_SEX_WEIGHTS)
        genero = _sample_weighted_key(rng, GENDER_GIVEN_SEX_WEIGHTS[sexo_bio])
        grupo_sang = _sample_weighted_key(rng, BLOOD_GROUP_WEIGHTS)
        nivel_est = _sample_weighted_key(rng, EDUCATION_LEVEL_WEIGHTS)

        fecha_at = fecha_inicio + timedelta(days=int(rng.integers(0, dias_mes + 1)))
        f_nac = _generar_fecha_nacimiento(rng, fecha_at)
        edad = calcular_edad(f_nac, fecha_at)

        if edad > MAX_DONATION_AGE:
            estado_at = "Rechazado"
            tipo_rech = "Definitivo"
            motivo_rech = REASON_AGE_OVER_LIMIT
            dias_dif = None
            tipo_don = "No_Aplica"
        else:
            prob_rech = BASE_REJECTION_PROB_NEW + (
                0.025 if sexo_bio == "Femenino" else -0.025
            )
            if rng.random() < prob_rech:
                estado_at = "Rechazado"
                if rng.random() < DEFINITIVE_SHARE_OF_SCREENING_REJECTIONS:
                    spec_def = _elegir_motivo_definitivo(rng)
                    tipo_rech = "Definitivo"
                    motivo_rech = spec_def.motivo
                    dias_dif = None
                else:
                    spec_temp = _elegir_motivo_temporal(rng, sexo_bio)
                    tipo_rech = "Temporal"
                    motivo_rech = spec_temp.motivo
                    dias_dif = spec_temp.dias_diferimiento
                tipo_don = "No_Aplica"
            else:
                estado_at = "Aceptado"
                tipo_rech = "Ninguno"
                motivo_rech = None
                dias_dif = 0
                tipo_don, _ = _decidir_tipo_donacion(
                    rng=rng,
                    ya_tuvo_aceptada=False,
                    es_altruista_actual=False,
                    edad=edad,
                    vino_por_cita=False,
                )

        filas_lote.append(
            {
                "donante_id": d_id,
                "telefono": telefono,
                "sexo_biologico": sexo_bio,
                "genero": genero,
                "fecha_nacimiento": f_nac.isoformat(),
                "grupo_sanguineo": grupo_sang,
                "nivel_estudio": nivel_est,
                "fecha_atencion": fecha_at.isoformat(),
                "estado_atencion": estado_at,
                "tipo_rechazo": tipo_rech,
                "motivo_rechazo": motivo_rech or "",
                "dias_diferimiento": "" if dias_dif is None else str(dias_dif),
                "tipo_donacion": tipo_don,
            }
        )

    lote_df = (
        pd.DataFrame(filas_lote)
        .sort_values(by=["fecha_atencion", "donante_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    resumen = {
        "total_lote": int(len(lote_df)),
        "donantes_nuevos_lote": int(objetivo_nuevos),
        "retornos_existentes_lote": int(objetivo_retornos),
    }
    return lote_df, fecha_inicio, fecha_fin, resumen
