"""Reglas clínicas puras de elegibilidad, intervalos y cascada de llamados.

Este módulo encapsula exclusivamente lógica de negocio determinista y pura
(sin I/O ni dependencia de base de datos) para ser reutilizado tanto por el
simulador histórico como por futuros pipelines de ML y la aplicación Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Optional

from src.config import (
    EIGHTH_MONTH_MIN_DAYS,
    FIFTH_MONTH_MIN_DAYS,
    GENDERS,
    MAX_DONATION_AGE,
    MIN_DONATION_AGE,
    MIN_INTERVAL_DAYS_MALE_GENDER,
    MIN_INTERVAL_DAYS_OTHER_GENDER,
    RECONVERSION_TARGET_MAX_AGE,
    REGULAR_LIST_MIN_DAYS,
)


@dataclass(frozen=True)
class ResultadoElegibilidad:
    """Resultado estructurado de la evaluación clínica de elegibilidad."""

    elegible: bool
    motivo_no_elegible: Optional[str]
    edad_en_corte: int
    intervalo_minimo_dias: int
    dias_desde_ultima_donacion: Optional[int]
    dias_restantes_intervalo: int
    dias_restantes_diferimiento: int
    prioridad_reconversion: str


def calcular_edad(fecha_nacimiento: date, fecha_referencia: date) -> int:
    """Calcula la edad exacta en años cumplidos a una fecha de referencia.

    Args:
        fecha_nacimiento: Fecha de nacimiento del donante.
        fecha_referencia: Fecha en la que se evalúa la edad.

    Returns:
        Edad en años cumplidos (entero).

    Raises:
        ValueError: Si `fecha_referencia` es anterior a `fecha_nacimiento`.
    """
    if fecha_referencia < fecha_nacimiento:
        raise ValueError(
            "La fecha de referencia no puede ser anterior a la fecha de nacimiento."
        )
    cumplio_este_anio = (fecha_referencia.month, fecha_referencia.day) >= (
        fecha_nacimiento.month,
        fecha_nacimiento.day,
    )
    return fecha_referencia.year - fecha_nacimiento.year - (0 if cumplio_este_anio else 1)


def obtener_intervalo_minimo_dias(genero: str) -> int:
    """Retorna el intervalo mínimo en días entre donaciones aceptadas según género.

    Criterio clínico hematológico aplicado:
    - Género 'Masculino' (incluyendo hombres trans): 90 días (3 meses).
    - Género 'Femenino' o 'No binario': 120 días (4 meses).

    Args:
        genero: Identidad de género registrada del donante.

    Returns:
        Número mínimo de días requeridos entre dos donaciones efectivas.

    Raises:
        ValueError: Si el género no pertenece al catálogo controlado.
    """
    if genero not in GENDERS:
        raise ValueError(f"Género no reconocido: '{genero}'. Esperado uno de {GENDERS}.")
    if genero == "Masculino":
        return MIN_INTERVAL_DAYS_MALE_GENDER
    return MIN_INTERVAL_DAYS_OTHER_GENDER


def clasificar_prioridad_reconversion(edad: int) -> str:
    """Clasifica la prioridad de campaña de reconversión a donante altruista.

    Regla de negocio:
    - 17 a 60 años: foco ideal de reconversión ('Alta_Prioridad').
    - 61 a 70 años: puede donar si cumple requisitos, pero es 'Baja_Prioridad'.
    - Menor de 17 o mayor de 70 años: 'No_Elegible_Edad'.

    Args:
        edad: Edad cumplida del donante.

    Returns:
        Etiqueta de prioridad de reconversión.
    """
    if edad < MIN_DONATION_AGE or edad > MAX_DONATION_AGE:
        return "No_Elegible_Edad"
    if edad <= RECONVERSION_TARGET_MAX_AGE:
        return "Alta_Prioridad"
    return "Baja_Prioridad"


def es_foco_reconversion_altruista(edad: int) -> bool:
    """Indica si el donante está dentro del rango etario objetivo (17 a 60 años)."""
    return MIN_DONATION_AGE <= edad <= RECONVERSION_TARGET_MAX_AGE


def dias_desde_ultima_donacion_aceptada(
    fechas_donaciones_aceptadas: Iterable[date],
    fecha_corte: date,
) -> Optional[int]:
    """Calcula los días transcurridos desde la última donación aceptada <= fecha_corte.

    Args:
        fechas_donaciones_aceptadas: Colección de fechas de atenciones aceptadas.
        fecha_corte: Fecha de evaluación.

    Returns:
        Cantidad de días desde la última donación aceptada, o `None` si no
        existen donaciones aceptadas previas o iguales a `fecha_corte`.
    """
    fechas_validas = [f for f in fechas_donaciones_aceptadas if f <= fecha_corte]
    if not fechas_validas:
        return None
    ultima = max(fechas_validas)
    return (fecha_corte - ultima).days


def evaluar_elegibilidad(
    fecha_nacimiento: date,
    genero: str,
    estado_elegibilidad_actual: str,
    fecha_fin_diferimiento: Optional[date],
    ultima_donacion_aceptada: Optional[date],
    fecha_corte: date,
) -> ResultadoElegibilidad:
    """Evalúa integralmente si un donante es elegible para donar en `fecha_corte`.

    Verifica en orden:
    1. Tope etario clínico (17 <= edad <= 70).
    2. Ausencia de exclusión definitiva.
    3. Cumplimiento de fin de diferimiento temporal.
    4. Cumplimiento del intervalo mínimo por género desde la última donación aceptada.

    Args:
        fecha_nacimiento: Fecha de nacimiento del donante.
        genero: Género registrado del donante.
        estado_elegibilidad_actual: Estado vigente ('Elegible', 'Diferido_Temporal',
            'Excluido_Definitivo').
        fecha_fin_diferimiento: Fecha en que expira un diferimiento temporal, o None.
        ultima_donacion_aceptada: Fecha de la última donación efectiva, o None.
        fecha_corte: Fecha en la que se evalúa la elegibilidad.

    Returns:
        Instancia de `ResultadoElegibilidad` con detalle completo.
    """
    edad = calcular_edad(fecha_nacimiento, fecha_corte)
    intervalo_min = obtener_intervalo_minimo_dias(genero)
    prioridad = clasificar_prioridad_reconversion(edad)

    dias_ultima: Optional[int] = None
    dias_restantes_intervalo = 0
    if ultima_donacion_aceptada is not None:
        if ultima_donacion_aceptada > fecha_corte:
            dias_ultima = (fecha_corte - ultima_donacion_aceptada).days
            dias_restantes_intervalo = intervalo_min - dias_ultima
        else:
            dias_ultima = (fecha_corte - ultima_donacion_aceptada).days
            dias_restantes_intervalo = max(0, intervalo_min - dias_ultima)

    dias_restantes_diferimiento = 0
    if fecha_fin_diferimiento is not None and fecha_corte < fecha_fin_diferimiento:
        dias_restantes_diferimiento = (fecha_fin_diferimiento - fecha_corte).days

    if edad < MIN_DONATION_AGE:
        return ResultadoElegibilidad(
            elegible=False,
            motivo_no_elegible="Menor de edad mínima (<17 años)",
            edad_en_corte=edad,
            intervalo_minimo_dias=intervalo_min,
            dias_desde_ultima_donacion=dias_ultima,
            dias_restantes_intervalo=dias_restantes_intervalo,
            dias_restantes_diferimiento=dias_restantes_diferimiento,
            prioridad_reconversion=prioridad,
        )

    if edad > MAX_DONATION_AGE:
        return ResultadoElegibilidad(
            elegible=False,
            motivo_no_elegible="Supera límite etario >70 años",
            edad_en_corte=edad,
            intervalo_minimo_dias=intervalo_min,
            dias_desde_ultima_donacion=dias_ultima,
            dias_restantes_intervalo=dias_restantes_intervalo,
            dias_restantes_diferimiento=dias_restantes_diferimiento,
            prioridad_reconversion=prioridad,
        )

    if estado_elegibilidad_actual == "Excluido_Definitivo":
        return ResultadoElegibilidad(
            elegible=False,
            motivo_no_elegible="Excluido definitivo",
            edad_en_corte=edad,
            intervalo_minimo_dias=intervalo_min,
            dias_desde_ultima_donacion=dias_ultima,
            dias_restantes_intervalo=dias_restantes_intervalo,
            dias_restantes_diferimiento=dias_restantes_diferimiento,
            prioridad_reconversion=prioridad,
        )

    if dias_restantes_diferimiento > 0 or (
        estado_elegibilidad_actual == "Diferido_Temporal"
        and fecha_fin_diferimiento is None
    ):
        return ResultadoElegibilidad(
            elegible=False,
            motivo_no_elegible="Diferimiento temporal vigente",
            edad_en_corte=edad,
            intervalo_minimo_dias=intervalo_min,
            dias_desde_ultima_donacion=dias_ultima,
            dias_restantes_intervalo=dias_restantes_intervalo,
            dias_restantes_diferimiento=dias_restantes_diferimiento,
            prioridad_reconversion=prioridad,
        )

    if dias_ultima is not None and dias_ultima < intervalo_min:
        return ResultadoElegibilidad(
            elegible=False,
            motivo_no_elegible="Intervalo mínimo no cumplido",
            edad_en_corte=edad,
            intervalo_minimo_dias=intervalo_min,
            dias_desde_ultima_donacion=dias_ultima,
            dias_restantes_intervalo=dias_restantes_intervalo,
            dias_restantes_diferimiento=dias_restantes_diferimiento,
            prioridad_reconversion=prioridad,
        )

    return ResultadoElegibilidad(
        elegible=True,
        motivo_no_elegible=None,
        edad_en_corte=edad,
        intervalo_minimo_dias=intervalo_min,
        dias_desde_ultima_donacion=dias_ultima,
        dias_restantes_intervalo=0,
        dias_restantes_diferimiento=0,
        prioridad_reconversion=prioridad,
    )


def es_elegible_para_donar(
    fecha_nacimiento: date,
    genero: str,
    estado_elegibilidad_actual: str,
    fecha_fin_diferimiento: Optional[date],
    ultima_donacion_aceptada: Optional[date],
    fecha_corte: date,
) -> bool:
    """Indica si un donante cumple todos los criterios clínicos para donar.

    Verifica edad <= 70 (y >= 17), no estar excluido definitivo, diferimiento
    temporal vencido y cumplimiento del intervalo mínimo por género (>=90 días
    para Masculino, >=120 días para Femenino o No binario).
    """
    return evaluar_elegibilidad(
        fecha_nacimiento=fecha_nacimiento,
        genero=genero,
        estado_elegibilidad_actual=estado_elegibilidad_actual,
        fecha_fin_diferimiento=fecha_fin_diferimiento,
        ultima_donacion_aceptada=ultima_donacion_aceptada,
        fecha_corte=fecha_corte,
    ).elegible


def obtener_tramo_base_cascada(dias_desde_ultima: int) -> Optional[str]:
    """Determina el tramo base de cascada regular según días desde última donación.

    Retorna None si han transcurrido menos de 120 días (4 meses).
    """
    if dias_desde_ultima < REGULAR_LIST_MIN_DAYS:
        return None
    if dias_desde_ultima < FIFTH_MONTH_MIN_DAYS:
        return "4to_mes"
    if dias_desde_ultima < EIGHTH_MONTH_MIN_DAYS:
        return "5to_mes"
    return "8vo_mes"


def contar_llamadas_en_tramo_actual(
    llamadas_donante: Iterable[tuple[date, str]],
    ultima_donacion_aceptada: Optional[date],
    fecha_corte: date,
) -> int:
    """Cuenta llamadas previas en el tramo de cascada vigente tras la última donación.

    Args:
        llamadas_donante: Pares `(fecha_llamada, lista_origen)` del donante.
        ultima_donacion_aceptada: Fecha de la última donación aceptada <= fecha_corte.
        fecha_corte: Fecha de evaluación.

    Returns:
        Número de contactos ya registrados en el tramo base vigente (o su rellamado).
    """
    if ultima_donacion_aceptada is None or ultima_donacion_aceptada > fecha_corte:
        return 0
    dias = (fecha_corte - ultima_donacion_aceptada).days
    tramo_base = obtener_tramo_base_cascada(dias)
    if tramo_base is None:
        return 0
    listas_tramo = {tramo_base, f"{tramo_base}_rellamado"}
    return sum(
        1
        for fecha_llamada, lista_origen in llamadas_donante
        if ultima_donacion_aceptada < fecha_llamada <= fecha_corte
        and lista_origen in listas_tramo
    )


def clasificar_lista_cascada(
    fecha_nacimiento: date,
    genero: str,
    estado_elegibilidad_actual: str,
    fecha_fin_diferimiento: Optional[date],
    ultima_donacion_aceptada: Optional[date],
    preferencia_no_llamar: bool,
    fecha_corte: date,
    llamadas_en_tramo_actual: int = 0,
    permitir_stock_critico: bool = False,
) -> Optional[str]:
    """Asigna a un donante elegible su lista de llamado en cascada en `fecha_corte`.

    Reglas estrictas garantizadas:
    - Si `preferencia_no_llamar` es True -> None.
    - Si no es elegible (`es_elegible_para_donar` es False, incluyendo edad > 70,
      exclusión definitiva, diferimiento vigente o intervalo mínimo incumplido) -> None.
    - Si nunca ha tenido una donación aceptada previa -> None.
    - En listas regulares (`4to_mes`, `5to_mes`, `8vo_mes` y sus tramos de `rellamado`),
      JAMÁS aparece alguien con menos de su intervalo mínimo ni menos de 120 días (4 meses).
    - Si `permitir_stock_critico=True` y el donante es clínicamente elegible pero lleva
      entre 90 y 119 días (género Masculino), se clasifica en `'stock_critico'`.

    Args:
        fecha_nacimiento: Fecha de nacimiento del donante.
        genero: Género del donante.
        estado_elegibilidad_actual: Estado vigente del donante.
        fecha_fin_diferimiento: Fecha de término de diferimiento temporal, o None.
        ultima_donacion_aceptada: Fecha de última donación efectiva, o None.
        preferencia_no_llamar: Si el donante solicitó no ser contactado.
        fecha_corte: Fecha de corte para clasificar listas.
        llamadas_en_tramo_actual: Cantidad de intentos previos sin donación en el
            tramo actual (>=1 deriva a `*_rellamado`).
        permitir_stock_critico: Si se habilita la asignación excepcional a `stock_critico`
            para donantes elegibles con 90–119 días desde su última donación.

    Returns:
        Nombre de la lista de cascada asignada o `None` si no corresponde llamar.
    """
    if preferencia_no_llamar:
        return None

    resultado = evaluar_elegibilidad(
        fecha_nacimiento=fecha_nacimiento,
        genero=genero,
        estado_elegibilidad_actual=estado_elegibilidad_actual,
        fecha_fin_diferimiento=fecha_fin_diferimiento,
        ultima_donacion_aceptada=ultima_donacion_aceptada,
        fecha_corte=fecha_corte,
    )
    if not resultado.elegible:
        return None

    dias = resultado.dias_desde_ultima_donacion
    if dias is None:
        return None

    # Doble barrera clínica: nunca bajo el intervalo mínimo ni <4 meses en listas regulares
    if dias < resultado.intervalo_minimo_dias:
        return None

    tramo_base = obtener_tramo_base_cascada(dias)
    if tramo_base is None:
        return "stock_critico" if permitir_stock_critico else None

    if llamadas_en_tramo_actual >= 1:
        return f"{tramo_base}_rellamado"
    return tramo_base
