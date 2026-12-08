"""Pruebas unitarias de cartera clínica, listas en cascada y STOCK CRÍTICO."""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.call_manager import (
    construir_cartera_llamados,
    filtrar_lista_cascada,
    filtrar_stock_critico,
    obtener_donantes_con_cita_activa,
)
from src.config import MODEL_FEATURE_COLUMNS
from src.models import ModelMetrics, TrainedModelBundle
from src.ui_helpers import (
    DONOR_TABLE_COLUMN_HELP,
    aplicar_filtros_cascada,
    construir_column_config_donantes,
    construir_texto_trazabilidad_cierre,
    dataframe_a_csv_bytes,
    preparar_tabla_cascada_display,
    preparar_tabla_stock_critico_display,
    resumen_stock_critico_por_grupo,
)


class _DummyProbEstimator:
    """Estimador determinista para pruebas unitarias de umbrales y reglas clínicas."""

    def __init__(self, probs_by_edad: dict[int, float], default_prob: float = 0.65) -> None:
        self._probs_by_edad = probs_by_edad
        self._default_prob = default_prob

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = np.array(
            [self._probs_by_edad.get(int(e), self._default_prob) for e in X["edad_actual"]],
            dtype=float,
        )
        return np.column_stack([1.0 - probs, probs])


def _dummy_bundle(tarea: str, estimator: Any) -> TrainedModelBundle:
    m = ModelMetrics(
        nombre_candidato="Dummy",
        n_train=10,
        n_val=5,
        tasa_positiva_train=0.5,
        tasa_positiva_val=0.5,
        roc_auc=0.8,
        pr_auc=0.8,
        brier_score=0.1,
        precision_top_decil=0.8,
        lift_top_decil=1.6,
    )
    return TrainedModelBundle(
        tarea=tarea,
        modelo_ganador="Dummy",
        criterio_seleccion="test",
        feature_columns=MODEL_FEATURE_COLUMNS,
        estimator=estimator,
        metricas_ganador=m,
        comparacion_candidatos={"Dummy": m},
        horizonte_dias=365,
        fecha_entrenamiento_utc="2026-12-08T00:00:00+00:00",
    )


def _crear_tablas_escenario(corte: date) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Crea DataFrames controlados con los casos clínicos clave."""
    donantes = pd.DataFrame(
        [
            # 1. Elegible en 4to_mes (130d), edad 30 -> prob 0.72, foco <=60
            {
                "donante_id": "DON-000001",
                "telefono": "+56 9 0000 0001",
                "sexo_biologico": "Femenino",
                "genero": "Femenino",
                "fecha_nacimiento": date(1996, 1, 10),
                "grupo_sanguineo": "O-",
                "nivel_estudio": "Universitaria",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 2. Elegible 65 años (fuera de foco reconversión >60a, pero <=70), 160d -> prob 0.62
            {
                "donante_id": "DON-000002",
                "telefono": "+56 9 0000 0002",
                "sexo_biologico": "Masculino",
                "genero": "Masculino",
                "fecha_nacimiento": date(1961, 3, 15),
                "grupo_sanguineo": "O+",
                "nivel_estudio": "Media",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 3. Masculino (hombre trans) con 100d: elegible STOCK CRÍTICO (>90d), NO listas regulares (<120d)
            {
                "donante_id": "DON-000003",
                "telefono": "+56 9 0000 0003",
                "sexo_biologico": "Femenino",
                "genero": "Masculino",
                "fecha_nacimiento": date(1991, 4, 20),
                "grupo_sanguineo": "A+",
                "nivel_estudio": "Técnico Superior",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 4. Femenino con 105d (<120d) -> NO elegible en ninguna lista ni STOCK CRÍTICO
            {
                "donante_id": "DON-000004",
                "telefono": "+56 9 0000 0004",
                "sexo_biologico": "Femenino",
                "genero": "Femenino",
                "fecha_nacimiento": date(1993, 6, 1),
                "grupo_sanguineo": "O-",
                "nivel_estudio": "Universitaria",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 5. Masculino con 80d (<90d) -> NO elegible en ninguna lista ni STOCK CRÍTICO
            {
                "donante_id": "DON-000005",
                "telefono": "+56 9 0000 0005",
                "sexo_biologico": "Masculino",
                "genero": "Masculino",
                "fecha_nacimiento": date(1988, 7, 12),
                "grupo_sanguineo": "O+",
                "nivel_estudio": "Media",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 6. Mayor de 70 años (71 años) -> JAMÁS elegible
            {
                "donante_id": "DON-000006",
                "telefono": "+56 9 0000 0006",
                "sexo_biologico": "Masculino",
                "genero": "Masculino",
                "fecha_nacimiento": date(1955, 2, 1),
                "grupo_sanguineo": "O-",
                "nivel_estudio": "Universitaria",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 7. Elegible en 8vo_mes (260d), edad 42 -> prob exactamente 0.50 (NO pasa >50%)
            {
                "donante_id": "DON-000007",
                "telefono": "+56 9 0000 0007",
                "sexo_biologico": "Femenino",
                "genero": "No binario",
                "fecha_nacimiento": date(1984, 5, 10),
                "grupo_sanguineo": "B+",
                "nivel_estudio": "Postgrado",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 8. Excluido definitivo -> JAMÁS elegible
            {
                "donante_id": "DON-000008",
                "telefono": "+56 9 0000 0008",
                "sexo_biologico": "Femenino",
                "genero": "Femenino",
                "fecha_nacimiento": date(1992, 9, 9),
                "grupo_sanguineo": "O+",
                "nivel_estudio": "Media",
                "estado_elegibilidad_actual": "Excluido_Definitivo",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 9. Preferencia no llamar = True -> excluido
            {
                "donante_id": "DON-000009",
                "telefono": "+56 9 0000 0009",
                "sexo_biologico": "Masculino",
                "genero": "Masculino",
                "fecha_nacimiento": date(1989, 10, 10),
                "grupo_sanguineo": "O+",
                "nivel_estudio": "Universitaria",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": True,
            },
            # 10. Altruista elegible hace 150 días (>=120d): NO entra en cascada (solo Reposición),
            # pero SÍ entra en STOCK CRÍTICO (>50%) sin porcentaje de conversión
            {
                "donante_id": "DON-000010",
                "telefono": "+56 9 0000 0010",
                "sexo_biologico": "Femenino",
                "genero": "Femenino",
                "fecha_nacimiento": date(1997, 4, 5),
                "grupo_sanguineo": "O-",
                "nivel_estudio": "Universitaria",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
        ]
    )

    atenciones = pd.DataFrame(
        [
            ("ATE-000001", "DON-000001", corte - timedelta(days=130), 30, True, "Aceptado", "Ninguno", None, 0, "Reposición"),
            ("ATE-000002", "DON-000002", corte - timedelta(days=160), 65, True, "Aceptado", "Ninguno", None, 0, "Reposición"),
            ("ATE-000003", "DON-000003", corte - timedelta(days=100), 35, True, "Aceptado", "Ninguno", None, 0, "Altruista"),
            ("ATE-000004", "DON-000004", corte - timedelta(days=105), 33, True, "Aceptado", "Ninguno", None, 0, "Altruista"),
            ("ATE-000005", "DON-000005", corte - timedelta(days=80), 38, True, "Aceptado", "Ninguno", None, 0, "Altruista"),
            ("ATE-000006", "DON-000006", corte - timedelta(days=200), 70, True, "Aceptado", "Ninguno", None, 0, "Altruista"),
            ("ATE-000007", "DON-000007", corte - timedelta(days=260), 42, True, "Aceptado", "Ninguno", None, 0, "Reposición"),
            ("ATE-000008", "DON-000008", corte - timedelta(days=200), 34, True, "Aceptado", "Ninguno", None, 0, "Reposición"),
            ("ATE-000009", "DON-000009", corte - timedelta(days=150), 37, True, "Aceptado", "Ninguno", None, 0, "Reposición"),
            ("ATE-000010", "DON-000010", corte - timedelta(days=150), 29, True, "Aceptado", "Ninguno", None, 0, "Altruista"),
        ],
        columns=[
            "atencion_id",
            "donante_id",
            "fecha_atencion",
            "edad_en_atencion",
            "es_nuevo",
            "estado_atencion",
            "tipo_rechazo",
            "motivo_rechazo",
            "dias_diferimiento",
            "tipo_donacion",
        ],
    )

    llamadas = pd.DataFrame(
        columns=[
            "llamada_id",
            "donante_id",
            "fecha_llamada",
            "lista_origen",
            "resultado_llamada",
            "usuario_registro",
        ]
    )
    return donantes, atenciones, llamadas


def test_reglas_clinicas_cascada_y_stock_critico() -> None:
    """Verifica >50% en STOCK CRÍTICO, exclusión de >70a, excluidos e intervalos."""
    corte = date(2026, 12, 31)
    donantes, atenciones, llamadas = _crear_tablas_escenario(corte)

    ret_bundle = _dummy_bundle(
        "prob_retorno",
        _DummyProbEstimator({29: 0.85, 30: 0.72, 65: 0.62, 35: 0.81, 42: 0.50}, default_prob=0.90),
    )
    conv_bundle = _dummy_bundle(
        "prob_conversion_altruista",
        _DummyProbEstimator({29: 0.40, 30: 0.25, 65: 0.06, 35: 0.30, 42: 0.14}, default_prob=0.20),
    )

    cartera = construir_cartera_llamados(
        donantes_df=donantes,
        atenciones_df=atenciones,
        llamadas_df=llamadas,
        fecha_corte=corte,
        modelo_retorno=ret_bundle,
        modelo_conversion=conv_bundle,
    )

    ids_cartera = set(cartera["donante_id"])
    assert "DON-000004" not in ids_cartera  # Femenino 105d < 120d
    assert "DON-000005" not in ids_cartera  # Masculino 80d < 90d
    assert "DON-000006" not in ids_cartera  # 71 años > 70
    assert "DON-000008" not in ids_cartera  # Excluido_Definitivo
    assert "DON-000009" not in ids_cartera  # preferencia_no_llamar=True
    assert ids_cartera == {"DON-000001", "DON-000002", "DON-000003", "DON-000007", "DON-000010"}

    # Regla de dominio: Altruistas no tienen probabilidad numérica de conversión
    altruistas_cartera = cartera[cartera["modalidad_previa"] == "Altruista"]
    assert set(altruistas_cartera["donante_id"]) == {"DON-000003", "DON-000010"}
    assert altruistas_cartera["prob_conversion_altruista"].isna().all()
    assert (altruistas_cartera["etiqueta_conversion"] == "Ya es Altruista").all()

    fila_65 = cartera[cartera["donante_id"] == "DON-000002"].iloc[0]
    assert fila_65["foco_reconversion_texto"] == "Fuera de foco reconversión (>60a)"
    fila_30 = cartera[cartera["donante_id"] == "DON-000001"].iloc[0]
    assert fila_30["foco_reconversion_texto"] == "Foco reconversión (≤60a)"

    # (a) Listas regulares en cascada: SOLO Reposición y >= 120 días
    cascada = filtrar_lista_cascada(cartera, lista_seleccionada="Todas")
    assert set(cascada["donante_id"]) == {"DON-000001", "DON-000002", "DON-000007"}
    assert (cascada["modalidad_previa"] == "Reposición").all()
    assert "DON-000003" not in set(cascada["donante_id"])  # Altruista y <120d
    assert "DON-000010" not in set(cascada["donante_id"])  # Altruista (aunque >=120d)

    # (b) STOCK CRÍTICO (>50% estricto): incluye AMBOS (Reposición y Altruista)
    stock_all = filtrar_stock_critico(cartera, umbral_retorno=0.50, grupo_sanguineo="Todos")
    assert set(stock_all["donante_id"]) == {"DON-000001", "DON-000002", "DON-000003", "DON-000010"}
    assert set(stock_all["modalidad_previa"].unique()) == {"Reposición", "Altruista"}
    assert (stock_all["prob_retorno"] > 0.50).all()
    assert stock_all.iloc[0]["donante_id"] == "DON-000010"  # Mayor prob_retorno (0.85)

    stock_oneg = filtrar_stock_critico(cartera, umbral_retorno=0.50, grupo_sanguineo="O-")
    assert list(stock_oneg["donante_id"]) == ["DON-000010", "DON-000001"]

    # (c) En la tabla de STOCK CRÍTICO, los Altruista NO muestran porcentaje de conversión
    tabla_stock = preparar_tabla_stock_critico_display(stock_all)
    filas_alt_ui = tabla_stock[tabla_stock["Modalidad Previa"] == "Altruista"]
    filas_rep_ui = tabla_stock[tabla_stock["Modalidad Previa"] == "Reposición"]
    assert (filas_alt_ui["Prob. Conversión Altruista"] == "Ya es Altruista").all()
    assert not filas_alt_ui["Prob. Conversión Altruista"].str.contains("%").any()
    assert filas_rep_ui["Prob. Conversión Altruista"].str.endswith("%").all()


def test_exclusion_cita_activa_en_historial() -> None:
    """Si el historial tiene una Cita_Agendada activa, se excluye de cartera y STOCK CRÍTICO."""
    corte = date(2026, 12, 31)
    donantes, atenciones, _ = _crear_tablas_escenario(corte)
    llamadas = pd.DataFrame(
        [
            {
                "llamada_id": "LLA-000001",
                "donante_id": "DON-000001",
                "fecha_llamada": corte - timedelta(days=5),
                "lista_origen": "4to_mes",
                "resultado_llamada": "Cita_Agendada",
                "usuario_registro": "edelphyn_sync",
            }
        ]
    )

    citas = obtener_donantes_con_cita_activa(atenciones, llamadas, corte)
    assert citas == {"DON-000001"}

    ret_bundle = _dummy_bundle("prob_retorno", _DummyProbEstimator({}, default_prob=0.75))
    conv_bundle = _dummy_bundle("prob_conversion_altruista", _DummyProbEstimator({}, default_prob=0.20))
    cartera = construir_cartera_llamados(
        donantes, atenciones, llamadas, corte, ret_bundle, conv_bundle
    )
    assert "DON-000001" not in set(cartera["donante_id"])


def test_ui_helpers_filtros_tablas_y_csv() -> None:
    """Valida filtros interactivos, formato de tablas Streamlit y exportación CSV."""
    corte = date(2026, 12, 31)
    donantes, atenciones, llamadas = _crear_tablas_escenario(corte)
    ret_bundle = _dummy_bundle("prob_retorno", _DummyProbEstimator({}, default_prob=0.68))
    conv_bundle = _dummy_bundle("prob_conversion_altruista", _DummyProbEstimator({}, default_prob=0.19))

    cartera = construir_cartera_llamados(
        donantes, atenciones, llamadas, corte, ret_bundle, conv_bundle
    )
    cascada = filtrar_lista_cascada(cartera, "Todas")

    solo_foco = aplicar_filtros_cascada(cascada, solo_foco_reconversion=True)
    assert "DON-000002" not in set(solo_foco["donante_id"])

    busq = aplicar_filtros_cascada(cascada, texto_busqueda="0000 0001")
    assert list(busq["donante_id"]) == ["DON-000001"]

    tabla_c = preparar_tabla_cascada_display(cascada)
    assert list(tabla_c.columns[:3]) == ["ID Donante", "Teléfono", "Prob. Retorno"]
    assert tabla_c.iloc[0]["Prob. Retorno"] == "68.0%"

    tabla_s = preparar_tabla_stock_critico_display(filtrar_stock_critico(cartera))
    csv_bytes = dataframe_a_csv_bytes(tabla_s)
    assert len(csv_bytes) > 0

    # Verificar column_config con ayudas emergentes (help) en cascada y STOCK CRÍTICO
    cfg_cascada = construir_column_config_donantes(list(tabla_c.columns))
    for col_req in (
        "Prob. Retorno",
        "Nivel Retorno",
        "Prob. Conversión Altruista",
        "Nivel Conversión",
    ):
        assert col_req in cfg_cascada
        assert cfg_cascada[col_req].get("help") == DONOR_TABLE_COLUMN_HELP[col_req]
        assert len(str(cfg_cascada[col_req].get("help", ""))) > 20

    cfg_stock = construir_column_config_donantes(list(tabla_s.columns))
    assert "Prob. Retorno" in cfg_stock
    assert "Prob. Conversión Altruista" in cfg_stock
    assert "365" in str(cfg_stock["Prob. Retorno"].get("help", ""))
    assert "540" in str(cfg_stock["Prob. Conversión Altruista"].get("help", ""))

    # Verificar resumen rápido por grupo sanguíneo en STOCK CRÍTICO y texto de trazabilidad
    conteos_grp = resumen_stock_critico_por_grupo(filtrar_stock_critico(cartera))
    assert conteos_grp["Todos"] == len(filtrar_stock_critico(cartera))
    assert conteos_grp["O-"] == 2
    assert conteos_grp["O+"] == 1
    assert conteos_grp["A+"] == 1

    traza_base = construir_texto_trazabilidad_cierre(None, None, corte)
    assert "2026-12-31" in traza_base
