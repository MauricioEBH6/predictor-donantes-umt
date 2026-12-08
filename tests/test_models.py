"""Pruebas unitarias de ingeniería de features, modelos predictivos y puntuación clínica."""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Asegura resolución del paquete `src` al invocar `pytest` directamente
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_CUTOFF_DATE,
    MAX_DONATION_AGE,
    MODEL_FEATURE_COLUMNS,
    SIMULATION_END_DATE,
    SIMULATION_START_DATE,
)
from src.data_generator import SyntheticDataset, generar_dataset_sintetico
from src.features import (
    construir_features_donantes_en_corte,
    construir_features_por_atencion,
)
from src.models import (
    SCORED_OUTPUT_COLUMNS,
    entrenar_y_guardar_todos,
    load_model_bundle,
    score_donantes,
)


@pytest.fixture(scope="module")
def mini_dataset() -> SyntheticDataset:
    """Dataset sintético compacto y determinista para pruebas rápidas de ML."""
    return generar_dataset_sintetico(
        n_donantes=750,
        start_date=SIMULATION_START_DATE,
        end_date=SIMULATION_END_DATE,
        seed=77,
    )


@pytest.fixture(scope="module")
def modelos_entrenados(
    mini_dataset: SyntheticDataset,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict:
    """Entrena y persiste ambos modelos en un directorio temporal."""
    models_dir = tmp_path_factory.mktemp("models_test")
    return entrenar_y_guardar_todos(
        donantes_df=mini_dataset.donantes,
        atenciones_df=mini_dataset.atenciones,
        llamadas_df=mini_dataset.gestion_llamadas,
        models_dir=models_dir,
    )


def test_features_sin_data_leakage_temporal(mini_dataset: SyntheticDataset) -> None:
    """Agregar atenciones o llamadas futuras NO debe alterar features en fecha de corte."""
    corte = date(2024, 6, 30)
    donantes = mini_dataset.donantes.head(40).copy()
    ids = set(donantes["donante_id"])

    atenciones_sub = mini_dataset.atenciones[
        mini_dataset.atenciones["donante_id"].isin(ids)
    ].copy()
    llamadas_sub = mini_dataset.gestion_llamadas[
        mini_dataset.gestion_llamadas["donante_id"].isin(ids)
    ].copy()

    # Features usando toda la historia vs usando solo registros <= corte
    f_con_futuro = construir_features_donantes_en_corte(
        donantes_df=donantes,
        atenciones_df=atenciones_sub,
        llamadas_df=llamadas_sub,
        fecha_corte=corte,
        solo_con_historial=False,
        usar_estado_actual_tabla=False,
    )
    f_solo_pasado = construir_features_donantes_en_corte(
        donantes_df=donantes,
        atenciones_df=atenciones_sub[atenciones_sub["fecha_atencion"] <= corte],
        llamadas_df=llamadas_sub[llamadas_sub["fecha_llamada"] <= corte],
        fecha_corte=corte,
        solo_con_historial=False,
        usar_estado_actual_tabla=False,
    )

    pd.testing.assert_frame_equal(
        f_con_futuro[list(MODEL_FEATURE_COLUMNS)].reset_index(drop=True),
        f_solo_pasado[list(MODEL_FEATURE_COLUMNS)].reset_index(drop=True),
    )


def test_features_por_atencion_contrato_columnas(mini_dataset: SyntheticDataset) -> None:
    """La vista por atención debe entregar todas las columnas del contrato."""
    donantes = mini_dataset.donantes.head(30)
    ids = set(donantes["donante_id"])
    atenciones = mini_dataset.atenciones[mini_dataset.atenciones["donante_id"].isin(ids)]
    llamadas = mini_dataset.gestion_llamadas[
        mini_dataset.gestion_llamadas["donante_id"].isin(ids)
    ]

    df_at = construir_features_por_atencion(donantes, atenciones, llamadas)
    assert len(df_at) == len(atenciones)
    for col in MODEL_FEATURE_COLUMNS:
        assert col in df_at.columns


def test_entrenamiento_y_persistencia_modelos(modelos_entrenados: dict) -> None:
    """Verifica entrenamiento comparativo, métricas válidas y recarga desde joblib."""
    bundle_ret = modelos_entrenados["bundle_retorno"]
    bundle_conv = modelos_entrenados["bundle_conversion"]
    paths = modelos_entrenados["paths"]

    assert paths["retorno"].exists()
    assert paths["conversion"].exists()
    assert paths["metadata"].exists()

    for bundle in (bundle_ret, bundle_conv):
        assert set(bundle.comparacion_candidatos.keys()) == {
            "LogisticRegression",
            "HistGradientBoosting",
        }
        assert bundle.modelo_ganador in bundle.comparacion_candidatos
        m = bundle.metricas_ganador
        assert 0.50 <= m.roc_auc <= 1.0
        assert 0.0 <= m.pr_auc <= 1.0
        assert 0.0 <= m.brier_score <= 1.0
        assert 0.0 <= m.precision_top_decil <= 1.0

    recargado_ret = load_model_bundle(paths["retorno"])
    recargado_conv = load_model_bundle(paths["conversion"])
    assert recargado_ret.tarea == "prob_retorno"
    assert recargado_conv.tarea == "prob_conversion_altruista"


def test_score_donantes_probabilidades_validas_y_sin_nan(
    mini_dataset: SyntheticDataset,
    modelos_entrenados: dict,
) -> None:
    """Las puntuaciones deben estar en [0, 1], sin NaN y con etiquetas válidas."""
    scored = score_donantes(
        donantes_df=mini_dataset.donantes,
        atenciones_df=mini_dataset.atenciones,
        llamadas_df=mini_dataset.gestion_llamadas,
        fecha_corte=DEFAULT_CUTOFF_DATE,
        modelo_retorno=modelos_entrenados["bundle_retorno"],
        modelo_conversion=modelos_entrenados["bundle_conversion"],
        solo_elegibles=True,
        incluir_no_llamar=False,
    )

    assert not scored.empty
    assert list(scored.columns) == list(SCORED_OUTPUT_COLUMNS)
    assert not scored["prob_retorno"].isna().any()
    assert ((scored["prob_retorno"] >= 0.0) & (scored["prob_retorno"] <= 1.0)).all()

    etiquetas_validas = {"Alta", "Media", "Baja"}
    assert set(scored["etiqueta_retorno"].unique()).issubset(etiquetas_validas)

    # Regla de dominio: conversión altruista aplica SOLO a quienes NO son Altruista
    mask_alt = scored["modalidad_previa"] == "Altruista"
    no_alt = scored[~mask_alt]
    ya_alt = scored[mask_alt]

    assert not no_alt.empty
    assert not no_alt["prob_conversion_altruista"].isna().any()
    assert (
        (no_alt["prob_conversion_altruista"] >= 0.0)
        & (no_alt["prob_conversion_altruista"] <= 1.0)
    ).all()
    assert set(no_alt["etiqueta_conversion"].unique()).issubset(etiquetas_validas)

    if not ya_alt.empty:
        assert ya_alt["prob_conversion_altruista"].isna().all()
        assert (ya_alt["etiqueta_conversion"] == "Ya es Altruista").all()


def test_guardas_clinicas_excluyen_definitivos_mayores_70_y_casos_borde(
    modelos_entrenados: dict,
) -> None:
    """Jamás debe filtrar excluidos definitivos ni >70 años; maneja donantes nuevos y vacío."""
    corte = date(2026, 12, 31)

    donantes_borde = pd.DataFrame(
        [
            # 1. Excluido definitivo (aunque joven y con última donación hace 200d)
            {
                "donante_id": "DON-EXCL-01",
                "telefono": "+56 9 0000 9001",
                "sexo_biologico": "Femenino",
                "genero": "Femenino",
                "fecha_nacimiento": date(1990, 5, 1),
                "grupo_sanguineo": "O+",
                "nivel_estudio": "Universitaria",
                "estado_elegibilidad_actual": "Excluido_Definitivo",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 2. Mayor de 70 años (71 años) incluso si tabla dijera 'Elegible'
            {
                "donante_id": "DON-EDAD-71",
                "telefono": "+56 9 0000 9002",
                "sexo_biologico": "Masculino",
                "genero": "Masculino",
                "fecha_nacimiento": date(1955, 6, 15),
                "grupo_sanguineo": "A+",
                "nivel_estudio": "Media",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 3. Elegible con preferencia_no_llamar=True (excluido por defecto)
            {
                "donante_id": "DON-NOLLAM-03",
                "telefono": "+56 9 0000 9003",
                "sexo_biologico": "Masculino",
                "genero": "Masculino",
                "fecha_nacimiento": date(1988, 3, 10),
                "grupo_sanguineo": "O-",
                "nivel_estudio": "Universitaria",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": True,
            },
            # 4. Donante nuevo elegible SIN historial de atenciones (caso borde de imputación)
            {
                "donante_id": "DON-NUEVO-04",
                "telefono": "+56 9 0000 9004",
                "sexo_biologico": "Femenino",
                "genero": "Masculino",  # Hombre trans (intervalo 90d)
                "fecha_nacimiento": date(1998, 8, 20),
                "grupo_sanguineo": "B+",
                "nivel_estudio": "Técnico Superior",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            # 5. Donante de reposición elegible hace 140 días (debe pasar y puntuarse bien)
            {
                "donante_id": "DON-ACTIVO-05",
                "telefono": "+56 9 0000 9005",
                "sexo_biologico": "Femenino",
                "genero": "Femenino",
                "fecha_nacimiento": date(1994, 4, 12),
                "grupo_sanguineo": "O+",
                "nivel_estudio": "Universitaria",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
        ]
    )

    atenciones_borde = pd.DataFrame(
        [
            {
                "atencion_id": "ATE-B01",
                "donante_id": "DON-ACTIVO-05",
                "fecha_atencion": corte - timedelta(days=140),
                "edad_en_atencion": 32,
                "es_nuevo": True,
                "estado_atencion": "Aceptado",
                "tipo_rechazo": "Ninguno",
                "motivo_rechazo": None,
                "dias_diferimiento": 0,
                "tipo_donacion": "Reposición",
            }
        ]
    )
    llamadas_vacias = pd.DataFrame(
        columns=[
            "llamada_id",
            "donante_id",
            "fecha_llamada",
            "lista_origen",
            "resultado_llamada",
            "usuario_registro",
        ]
    )

    scored = score_donantes(
        donantes_df=donantes_borde,
        atenciones_df=atenciones_borde,
        llamadas_df=llamadas_vacias,
        fecha_corte=corte,
        modelo_retorno=modelos_entrenados["bundle_retorno"],
        modelo_conversion=modelos_entrenados["bundle_conversion"],
        solo_elegibles=True,
        incluir_no_llamar=False,
    )

    ids_puntuados = set(scored["donante_id"])
    assert "DON-EXCL-01" not in ids_puntuados
    assert "DON-EDAD-71" not in ids_puntuados
    assert "DON-NOLLAM-03" not in ids_puntuados
    assert ids_puntuados == {"DON-NUEVO-04", "DON-ACTIVO-05"}

    assert (scored["edad_actual"] <= MAX_DONATION_AGE).all()
    assert not scored["prob_retorno"].isna().any()
    assert not scored["prob_conversion_altruista"].isna().any()

    # Incluso con solo_elegibles=False, excluidos definitivos y >70 años siguen bloqueados
    scored_all = score_donantes(
        donantes_df=donantes_borde,
        atenciones_df=atenciones_borde,
        llamadas_df=llamadas_vacias,
        fecha_corte=corte,
        modelo_retorno=modelos_entrenados["bundle_retorno"],
        modelo_conversion=modelos_entrenados["bundle_conversion"],
        solo_elegibles=False,
        incluir_no_llamar=True,
    )
    assert "DON-EXCL-01" not in set(scored_all["donante_id"])
    assert "DON-EDAD-71" not in set(scored_all["donante_id"])

    # Caso borde: DataFrame de donantes vacío retorna DataFrame vacío tipado sin fallar
    vacio = score_donantes(
        donantes_df=donantes_borde.iloc[0:0],
        atenciones_df=atenciones_borde,
        llamadas_df=llamadas_vacias,
        fecha_corte=corte,
        modelo_retorno=modelos_entrenados["bundle_retorno"],
        modelo_conversion=modelos_entrenados["bundle_conversion"],
    )
    assert vacio.empty
    assert list(vacio.columns) == list(SCORED_OUTPUT_COLUMNS)
