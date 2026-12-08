"""Motor estadístico y predictivo desacoplado de Retención y Conversión Altruista.

Entrena, evalúa comparativamente y persiste modelos probabilísticos calibrados
(LogisticRegression y HistGradientBoostingClassifier) para:
1. `prob_retorno`: probabilidad de que un donante vuelva a presentarse a donar.
2. `prob_conversion_altruista`: probabilidad de que un donante de Reposición
   se convierta en donante Altruista en el seguimiento posterior.

Incluye función de puntuación (`score_donantes`) con guardas clínicas estrictas
basadas en `src/domain_rules.py` y etiquetas interpretativas en español.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CALIBRATION_CV_FOLDS,
    CALIBRATION_METHOD,
    CATEGORICAL_FEATURE_COLUMNS,
    CONVERSION_BAND_HIGH,
    CONVERSION_BAND_MEDIUM,
    CONVERSION_HORIZON_DAYS,
    CONVERSION_MODEL_PATH,
    CONVERSION_TRAIN_CUTOFFS,
    CONVERSION_VAL_CUTOFFS,
    DEFAULT_CUTOFF_DATE,
    HGB_PARAMS,
    LOGREG_PARAMS,
    MAX_DONATION_AGE,
    MIN_DONATION_AGE,
    MODEL_FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURE_COLUMNS,
    RETENTION_BAND_HIGH,
    RETENTION_BAND_MEDIUM,
    RETENTION_HORIZON_DAYS,
    RETENTION_MODEL_PATH,
    RETENTION_TRAIN_CUTOFFS,
    RETENTION_VAL_CUTOFFS,
)
from src.domain_rules import clasificar_prioridad_reconversion
from src.features import (
    construir_dataset_entrenamiento_conversion,
    construir_dataset_entrenamiento_retorno,
    construir_features_donantes_en_corte,
)

SCORED_OUTPUT_COLUMNS: Tuple[str, ...] = (
    "donante_id",
    "fecha_evaluacion",
    "edad_actual",
    "sexo_biologico",
    "genero",
    "grupo_sanguineo",
    "modalidad_previa",
    "ya_es_altruista",
    "total_donaciones_aceptadas",
    "recencia_ultima_donacion_dias",
    "tramo_lista_cascada",
    "foco_reconversion_activo",
    "prioridad_reconversion",
    "es_elegible_en_corte",
    "prob_retorno",
    "etiqueta_retorno",
    "prob_conversion_altruista",
    "etiqueta_conversion",
)


@dataclass(frozen=True)
class ModelMetrics:
    """Métricas de evaluación probabilística y de ordenamiento para un candidato."""

    nombre_candidato: str
    n_train: int
    n_val: int
    tasa_positiva_train: float
    tasa_positiva_val: float
    roc_auc: float
    pr_auc: float
    brier_score: float
    precision_top_decil: float
    lift_top_decil: float


@dataclass(frozen=True)
class TrainedModelBundle:
    """Artefacto serializable con el modelo seleccionado, columnas y trazabilidad."""

    tarea: str
    modelo_ganador: str
    criterio_seleccion: str
    feature_columns: Tuple[str, ...]
    estimator: Any
    metricas_ganador: ModelMetrics
    comparacion_candidatos: Dict[str, ModelMetrics]
    horizonte_dias: int
    fecha_entrenamiento_utc: str


def clasificar_etiqueta_probabilidad(
    probabilidad: float,
    umbral_alta: float,
    umbral_media: float,
) -> str:
    """Traduce una probabilidad [0, 1] a una etiqueta interpretativa breve en español."""
    if probabilidad >= umbral_alta:
        return "Alta"
    if probabilidad >= umbral_media:
        return "Media"
    return "Baja"


def calcular_precision_top_decil(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Calcula la precisión y el lift en el decil superior (top 10%) de probabilidad."""
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    k = max(1, int(np.ceil(0.10 * n)))
    top_idx = np.argsort(-y_prob)[:k]
    prec_top = float(np.mean(y_true[top_idx]))
    prevalencia = float(np.mean(y_true))
    lift = float(prec_top / prevalencia) if prevalencia > 0.0 else 0.0
    return prec_top, lift


def evaluar_predicciones(
    nombre_candidato: str,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
) -> ModelMetrics:
    """Evalúa un clasificador probabilístico con métricas aptas para desbalanceo."""
    y_val_prob_clean = np.clip(np.asarray(y_val_prob, dtype=float), 0.0, 1.0)
    clases_val = np.unique(y_val)
    tiene_ambas_clases = len(clases_val) >= 2

    roc_auc = float(roc_auc_score(y_val, y_val_prob_clean)) if tiene_ambas_clases else 0.5
    pr_auc = (
        float(average_precision_score(y_val, y_val_prob_clean))
        if tiene_ambas_clases
        else float(np.mean(y_val))
    )
    brier = float(brier_score_loss(y_val, y_val_prob_clean))
    prec_decil, lift_decil = calcular_precision_top_decil(y_val, y_val_prob_clean)

    return ModelMetrics(
        nombre_candidato=nombre_candidato,
        n_train=int(len(y_train)),
        n_val=int(len(y_val)),
        tasa_positiva_train=float(np.mean(y_train)) if len(y_train) > 0 else 0.0,
        tasa_positiva_val=float(np.mean(y_val)) if len(y_val) > 0 else 0.0,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        brier_score=brier,
        precision_top_decil=prec_decil,
        lift_top_decil=lift_decil,
    )


def _construir_preprocesador(escalar_numericas: bool) -> ColumnTransformer:
    """Construye el preprocesador tipado para features numéricas y categóricas."""
    num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if escalar_numericas:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), list(NUMERIC_FEATURE_COLUMNS)),
            ("cat", cat_pipeline, list(CATEGORICAL_FEATURE_COLUMNS)),
        ],
        remainder="drop",
    )


def _construir_candidatos(y_train: np.ndarray) -> Dict[str, Any]:
    """Construye los pipelines candidatos (Regresión Logística y HistGradientBoosting).

    Aplica calibración probabilística (`CalibratedClassifierCV`) cuando el conteo
    mínimo por clase permite validación cruzada; de lo contrario retorna los
    pipelines base para soportar subconjuntos pequeños sin fallar.
    """
    _, conteos = np.unique(y_train, return_counts=True)
    if len(conteos) < 2:
        raise ValueError(
            "El conjunto de entrenamiento debe contener al menos dos clases (0 y 1)."
        )
    min_clase = int(conteos.min())
    cv_folds = min(CALIBRATION_CV_FOLDS, min_clase)

    logreg_pipe = Pipeline(
        steps=[
            ("prep", _construir_preprocesador(escalar_numericas=True)),
            ("clf", LogisticRegression(**LOGREG_PARAMS)),
        ]
    )

    hgb_pipe = Pipeline(
        steps=[
            ("prep", _construir_preprocesador(escalar_numericas=False)),
            ("clf", HistGradientBoostingClassifier(**HGB_PARAMS)),
        ]
    )

    if cv_folds >= 2:
        return {
            "LogisticRegression": CalibratedClassifierCV(
                estimator=logreg_pipe,
                method=CALIBRATION_METHOD,
                cv=cv_folds,
            ),
            "HistGradientBoosting": CalibratedClassifierCV(
                estimator=hgb_pipe,
                method=CALIBRATION_METHOD,
                cv=cv_folds,
            ),
        }

    return {
        "LogisticRegression": logreg_pipe,
        "HistGradientBoosting": hgb_pipe,
    }


def _entrenar_y_seleccionar(
    tarea: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    target_col: str,
    horizonte_dias: int,
    metrica_principal: str,
) -> TrainedModelBundle:
    """Entrena ambos modelos candidatos, los compara en validación y elige el ganador."""
    if df_train.empty or df_val.empty:
        raise ValueError(
            f"No hay datos suficientes para entrenar/validar '{tarea}' "
            f"(train={len(df_train)}, val={len(df_val)})."
        )

    X_train = df_train[list(MODEL_FEATURE_COLUMNS)].copy()
    y_train = df_train[target_col].to_numpy(dtype=int)
    X_val = df_val[list(MODEL_FEATURE_COLUMNS)].copy()
    y_val = df_val[target_col].to_numpy(dtype=int)

    candidatos = _construir_candidatos(y_train)
    modelos_ajustados: Dict[str, Any] = {}
    metricas_por_candidato: Dict[str, ModelMetrics] = {}

    for nombre, estimador in candidatos.items():
        estimador.fit(X_train, y_train)
        val_prob = estimador.predict_proba(X_val)[:, 1]
        metricas = evaluar_predicciones(
            nombre_candidato=nombre,
            y_train=y_train,
            y_val=y_val,
            y_val_prob=val_prob,
        )
        modelos_ajustados[nombre] = estimador
        metricas_por_candidato[nombre] = metricas

    # Selección transparente: maximizar métrica principal y desempatar por menor Brier score
    ganador = max(
        metricas_por_candidato.keys(),
        key=lambda k: (
            getattr(metricas_por_candidato[k], metrica_principal),
            -metricas_por_candidato[k].brier_score,
        ),
    )

    return TrainedModelBundle(
        tarea=tarea,
        modelo_ganador=ganador,
        criterio_seleccion=f"max({metrica_principal}), desempate min(brier_score)",
        feature_columns=MODEL_FEATURE_COLUMNS,
        estimator=modelos_ajustados[ganador],
        metricas_ganador=metricas_por_candidato[ganador],
        comparacion_candidatos=metricas_por_candidato,
        horizonte_dias=horizonte_dias,
        fecha_entrenamiento_utc=datetime.now(timezone.utc).isoformat(),
    )


def entrenar_modelo_retorno(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    train_cutoffs: Tuple[date, ...] = RETENTION_TRAIN_CUTOFFS,
    val_cutoffs: Tuple[date, ...] = RETENTION_VAL_CUTOFFS,
    horizonte_dias: int = RETENTION_HORIZON_DAYS,
) -> Tuple[TrainedModelBundle, pd.DataFrame, pd.DataFrame]:
    """Entrena y evalúa el Modelo 1 (Probabilidad de Retorno) sin fuga temporal."""
    df_train = construir_dataset_entrenamiento_retorno(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
        cutoffs=train_cutoffs,
        horizonte_dias=horizonte_dias,
    )
    df_val = construir_dataset_entrenamiento_retorno(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
        cutoffs=val_cutoffs,
        horizonte_dias=horizonte_dias,
    )
    bundle = _entrenar_y_seleccionar(
        tarea="prob_retorno",
        df_train=df_train,
        df_val=df_val,
        target_col="target_retorno",
        horizonte_dias=horizonte_dias,
        metrica_principal="roc_auc",
    )
    return bundle, df_train, df_val


def entrenar_modelo_conversion(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    train_cutoffs: Tuple[date, ...] = CONVERSION_TRAIN_CUTOFFS,
    val_cutoffs: Tuple[date, ...] = CONVERSION_VAL_CUTOFFS,
    horizonte_dias: int = CONVERSION_HORIZON_DAYS,
) -> Tuple[TrainedModelBundle, pd.DataFrame, pd.DataFrame]:
    """Entrena y evalúa el Modelo 2 (Conversión de Reposición a Altruista)."""
    df_train = construir_dataset_entrenamiento_conversion(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
        cutoffs=train_cutoffs,
        horizonte_dias=horizonte_dias,
    )
    df_val = construir_dataset_entrenamiento_conversion(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
        cutoffs=val_cutoffs,
        horizonte_dias=horizonte_dias,
    )
    bundle = _entrenar_y_seleccionar(
        tarea="prob_conversion_altruista",
        df_train=df_train,
        df_val=df_val,
        target_col="target_conversion_altruista",
        horizonte_dias=horizonte_dias,
        metrica_principal="pr_auc",
    )
    return bundle, df_train, df_val


def save_model_bundle(bundle: TrainedModelBundle, path: Path) -> Path:
    """Persiste un `TrainedModelBundle` en disco mediante `joblib`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path: Path) -> TrainedModelBundle:
    """Carga un `TrainedModelBundle` previamente serializado."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en '{path}'. "
            "Ejecute `python main_train.py` primero."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, TrainedModelBundle):
        raise TypeError(f"Artefacto inválido en '{path}': se esperaba TrainedModelBundle.")
    return bundle


def save_metrics_summary(
    bundle_retorno: TrainedModelBundle,
    bundle_conversion: TrainedModelBundle,
    path: Path = MODEL_METADATA_PATH,
) -> Path:
    """Guarda un resumen legible en JSON con las métricas de validación de ambos modelos."""
    path.parent.mkdir(parents=True, exist_ok=True)
    resumen = {
        "prob_retorno": {
            "modelo_ganador": bundle_retorno.modelo_ganador,
            "criterio_seleccion": bundle_retorno.criterio_seleccion,
            "horizonte_dias": bundle_retorno.horizonte_dias,
            "fecha_entrenamiento_utc": bundle_retorno.fecha_entrenamiento_utc,
            "metricas_ganador": asdict(bundle_retorno.metricas_ganador),
            "comparacion_candidatos": {
                k: asdict(v) for k, v in bundle_retorno.comparacion_candidatos.items()
            },
        },
        "prob_conversion_altruista": {
            "modelo_ganador": bundle_conversion.modelo_ganador,
            "criterio_seleccion": bundle_conversion.criterio_seleccion,
            "horizonte_dias": bundle_conversion.horizonte_dias,
            "fecha_entrenamiento_utc": bundle_conversion.fecha_entrenamiento_utc,
            "metricas_ganador": asdict(bundle_conversion.metricas_ganador),
            "comparacion_candidatos": {
                k: asdict(v) for k, v in bundle_conversion.comparacion_candidatos.items()
            },
        },
    }
    path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def score_donantes(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    fecha_corte: date = DEFAULT_CUTOFF_DATE,
    modelo_retorno: Optional[TrainedModelBundle] = None,
    modelo_conversion: Optional[TrainedModelBundle] = None,
    solo_elegibles: bool = True,
    incluir_no_llamar: bool = False,
) -> pd.DataFrame:
    """Puntúa donantes con `prob_retorno` y `prob_conversion_altruista` en `fecha_corte`.

    Garantías clínicas:
    - Jamás retorna donantes con `estado_elegibilidad_actual == 'Excluido_Definitivo'`
      ni mayores de 70 años (o menores de 17) como candidatos activos.
    - Cuando `solo_elegibles=True` (por defecto), filtra estrictamente a donantes que
      cumplen `es_elegible_para_donar` (incluyendo intervalo mínimo por género y fin
      de diferimiento temporal).
    - Maneja de forma segura DataFrames vacíos y donantes nuevos sin historial previo,
      entregando siempre probabilidades válidas en `[0.0, 1.0]` sin `NaN`.

    Args:
        donantes_df: Tabla de donantes.
        atenciones_df: Historial de atenciones.
        llamadas_df: Historial de gestión de llamadas.
        fecha_corte: Fecha de corte para construir features y evaluar elegibilidad.
        modelo_retorno: Bundle ya cargado (si es None, se carga desde `models/`).
        modelo_conversion: Bundle ya cargado (si es None, se carga desde `models/`).
        solo_elegibles: Si es True, retorna únicamente donantes clínicamente elegibles.
        incluir_no_llamar: Si es False (por defecto), excluye donantes con
            `preferencia_no_llamar=True`.

    Returns:
        DataFrame ordenado por `prob_retorno` descendente con columnas de negocio,
        probabilidades `[0.0, 1.0]` y etiquetas interpretativas (`Alta`/`Media`/`Baja`).
    """
    if donantes_df.empty:
        return pd.DataFrame(columns=list(SCORED_OUTPUT_COLUMNS))

    bundle_ret = (
        modelo_retorno
        if modelo_retorno is not None
        else load_model_bundle(RETENTION_MODEL_PATH)
    )
    bundle_conv = (
        modelo_conversion
        if modelo_conversion is not None
        else load_model_bundle(CONVERSION_MODEL_PATH)
    )

    features_df = construir_features_donantes_en_corte(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
        fecha_corte=fecha_corte,
        solo_con_historial=False,
        usar_estado_actual_tabla=True,
    )

    # Regla clínica dura: nunca puntuar como candidatos activos a excluidos definitivos ni >70 años
    mask_permitidos = (
        (features_df["estado_elegibilidad_en_corte"] != "Excluido_Definitivo")
        & (features_df["edad_actual"] >= MIN_DONATION_AGE)
        & (features_df["edad_actual"] <= MAX_DONATION_AGE)
    )
    if solo_elegibles:
        mask_permitidos &= features_df["es_elegible_en_corte"].astype(bool)
    if not incluir_no_llamar:
        mask_permitidos &= ~features_df["preferencia_no_llamar"].astype(bool)

    candidatos = features_df[mask_permitidos].copy()
    if candidatos.empty:
        return pd.DataFrame(columns=list(SCORED_OUTPUT_COLUMNS))

    X_ret = candidatos[list(bundle_ret.feature_columns)]
    prob_ret = np.clip(bundle_ret.estimator.predict_proba(X_ret)[:, 1], 0.0, 1.0)
    candidatos["prob_retorno"] = prob_ret.astype(float)
    candidatos["etiqueta_retorno"] = [
        clasificar_etiqueta_probabilidad(p, RETENTION_BAND_HIGH, RETENTION_BAND_MEDIUM)
        for p in candidatos["prob_retorno"]
    ]

    # Regla de dominio: la conversión a altruista aplica SOLO a donantes que NO son Altruista
    mask_ya_altruista = candidatos["modalidad_previa"] == "Altruista"
    prob_conv = np.full(len(candidatos), np.nan, dtype=float)
    etiquetas_conv: List[str] = ["Ya es Altruista"] * len(candidatos)

    idx_no_alt = np.where(~mask_ya_altruista.to_numpy())[0]
    if len(idx_no_alt) > 0:
        X_conv = candidatos.iloc[idx_no_alt][list(bundle_conv.feature_columns)]
        preds_conv = np.clip(bundle_conv.estimator.predict_proba(X_conv)[:, 1], 0.0, 1.0)
        prob_conv[idx_no_alt] = preds_conv
        for pos, p_val in zip(idx_no_alt, preds_conv):
            etiquetas_conv[pos] = clasificar_etiqueta_probabilidad(
                float(p_val), CONVERSION_BAND_HIGH, CONVERSION_BAND_MEDIUM
            )

    candidatos["prob_conversion_altruista"] = prob_conv
    candidatos["etiqueta_conversion"] = etiquetas_conv
    candidatos["prioridad_reconversion"] = candidatos["edad_actual"].map(
        clasificar_prioridad_reconversion
    )

    resultado = (
        candidatos[list(SCORED_OUTPUT_COLUMNS)]
        .sort_values(
            by=["prob_retorno", "prob_conversion_altruista", "donante_id"],
            ascending=[False, False, True],
            kind="mergesort",
            na_position="last",
        )
        .reset_index(drop=True)
    )
    return resultado


def entrenar_y_guardar_todos(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Orquesta entrenamiento, comparación y guardado de ambos modelos en `models/`."""
    bundle_ret, ret_train, ret_val = entrenar_modelo_retorno(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
    )
    bundle_conv, conv_train, conv_val = entrenar_modelo_conversion(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
    )

    ret_path = save_model_bundle(bundle_ret, models_dir / RETENTION_MODEL_PATH.name)
    conv_path = save_model_bundle(bundle_conv, models_dir / CONVERSION_MODEL_PATH.name)
    meta_path = save_metrics_summary(
        bundle_retorno=bundle_ret,
        bundle_conversion=bundle_conv,
        path=models_dir / MODEL_METADATA_PATH.name,
    )

    return {
        "bundle_retorno": bundle_ret,
        "bundle_conversion": bundle_conv,
        "ret_train": ret_train,
        "ret_val": ret_val,
        "conv_train": conv_train,
        "conv_val": conv_val,
        "paths": {
            "retorno": ret_path,
            "conversion": conv_path,
            "metadata": meta_path,
        },
    }
