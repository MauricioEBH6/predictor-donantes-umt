"""Script ejecutable de Fase 2: entrenamiento, evaluación y puntuación de donantes.

Lee las tablas normalizadas desde SQLite (`data/db/donantes_umt.db`), construye
variables libres de fuga temporal, entrena y compara LogisticRegression vs
HistGradientBoostingClassifier para:
  1. Probabilidad de Retorno (`prob_retorno`)
  2. Probabilidad de Conversión a Altruista (`prob_conversion_altruista`)

Persiste los artefactos entrenados en `models/` e imprime en consola el resumen
de features, métricas de validación y una muestra de donantes puntuados.
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    CATEGORICAL_FEATURE_COLUMNS,
    CONVERSION_TRAIN_CUTOFFS,
    CONVERSION_VAL_CUTOFFS,
    DB_PATH,
    DEFAULT_CUTOFF_DATE,
    MODEL_FEATURE_COLUMNS,
    MODELS_DIR,
    NUMERIC_FEATURE_COLUMNS,
    RETENTION_TRAIN_CUTOFFS,
    RETENTION_VAL_CUTOFFS,
)
from src.database import load_table_from_sqlite
from src.models import (
    TrainedModelBundle,
    entrenar_y_guardar_todos,
    score_donantes,
)


def _imprimir_bloque_metricas(titulo: str, bundle: TrainedModelBundle) -> None:
    """Imprime la tabla comparativa de métricas de validación para una tarea."""
    print(f"\n{titulo}")
    print(f"   Horizonte de seguimiento : {bundle.horizonte_dias} días")
    print(f"   Criterio de selección    : {bundle.criterio_seleccion}")
    print(f"   Modelo seleccionado      : {bundle.modelo_ganador}")
    print(
        f"   Muestra entrenamiento    : {bundle.metricas_ganador.n_train:,} registros "
        f"(tasa positiva: {bundle.metricas_ganador.tasa_positiva_train:.2%})"
    )
    print(
        f"   Muestra validación       : {bundle.metricas_ganador.n_val:,} registros "
        f"(tasa positiva: {bundle.metricas_ganador.tasa_positiva_val:.2%})"
    )
    print(
        "   "
        f"{'Candidato':<22} | {'ROC-AUC':>7} | {'PR-AUC':>7} | "
        f"{'Brier':>7} | {'Prec@10%':>8} | {'Lift@10%':>8}"
    )
    print("   " + "-" * 72)
    for nombre, m in bundle.comparacion_candidatos.items():
        marca = " *" if nombre == bundle.modelo_ganador else "  "
        print(
            "   "
            f"{(nombre + marca):<22} | {m.roc_auc:>7.4f} | {m.pr_auc:>7.4f} | "
            f"{m.brier_score:>7.4f} | {m.precision_top_decil:>7.2%} | {m.lift_top_decil:>7.2f}x"
        )


def _seleccionar_muestra_representativa(scored_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Selecciona una muestra ilustrativa combinando perfiles de alta, media y baja propensión."""
    if len(scored_df) <= n:
        return scored_df

    en_cascada = scored_df[scored_df["tramo_lista_cascada"] != "fuera_de_cascada"]
    base = en_cascada if len(en_cascada) >= n else scored_df

    rep_base = base[~base["ya_es_altruista"]]
    alt_base = base[base["ya_es_altruista"]]

    partes = []
    if len(rep_base) >= 6:
        partes.append(rep_base.head(3))
        mid = len(rep_base) // 2
        partes.append(rep_base.iloc[mid : mid + 2])
        partes.append(rep_base.tail(2))
    else:
        partes.append(rep_base)

    if not alt_base.empty:
        partes.append(alt_base.head(3))

    muestra = pd.concat(partes, ignore_index=True).drop_duplicates(subset=["donante_id"])
    return muestra.head(n).reset_index(drop=True)


def main() -> None:
    """Orquesta lectura desde SQLite, entrenamiento, persistencia y puntuación de muestra."""
    donantes_df = load_table_from_sqlite("donantes", db_path=DB_PATH)
    atenciones_df = load_table_from_sqlite("atenciones", db_path=DB_PATH)
    llamadas_df = load_table_from_sqlite("gestion_llamadas", db_path=DB_PATH)

    resultados = entrenar_y_guardar_todos(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
        models_dir=MODELS_DIR,
    )

    bundle_ret: TrainedModelBundle = resultados["bundle_retorno"]
    bundle_conv: TrainedModelBundle = resultados["bundle_conversion"]
    paths = resultados["paths"]

    print("=" * 80)
    print("FASE 2 - MOTOR ESTADÍSTICO Y PREDICTIVO (RETENCIÓN Y CONVERSIÓN ALTRUISTA)")
    print("=" * 80)

    print("\n1. RESUMEN DE VARIABLES (FEATURES) Y VENTANAS TEMPORALES (SIN DATA LEAKAGE)")
    print(f"   - Total features del modelo : {len(MODEL_FEATURE_COLUMNS)}")
    print(
        f"   - Numéricas ({len(NUMERIC_FEATURE_COLUMNS):>2})            : "
        + ", ".join(NUMERIC_FEATURE_COLUMNS)
    )
    print(
        f"   - Categóricas ({len(CATEGORICAL_FEATURE_COLUMNS):>2})          : "
        + ", ".join(CATEGORICAL_FEATURE_COLUMNS)
    )
    print(
        f"   - Cortes Retorno (Train/Val): {len(RETENTION_TRAIN_CUTOFFS)} cortes "
        f"({RETENTION_TRAIN_CUTOFFS[0]}..{RETENTION_TRAIN_CUTOFFS[-1]}) / "
        f"Val: {RETENTION_VAL_CUTOFFS[0]}"
    )
    print(
        f"   - Cortes Conversión (Tr/Val): {len(CONVERSION_TRAIN_CUTOFFS)} cortes "
        f"({CONVERSION_TRAIN_CUTOFFS[0]}..{CONVERSION_TRAIN_CUTOFFS[-1]}) / "
        f"Val: {CONVERSION_VAL_CUTOFFS[0]}"
    )

    print("\n2. MÉTRICAS DE VALIDACIÓN TEMPORAL (* = modelo seleccionado)")
    _imprimir_bloque_metricas("2.1. MODELO 1 - PROBABILIDAD DE RETORNO (prob_retorno)", bundle_ret)
    _imprimir_bloque_metricas(
        "2.2. MODELO 2 - CONVERSIÓN A ALTRUISTA (prob_conversion_altruista)",
        bundle_conv,
    )

    # Puntuación en vivo al corte actual (solo elegibles activos y contactables)
    scored_df = score_donantes(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
        fecha_corte=DEFAULT_CUTOFF_DATE,
        modelo_retorno=bundle_ret,
        modelo_conversion=bundle_conv,
        solo_elegibles=True,
        incluir_no_llamar=False,
    )

    print(
        f"\n3. PUNTUACIÓN DE CANDIDATOS ACTIVOS AL CORTE ({DEFAULT_CUTOFF_DATE})"
    )
    print(f"   - Total donantes elegibles y contactables puntuados: {len(scored_df):,}")
    print(
        "   - Distribución etiqueta Retorno    : "
        + str(scored_df["etiqueta_retorno"].value_counts().to_dict())
    )
    print(
        "   - Distribución etiqueta Conversión : "
        + str(scored_df["etiqueta_conversion"].value_counts().to_dict())
    )

    muestra = _seleccionar_muestra_representativa(scored_df, n=10)
    print("\n   Muestra de 10 donantes puntuados (candidatos elegibles en cascada):")
    header = (
        f"   {'Donante':<10} | {'Edad':>4} | {'Gén.':<10} | {'Grp':<3} | "
        f"{'Modalidad':<10} | {'Lista':<18} | {'P(Ret)':>7} {'Etq':<5} | "
        f"{'P(Conv)':>7} {'Etq':<5}"
    )
    print(header)
    print("   " + "-" * (len(header) - 3))
    for row in muestra.to_dict(orient="records"):
        conv_str = (
            "    N/A Ya es Altruista"
            if pd.isna(row["prob_conversion_altruista"])
            else f"{row['prob_conversion_altruista']:>7.3f} {row['etiqueta_conversion']:<15}"
        )
        print(
            f"   {row['donante_id']:<10} | {int(row['edad_actual']):>4} | "
            f"{str(row['genero']):<10} | {str(row['grupo_sanguineo']):<3} | "
            f"{str(row['modalidad_previa']):<10} | {str(row['tramo_lista_cascada']):<18} | "
            f"{row['prob_retorno']:>7.3f} {row['etiqueta_retorno']:<5} | {conv_str}"
        )

    print("\n4. ARTEFACTOS PERSISTIDOS")
    print(f"   - Modelo Retorno    : {paths['retorno']}")
    print(f"   - Modelo Conversión : {paths['conversion']}")
    print(f"   - Resumen Métricas  : {paths['metadata']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
