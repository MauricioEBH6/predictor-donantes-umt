"""Configuración centralizada de constantes clínicas, demográficas y simulación.

Este módulo actúa como fuente única de verdad (Single Source of Truth) para
parámetros de medicina transfusional, distribuciones epidemiológicas de Chile,
rutas de persistencia y pesos generativos del simulador longitudinal.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, Final, Tuple

# ---------------------------------------------------------------------------
# Rutas del proyecto (relativas al directorio raíz vía pathlib)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
DB_DIR: Final[Path] = DATA_DIR / "db"
DB_PATH: Final[Path] = DB_DIR / "donantes_umt.db"

# ---------------------------------------------------------------------------
# Parámetros temporales y volumétricos de la simulación (4 años, ~10k/año)
# ---------------------------------------------------------------------------
RANDOM_SEED: Final[int] = 42
SIMULATION_YEARS: Final[int] = 4
SIMULATION_START_DATE: Final[date] = date(2023, 1, 1)
SIMULATION_END_DATE: Final[date] = date(2026, 12, 31)
DEFAULT_CUTOFF_DATE: Final[date] = SIMULATION_END_DATE

TARGET_ATTENDANCES_PER_YEAR: Final[int] = 10_000
TARGET_TOTAL_ATTENDANCES: Final[int] = SIMULATION_YEARS * TARGET_ATTENDANCES_PER_YEAR
INITIAL_DONOR_POOL_SIZE: Final[int] = 21_200

# ---------------------------------------------------------------------------
# Reglas clínicas de elegibilidad (Medicina Transfusional - Chile)
# ---------------------------------------------------------------------------
MIN_DONATION_AGE: Final[int] = 17
MAX_DONATION_AGE: Final[int] = 70
RECONVERSION_TARGET_MAX_AGE: Final[int] = 60

# Intervalo mínimo entre donaciones efectivas según GÉNERO (criterio clínico)
MIN_INTERVAL_DAYS_MALE_GENDER: Final[int] = 90  # 3 meses (incluye hombres trans)
MIN_INTERVAL_DAYS_OTHER_GENDER: Final[int] = 120  # 4 meses (Femenino y No binario)

# Umbrales en días para clasificación en listas de llamado en cascada
REGULAR_LIST_MIN_DAYS: Final[int] = 120  # Mínimo 4 meses en listas regulares
FIFTH_MONTH_MIN_DAYS: Final[int] = 150   # Inicio tramo 5to mes (150-239 días)
EIGHTH_MONTH_MIN_DAYS: Final[int] = 240  # Inicio tramo 8vo mes (>=240 días)

# ---------------------------------------------------------------------------
# Catálogos controlados (compatibles con exportación e-Delphyn)
# ---------------------------------------------------------------------------
BIOLOGICAL_SEXES: Final[Tuple[str, ...]] = ("Femenino", "Masculino")
GENDERS: Final[Tuple[str, ...]] = ("Femenino", "Masculino", "No binario")

ELIGIBILITY_STATES: Final[Tuple[str, ...]] = (
    "Elegible",
    "Diferido_Temporal",
    "Excluido_Definitivo",
)

ATTENDANCE_STATES: Final[Tuple[str, ...]] = ("Aceptado", "Rechazado")
REJECTION_TYPES: Final[Tuple[str, ...]] = ("Ninguno", "Temporal", "Definitivo")
DONATION_TYPES: Final[Tuple[str, ...]] = ("Altruista", "Reposición", "No_Aplica")

CALL_LIST_ORIGINS: Final[Tuple[str, ...]] = (
    "4to_mes",
    "4to_mes_rellamado",
    "5to_mes",
    "5to_mes_rellamado",
    "8vo_mes",
    "8vo_mes_rellamado",
    "stock_critico",
)

CALL_OUTCOMES: Final[Tuple[str, ...]] = (
    "Cita_Agendada",
    "No_Contesta",
    "Rechaza_Por_Ahora",
    "No_Volver_A_Llamar",
)

CALL_OPERATORS: Final[Tuple[str, ...]] = (
    "tm_camila",
    "tm_diego",
    "tm_valentina",
    "tm_rodrigo",
    "enf_paula",
)

# ---------------------------------------------------------------------------
# Distribuciones demográficas y epidemiológicas (Chile)
# ---------------------------------------------------------------------------
BIOLOGICAL_SEX_WEIGHTS: Final[Dict[str, float]] = {
    "Femenino": 0.528,
    "Masculino": 0.472,
}

# Distribución condicional P(genero | sexo_biologico)
# Modela ~1.6% de población trans/género diverso (hombres trans, mujeres trans, no binario)
GENDER_GIVEN_SEX_WEIGHTS: Final[Dict[str, Dict[str, float]]] = {
    "Femenino": {
        "Femenino": 0.984,
        "Masculino": 0.009,   # Hombres trans (intervalo clínico 90 días)
        "No binario": 0.007,  # Personas no binarias (intervalo clínico 120 días)
    },
    "Masculino": {
        "Masculino": 0.985,
        "Femenino": 0.008,    # Mujeres trans (intervalo clínico 120 días)
        "No binario": 0.007,  # Personas no binarias (intervalo clínico 120 días)
    },
}

# Distribución de grupos sanguíneos en Chile
BLOOD_GROUP_WEIGHTS: Final[Dict[str, float]] = {
    "O+": 0.550,
    "A+": 0.270,
    "B+": 0.080,
    "O-": 0.050,
    "A-": 0.025,
    "AB+": 0.018,
    "B-": 0.005,
    "AB-": 0.002,
}

EDUCATION_LEVEL_WEIGHTS: Final[Dict[str, float]] = {
    "Básica": 0.08,
    "Media": 0.34,
    "Técnico Superior": 0.23,
    "Universitaria": 0.29,
    "Postgrado": 0.06,
}

# Tramos etarios al ingreso del donante: (edad_min, edad_max, peso)
# Tramo de 17 años intencionalmente <2% (barrera administrativa de tutor legal)
ENTRY_AGE_BRACKETS: Final[Tuple[Tuple[int, int, float], ...]] = (
    (17, 17, 0.013),
    (18, 25, 0.247),
    (26, 35, 0.285),
    (36, 45, 0.205),
    (46, 55, 0.140),
    (56, 60, 0.055),
    (61, 68, 0.047),
    (69, 71, 0.008),  # Incluye pequeño margen cercano/sobre tope etario
)

# ---------------------------------------------------------------------------
# Catálogo de motivos de rechazo / diferimiento clínico
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DeferralReasonSpec:
    """Especificación clínica de un motivo de rechazo o diferimiento."""

    motivo: str
    tipo_rechazo: str  # "Temporal" o "Definitivo"
    dias_diferimiento: int | None  # None para rechazos definitivos
    peso_base: float


REASON_INTERVAL_NOT_MET: Final[str] = "Intervalo mínimo no cumplido"
REASON_AGE_OVER_LIMIT: Final[str] = "Supera límite etario >70 años"
REASON_LOW_HEMOGLOBIN: Final[str] = "Hemoglobina baja"
REASON_PERMANENT_MEDICAL: Final[str] = "Criterio serológico/médico permanente"

TEMPORAL_DEFERRAL_CATALOG: Final[Tuple[DeferralReasonSpec, ...]] = (
    DeferralReasonSpec(REASON_LOW_HEMOGLOBIN, "Temporal", 30, 0.34),
    DeferralReasonSpec("Cuadro respiratorio / resfrío", "Temporal", 14, 0.22),
    DeferralReasonSpec("Medicamentos/procedimiento dental", "Temporal", 14, 0.17),
    DeferralReasonSpec("Tatuaje/piercing reciente", "Temporal", 180, 0.14),
    DeferralReasonSpec("Viaje zona endémica malaria/dengue", "Temporal", 180, 0.08),
    DeferralReasonSpec("Presión arterial o pulso alterado", "Temporal", 14, 0.05),
)

DEFINITIVE_DEFERRAL_CATALOG: Final[Tuple[DeferralReasonSpec, ...]] = (
    DeferralReasonSpec(REASON_PERMANENT_MEDICAL, "Definitivo", None, 1.00),
)

# ---------------------------------------------------------------------------
# Pesos generativos de trayectoria, retención, conversión y llamadas
# ---------------------------------------------------------------------------
# Probabilidades de rechazo en entrevista clínica (calibradas para ~30% global)
BASE_REJECTION_PROB_NEW: Final[float] = 0.308
BASE_REJECTION_PROB_REPEAT: Final[float] = 0.248
DEFINITIVE_SHARE_OF_SCREENING_REJECTIONS: Final[float] = 0.095
PREMATURE_INTERVAL_ATTEMPT_PROB: Final[float] = 0.045
FEMALE_LOW_HB_MULTIPLIER: Final[float] = 1.65

# Probabilidades de tipo de donación y conversión a Altruista (~30% global Altruista)
INITIAL_ALTRUIST_PROB: Final[float] = 0.125
CONVERSION_TO_ALTRUIST_PROB_LE_60: Final[float] = 0.185
CONVERSION_TO_ALTRUIST_PROB_GT_60: Final[float] = 0.06
ALTRUIST_STAY_PROB: Final[float] = 0.90

# Probabilidades de retorno longitudinal (retención)
RETURN_PROB_AFTER_ACCEPTED_ALTRUIST: Final[float] = 0.72
RETURN_PROB_AFTER_ACCEPTED_REPOSICION: Final[float] = 0.44
RETURN_PROB_AFTER_TEMPORAL_DEFERRAL: Final[float] = 0.34
RETURN_AGE_GT_60_MULTIPLIER: Final[float] = 0.72
POST_SCHEDULED_CALL_RETURN_BOOST: Final[float] = 0.25

# Probabilidades en gestión de llamadas en cascada (calibradas para ~5% no llamar)
CALL_ATTEMPT_PROB_PER_TRANCHE: Final[float] = 0.42
CRITICAL_STOCK_CALL_PROB: Final[float] = 0.08
CALL_OUTCOME_WEIGHTS: Final[Dict[str, float]] = {
    "Cita_Agendada": 0.28,
    "No_Contesta": 0.46,
    "Rechaza_Por_Ahora": 0.224,
    "No_Volver_A_Llamar": 0.036,
}

# Formato telefónico sintético chileno obviamente ficticio (+56 9 0000 XXXX)
SYNTHETIC_PHONE_PREFIX: Final[str] = "+56 9 0000"

# ---------------------------------------------------------------------------
# Configuración de Fase 2: Ingeniería de Features y Modelos Predictivos
# ---------------------------------------------------------------------------
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
RETENTION_MODEL_PATH: Final[Path] = MODELS_DIR / "modelo_retorno.joblib"
CONVERSION_MODEL_PATH: Final[Path] = MODELS_DIR / "modelo_conversion_altruista.joblib"
MODEL_METADATA_PATH: Final[Path] = MODELS_DIR / "model_metrics_summary.json"

# Horizontes de seguimiento futuro sin censura derecha (en días)
RETENTION_HORIZON_DAYS: Final[int] = 365   # Retorno dentro de 12 meses post-corte
CONVERSION_HORIZON_DAYS: Final[int] = 540  # Conversión a Altruista en 18 meses

# Cortes históricos para validación temporal estricta (ventana de 4 años: 2023-2026)
# - Retorno (horizonte 365d):
#   * Train: cortes 2023-06-30 a 2024-12-31 (etiquetas observadas <= 2025-12-31)
#   * Validación: corte 2025-12-31 (etiquetas observadas exclusivamente en año 2026)
RETENTION_TRAIN_CUTOFFS: Final[Tuple[date, ...]] = (
    date(2023, 6, 30),
    date(2023, 9, 30),
    date(2023, 12, 31),
    date(2024, 3, 31),
    date(2024, 6, 30),
    date(2024, 9, 30),
    date(2024, 12, 31),
)
RETENTION_VAL_CUTOFFS: Final[Tuple[date, ...]] = (
    date(2025, 12, 31),
)

# - Conversión a Altruista (horizonte 540d = 18 meses):
#   * Train: cortes 2023-06-30 a 2024-06-30 (etiquetas observadas <= 2025-12-22)
#   * Validación: corte 2025-06-30 (etiquetas observadas en 2025-07-01 a 2026-12-22)
CONVERSION_TRAIN_CUTOFFS: Final[Tuple[date, ...]] = (
    date(2023, 6, 30),
    date(2023, 10, 31),
    date(2024, 2, 29),
    date(2024, 6, 30),
)
CONVERSION_VAL_CUTOFFS: Final[Tuple[date, ...]] = (
    date(2025, 6, 30),
)

# Catálogo extendido de tramo de lista de cascada para modelado
CASCADE_TRANCHE_OUTSIDE: Final[str] = "fuera_de_cascada"
CASCADE_FEATURE_CATEGORIES: Final[Tuple[str, ...]] = (
    "4to_mes",
    "4to_mes_rellamado",
    "5to_mes",
    "5to_mes_rellamado",
    "8vo_mes",
    "8vo_mes_rellamado",
    CASCADE_TRANCHE_OUTSIDE,
)

# Contrato de columnas de features compartidas entre entrenamiento e inferencia
NUMERIC_FEATURE_COLUMNS: Final[Tuple[str, ...]] = (
    "recencia_ultima_donacion_dias",
    "recencia_ultima_atencion_dias",
    "total_donaciones_aceptadas",
    "total_rechazos_temporales",
    "proporcion_rechazos",
    "edad_actual",
    "es_nuevo_en_evaluacion",
    "foco_reconversion_activo",
    "sin_donacion_aceptada_previa",
    "mes_evaluacion",
    "mes_sin",
    "mes_cos",
    "llamadas_previas_post_donacion",
    "tuvo_cita_agendada_previa",
    "intervalo_minimo_dias",
)

CATEGORICAL_FEATURE_COLUMNS: Final[Tuple[str, ...]] = (
    "modalidad_previa",
    "grupo_sanguineo",
    "sexo_biologico",
    "genero",
    "nivel_estudio",
    "tramo_lista_cascada",
)

MODEL_FEATURE_COLUMNS: Final[Tuple[str, ...]] = (
    NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS
)

# Hiperparámetros centralizados de candidatos
LOGREG_PARAMS: Final[Dict[str, object]] = {
    "C": 0.5,
    "max_iter": 1_000,
    "random_state": RANDOM_SEED,
}

HGB_PARAMS: Final[Dict[str, object]] = {
    "max_iter": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "min_samples_leaf": 35,
    "l2_regularization": 2.0,
    "random_state": RANDOM_SEED,
}

CALIBRATION_CV_FOLDS: Final[int] = 3
CALIBRATION_METHOD: Final[str] = "sigmoid"

# Umbrales interpretativos en español (Alta / Media / Baja) para el usuario clínico
RETENTION_BAND_HIGH: Final[float] = 0.50
RETENTION_BAND_MEDIUM: Final[float] = 0.25

CONVERSION_BAND_HIGH: Final[float] = 0.20
CONVERSION_BAND_MEDIUM: Final[float] = 0.08

# ---------------------------------------------------------------------------
# Configuración de Fase 3: Gestión de Llamados, Stock Crítico e Interfaz UMT
# ---------------------------------------------------------------------------
ACTIVE_APPOINTMENT_WINDOW_DAYS: Final[int] = 30
CRITICAL_STOCK_DEFAULT_THRESHOLD: Final[float] = 0.50

REGULAR_CASCADE_LISTS: Final[Tuple[str, ...]] = (
    "4to_mes",
    "4to_mes_rellamado",
    "5to_mes",
    "5to_mes_rellamado",
    "8vo_mes",
    "8vo_mes_rellamado",
)

BLOOD_GROUPS_ORDER: Final[Tuple[str, ...]] = (
    "O-",
    "O+",
    "A-",
    "A+",
    "B-",
    "B+",
    "AB-",
    "AB+",
)

CASCADE_LIST_LABELS: Final[Dict[str, str]] = {
    "4to_mes": "4to Mes",
    "4to_mes_rellamado": "4to Mes (Re-llamado)",
    "5to_mes": "5to Mes",
    "5to_mes_rellamado": "5to Mes (Re-llamado)",
    "8vo_mes": "8vo Mes",
    "8vo_mes_rellamado": "8vo Mes (Re-llamado)",
    "stock_critico": "STOCK CRÍTICO",
    CASCADE_TRANCHE_OUTSIDE: "Fuera de cascada",
}

CALL_OUTCOME_LABELS: Final[Dict[str, str]] = {
    "Cita_Agendada": "Cita agendada",
    "No_Contesta": "No contesta",
    "Rechaza_Por_Ahora": "Rechaza por ahora",
    "No_Volver_A_Llamar": "No volver a llamar",
}


