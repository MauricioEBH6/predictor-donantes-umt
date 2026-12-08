"""Pruebas unitarias de reglas clínicas, listas de cascada e integridad del dataset."""

from __future__ import annotations

import re
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

# Asegura resolución del paquete `src` al invocar `pytest` directamente
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_CUTOFF_DATE,
    INITIAL_DONOR_POOL_SIZE,
    MAX_DONATION_AGE,
    MIN_INTERVAL_DAYS_MALE_GENDER,
    MIN_INTERVAL_DAYS_OTHER_GENDER,
    RANDOM_SEED,
    REGULAR_LIST_MIN_DAYS,
    SIMULATION_END_DATE,
    SIMULATION_START_DATE,
    TARGET_TOTAL_ATTENDANCES,
)
from src.data_generator import SyntheticDataset, generar_dataset_sintetico
from src.database import (
    load_table_from_sqlite,
    save_dataset_to_files,
    save_dataset_to_sqlite,
)
from src.domain_rules import (
    calcular_edad,
    clasificar_lista_cascada,
    clasificar_prioridad_reconversion,
    contar_llamadas_en_tramo_actual,
    dias_desde_ultima_donacion_aceptada,
    es_elegible_para_donar,
    es_foco_reconversion_altruista,
    obtener_intervalo_minimo_dias,
)


@pytest.fixture(scope="module")
def dataset_completo() -> SyntheticDataset:
    """Genera una sola vez el dataset completo para validar invariantes y conteos."""
    return generar_dataset_sintetico(
        n_donantes=INITIAL_DONOR_POOL_SIZE,
        start_date=SIMULATION_START_DATE,
        end_date=SIMULATION_END_DATE,
        seed=RANDOM_SEED,
    )


# ---------------------------------------------------------------------------
# 1. Pruebas unitarias de funciones puras de dominio (`src/domain_rules.py`)
# ---------------------------------------------------------------------------
def test_calcular_edad_exacta_en_cumpleanos() -> None:
    dob = date(1990, 6, 15)
    assert calcular_edad(dob, date(2026, 6, 14)) == 35
    assert calcular_edad(dob, date(2026, 6, 15)) == 36
    assert calcular_edad(dob, date(2026, 6, 16)) == 36

    with pytest.raises(ValueError):
        calcular_edad(date(2026, 1, 2), date(2026, 1, 1))


def test_intervalo_minimo_por_genero() -> None:
    assert obtener_intervalo_minimo_dias("Masculino") == MIN_INTERVAL_DAYS_MALE_GENDER == 90
    assert obtener_intervalo_minimo_dias("Femenino") == MIN_INTERVAL_DAYS_OTHER_GENDER == 120
    assert obtener_intervalo_minimo_dias("No binario") == MIN_INTERVAL_DAYS_OTHER_GENDER == 120

    with pytest.raises(ValueError):
        obtener_intervalo_minimo_dias("Desconocido")


def test_prioridad_reconversion_etaria() -> None:
    assert clasificar_prioridad_reconversion(16) == "No_Elegible_Edad"
    assert clasificar_prioridad_reconversion(17) == "Alta_Prioridad"
    assert clasificar_prioridad_reconversion(60) == "Alta_Prioridad"
    assert clasificar_prioridad_reconversion(61) == "Baja_Prioridad"
    assert clasificar_prioridad_reconversion(70) == "Baja_Prioridad"
    assert clasificar_prioridad_reconversion(71) == "No_Elegible_Edad"

    assert es_foco_reconversion_altruista(60) is True
    assert es_foco_reconversion_altruista(61) is False
    assert es_foco_reconversion_altruista(71) is False


def test_dias_desde_ultima_donacion_aceptada() -> None:
    corte = date(2026, 12, 31)
    assert dias_desde_ultima_donacion_aceptada([], corte) is None
    assert dias_desde_ultima_donacion_aceptada([date(2027, 1, 1)], corte) is None

    fechas = [date(2025, 1, 10), date(2026, 9, 2), date(2027, 2, 1)]
    assert dias_desde_ultima_donacion_aceptada(fechas, corte) == (
        corte - date(2026, 9, 2)
    ).days


def test_elegibilidad_intervalo_masculino_incluyendo_hombre_trans() -> None:
    """Género Masculino (incluye hombres trans) cumple intervalo a los 90 días exactos."""
    corte = date(2026, 12, 31)
    dob = date(1995, 3, 10)

    # 89 días -> NO elegible
    assert (
        es_elegible_para_donar(
            fecha_nacimiento=dob,
            genero="Masculino",
            estado_elegibilidad_actual="Elegible",
            fecha_fin_diferimiento=None,
            ultima_donacion_aceptada=corte - timedelta(days=89),
            fecha_corte=corte,
        )
        is False
    )

    # 90 días -> SÍ elegible
    assert (
        es_elegible_para_donar(
            fecha_nacimiento=dob,
            genero="Masculino",
            estado_elegibilidad_actual="Elegible",
            fecha_fin_diferimiento=None,
            ultima_donacion_aceptada=corte - timedelta(days=90),
            fecha_corte=corte,
        )
        is True
    )


@pytest.mark.parametrize("genero", ["Femenino", "No binario"])
def test_elegibilidad_intervalo_femenino_y_no_binario(genero: str) -> None:
    """Género Femenino y No binario requieren 120 días exactos entre donaciones."""
    corte = date(2026, 12, 31)
    dob = date(1992, 8, 20)

    assert (
        es_elegible_para_donar(
            fecha_nacimiento=dob,
            genero=genero,
            estado_elegibilidad_actual="Elegible",
            fecha_fin_diferimiento=None,
            ultima_donacion_aceptada=corte - timedelta(days=119),
            fecha_corte=corte,
        )
        is False
    )
    assert (
        es_elegible_para_donar(
            fecha_nacimiento=dob,
            genero=genero,
            estado_elegibilidad_actual="Elegible",
            fecha_fin_diferimiento=None,
            ultima_donacion_aceptada=corte - timedelta(days=120),
            fecha_corte=corte,
        )
        is True
    )


def test_elegibilidad_tope_etario_y_exclusiones() -> None:
    corte = date(2026, 12, 31)

    # Exactamente 70 años -> elegible
    dob_70 = date(1956, 12, 31)
    assert calcular_edad(dob_70, corte) == 70
    assert (
        es_elegible_para_donar(
            fecha_nacimiento=dob_70,
            genero="Femenino",
            estado_elegibilidad_actual="Elegible",
            fecha_fin_diferimiento=None,
            ultima_donacion_aceptada=corte - timedelta(days=180),
            fecha_corte=corte,
        )
        is True
    )

    # 71 años -> NO elegible
    dob_71 = date(1955, 12, 31)
    assert calcular_edad(dob_71, corte) == 71
    assert (
        es_elegible_para_donar(
            fecha_nacimiento=dob_71,
            genero="Masculino",
            estado_elegibilidad_actual="Elegible",
            fecha_fin_diferimiento=None,
            ultima_donacion_aceptada=corte - timedelta(days=200),
            fecha_corte=corte,
        )
        is False
    )

    # Excluido definitivo -> NO elegible
    assert (
        es_elegible_para_donar(
            fecha_nacimiento=date(1990, 1, 1),
            genero="Masculino",
            estado_elegibilidad_actual="Excluido_Definitivo",
            fecha_fin_diferimiento=None,
            ultima_donacion_aceptada=corte - timedelta(days=300),
            fecha_corte=corte,
        )
        is False
    )

    # Diferimiento temporal vigente -> NO elegible; vencido -> SÍ elegible
    assert (
        es_elegible_para_donar(
            fecha_nacimiento=date(1990, 1, 1),
            genero="Femenino",
            estado_elegibilidad_actual="Diferido_Temporal",
            fecha_fin_diferimiento=corte + timedelta(days=1),
            ultima_donacion_aceptada=corte - timedelta(days=200),
            fecha_corte=corte,
        )
        is False
    )
    assert (
        es_elegible_para_donar(
            fecha_nacimiento=date(1990, 1, 1),
            genero="Femenino",
            estado_elegibilidad_actual="Diferido_Temporal",
            fecha_fin_diferimiento=corte,
            ultima_donacion_aceptada=corte - timedelta(days=200),
            fecha_corte=corte,
        )
        is True
    )


def test_clasificar_lista_cascada_respeta_reglas_estrictas() -> None:
    corte = date(2026, 12, 31)
    dob = date(1990, 5, 10)

    # Masculino con 105 días: elegible para donar, pero NO en listas regulares (<120d)
    assert (
        clasificar_lista_cascada(
            fecha_nacimiento=dob,
            genero="Masculino",
            estado_elegibilidad_actual="Elegible",
            fecha_fin_diferimiento=None,
            ultima_donacion_aceptada=corte - timedelta(days=105),
            preferencia_no_llamar=False,
            fecha_corte=corte,
            permitir_stock_critico=False,
        )
        is None
    )
    assert (
        clasificar_lista_cascada(
            fecha_nacimiento=dob,
            genero="Masculino",
            estado_elegibilidad_actual="Elegible",
            fecha_fin_diferimiento=None,
            ultima_donacion_aceptada=corte - timedelta(days=105),
            preferencia_no_llamar=False,
            fecha_corte=corte,
            permitir_stock_critico=True,
        )
        == "stock_critico"
    )

    # Tramos regulares y rellamados
    assert (
        clasificar_lista_cascada(
            dob, "Femenino", "Elegible", None, corte - timedelta(days=120), False, corte, 0
        )
        == "4to_mes"
    )
    assert (
        clasificar_lista_cascada(
            dob, "Femenino", "Elegible", None, corte - timedelta(days=149), False, corte, 1
        )
        == "4to_mes_rellamado"
    )
    assert (
        clasificar_lista_cascada(
            dob, "No binario", "Elegible", None, corte - timedelta(days=150), False, corte, 0
        )
        == "5to_mes"
    )
    assert (
        clasificar_lista_cascada(
            dob, "No binario", "Elegible", None, corte - timedelta(days=239), False, corte, 2
        )
        == "5to_mes_rellamado"
    )
    assert (
        clasificar_lista_cascada(
            dob, "Masculino", "Elegible", None, corte - timedelta(days=240), False, corte, 0
        )
        == "8vo_mes"
    )
    assert (
        clasificar_lista_cascada(
            dob, "Masculino", "Elegible", None, corte - timedelta(days=400), False, corte, 1
        )
        == "8vo_mes_rellamado"
    )

    # Preferencia no llamar -> nunca en lista
    assert (
        clasificar_lista_cascada(
            dob, "Masculino", "Elegible", None, corte - timedelta(days=200), True, corte, 0
        )
        is None
    )

    # Mayor de 70 -> nunca en lista
    assert (
        clasificar_lista_cascada(
            date(1954, 1, 1),
            "Masculino",
            "Elegible",
            None,
            corte - timedelta(days=200),
            False,
            corte,
            0,
        )
        is None
    )


def test_contar_llamadas_en_tramo_actual() -> None:
    corte = date(2026, 12, 31)
    ultima = corte - timedelta(days=135)  # Tramo 4to_mes
    llamadas = [
        (ultima - timedelta(days=20), "4to_mes"),        # Anterior a última donación -> ignorar
        (ultima + timedelta(days=125), "4to_mes"),       # En tramo actual -> contar
        (ultima + timedelta(days=132), "4to_mes_rellamado"),  # En tramo actual -> contar
        (ultima + timedelta(days=100), "stock_critico"),  # Otro tramo -> ignorar
    ]
    assert contar_llamadas_en_tramo_actual(llamadas, ultima, corte) == 2


# ---------------------------------------------------------------------------
# 2. Pruebas de invariantes clínicos y conteos del dataset sintético
# ---------------------------------------------------------------------------
def test_dataset_conteos_y_proporciones_clinicas(dataset_completo: SyntheticDataset) -> None:
    donantes = dataset_completo.donantes
    atenciones = dataset_completo.atenciones

    total_atenciones = len(atenciones)
    assert int(0.90 * TARGET_TOTAL_ATTENDANCES) <= total_atenciones <= int(
        1.10 * TARGET_TOTAL_ATTENDANCES
    )

    aceptadas = atenciones[atenciones["estado_atencion"] == "Aceptado"]
    rechazadas = atenciones[atenciones["estado_atencion"] == "Rechazado"]

    tasa_aceptacion = len(aceptadas) / total_atenciones
    assert 0.65 <= tasa_aceptacion <= 0.75

    # Tipo de donación sobre aceptadas (~70% Reposición / ~30% Altruista)
    prop_altruista = (aceptadas["tipo_donacion"] == "Altruista").mean()
    prop_reposicion = (aceptadas["tipo_donacion"] == "Reposición").mean()
    assert 0.25 <= prop_altruista <= 0.35
    assert 0.65 <= prop_reposicion <= 0.75

    # Rechazadas deben tener tipo_donacion == No_Aplica
    assert (rechazadas["tipo_donacion"] == "No_Aplica").all()
    assert (aceptadas["tipo_rechazo"] == "Ninguno").all()

    # Sexo biológico (~52-54% Femenino, ~46-48% Masculino)
    prop_fem = (donantes["sexo_biologico"] == "Femenino").mean()
    assert 0.50 <= prop_fem <= 0.56

    # Diversidad de género (~1-2%)
    prop_trans_div = (
        (donantes["sexo_biologico"] != donantes["genero"])
        | (donantes["genero"] == "No binario")
    ).mean()
    assert 0.008 <= prop_trans_div <= 0.025

    # Tramo 17 años (<2% de atenciones)
    prop_17 = (atenciones["edad_en_atencion"] == 17).mean()
    assert 0.0 < prop_17 < 0.02

    # Preferencia no llamar (~5% tras contactos previos)
    prop_no_llamar = donantes["preferencia_no_llamar"].mean()
    assert 0.03 <= prop_no_llamar <= 0.08

    # Teléfonos estrictamente sintéticos (+56 9 0000 XXXX)
    patron_tel = re.compile(r"^\+56 9 0000 \d{4}$")
    assert donantes["telefono"].map(lambda t: bool(patron_tel.match(t))).all()


def test_invariantes_clinicos_estrictos_en_trayectorias(
    dataset_completo: SyntheticDataset,
) -> None:
    donantes = dataset_completo.donantes
    atenciones = dataset_completo.atenciones
    llamadas = dataset_completo.gestion_llamadas

    # 1. Nadie mayor de 70 años puede tener una atención Aceptada
    aceptadas = atenciones[atenciones["estado_atencion"] == "Aceptado"]
    assert (aceptadas["edad_en_atencion"] <= MAX_DONATION_AGE).all()
    assert (aceptadas["edad_en_atencion"] >= 17).all()

    # 2. Ningún par de donaciones aceptadas de un mismo donante viola el intervalo por género
    genero_por_donante = donantes.set_index("donante_id")["genero"].to_dict()
    for donante_id, grupo in aceptadas.groupby("donante_id"):
        fechas = sorted(grupo["fecha_atencion"].tolist())
        intervalo_req = obtener_intervalo_minimo_dias(genero_por_donante[donante_id])
        for f1, f2 in zip(fechas, fechas[1:]):
            assert (f2 - f1).days >= intervalo_req, (
                f"Violación de intervalo para {donante_id} ({genero_por_donante[donante_id]}): "
                f"{(f2 - f1).days}d < {intervalo_req}d"
            )

    # 3. `es_nuevo` es True SOLO en la primera atención aceptada histórica de cada donante
    rechazadas = atenciones[atenciones["estado_atencion"] == "Rechazado"]
    assert (~rechazadas["es_nuevo"]).all()
    for donante_id, grupo in aceptadas.groupby("donante_id"):
        ordenado = grupo.sort_values("fecha_atencion")
        flags = ordenado["es_nuevo"].tolist()
        assert flags[0] is True, f"{donante_id} no tiene es_nuevo=True en su 1ra aceptada"
        assert not any(flags[1:]), f"{donante_id} tiene es_nuevo=True repetido"

    # 4. Tras un rechazo Definitivo, el donante jamás vuelve a tener otra atención
    for donante_id, grupo in atenciones.groupby("donante_id"):
        ordenado = grupo.sort_values("fecha_atencion").reset_index(drop=True)
        idx_def = ordenado.index[ordenado["tipo_rechazo"] == "Definitivo"].tolist()
        if idx_def:
            assert idx_def[0] == len(ordenado) - 1, (
                f"{donante_id} tiene atenciones posteriores a un rechazo definitivo"
            )

    # 5. Todas las llamadas en listas regulares cumplen >= 120 días desde última aceptada
    if not llamadas.empty:
        acept_por_donante = (
            aceptadas.groupby("donante_id")["fecha_atencion"]
            .apply(lambda s: sorted(s.tolist()))
            .to_dict()
        )
        for row in llamadas.to_dict(orient="records"):
            fechas_prev = [
                f
                for f in acept_por_donante.get(row["donante_id"], [])
                if f < row["fecha_llamada"]
            ]
            assert fechas_prev, f"Llamada sin donación aceptada previa: {row['llamada_id']}"
            dias = (row["fecha_llamada"] - max(fechas_prev)).days
            intervalo = obtener_intervalo_minimo_dias(genero_por_donante[row["donante_id"]])
            assert dias >= intervalo
            if row["lista_origen"] != "stock_critico":
                assert dias >= REGULAR_LIST_MIN_DAYS


def test_persistencia_dual_sqlite_y_archivos(tmp_path: Path) -> None:
    """Verifica escritura y lectura parametrizada en SQLite, CSV y Parquet."""
    mini = generar_dataset_sintetico(
        n_donantes=120,
        start_date=SIMULATION_START_DATE,
        end_date=SIMULATION_END_DATE,
        seed=123,
    )
    db_file = tmp_path / "test_umt.db"
    raw_dir = tmp_path / "raw"

    save_dataset_to_sqlite(
        mini.donantes, mini.atenciones, mini.gestion_llamadas, db_path=db_file, replace=True
    )
    archivos = save_dataset_to_files(
        mini.donantes, mini.atenciones, mini.gestion_llamadas, output_dir=raw_dir
    )

    assert db_file.exists()
    assert len(archivos) == 6
    for p in archivos.values():
        assert p.exists()

    donantes_leidos = load_table_from_sqlite("donantes", db_path=db_file)
    atenciones_leidas = load_table_from_sqlite("atenciones", db_path=db_file)
    llamadas_leidas = load_table_from_sqlite("gestion_llamadas", db_path=db_file)

    assert len(donantes_leidos) == len(mini.donantes)
    assert len(atenciones_leidas) == len(mini.atenciones)
    assert len(llamadas_leidas) == len(mini.gestion_llamadas)

    # Validar rechazo de nombres de tabla fuera de lista blanca
    with pytest.raises(ValueError):
        load_table_from_sqlite("donantes; DROP TABLE donantes;", db_path=db_file)

    # Verificar que ningún donante >70 aparezca disponible en listas al corte
    aceptadas_ultima = (
        atenciones_leidas[atenciones_leidas["estado_atencion"] == "Aceptado"]
        .groupby("donante_id")["fecha_atencion"]
        .max()
        .to_dict()
    )
    for row in donantes_leidos.to_dict(orient="records"):
        edad_corte = calcular_edad(row["fecha_nacimiento"], DEFAULT_CUTOFF_DATE)
        if edad_corte > MAX_DONATION_AGE:
            lista = clasificar_lista_cascada(
                fecha_nacimiento=row["fecha_nacimiento"],
                genero=row["genero"],
                estado_elegibilidad_actual=row["estado_elegibilidad_actual"],
                fecha_fin_diferimiento=row["fecha_fin_diferimiento"],
                ultima_donacion_aceptada=aceptadas_ultima.get(row["donante_id"]),
                preferencia_no_llamar=row["preferencia_no_llamar"],
                fecha_corte=DEFAULT_CUTOFF_DATE,
            )
            assert lista is None
