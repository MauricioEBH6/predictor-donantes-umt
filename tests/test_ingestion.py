"""Pruebas unitarias de ingesta mensual incremental de CSV (e-Delphyn)."""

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
)
from src.config import MODEL_FEATURE_COLUMNS
from src.database import load_table_from_sqlite, save_dataset_to_sqlite
from src.ingestion import (
    generar_csv_mensual_prueba,
    ingestar_csvs_desde_rutas,
    ingestar_dataframes_incrementales,
    leer_csv_flexible,
    simular_cierre_mensual,
    sugerir_mapeo_columnas,
)
from src.models import ModelMetrics, TrainedModelBundle


class _FixedProbEstimator:
    def __init__(self, prob: float = 0.72) -> None:
        self._prob = prob

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = np.full(len(X), self._prob, dtype=float)
        return np.column_stack([1.0 - probs, probs])


def _dummy_bundle(tarea: str, prob: float) -> TrainedModelBundle:
    m = ModelMetrics("Dummy", 10, 5, 0.5, 0.5, 0.8, 0.8, 0.1, 0.8, 1.6)
    return TrainedModelBundle(
        tarea=tarea,
        modelo_ganador="Dummy",
        criterio_seleccion="test",
        feature_columns=MODEL_FEATURE_COLUMNS,
        estimator=_FixedProbEstimator(prob),
        metricas_ganador=m,
        comparacion_candidatos={"Dummy": m},
        horizonte_dias=365,
        fecha_entrenamiento_utc="2026-12-08T00:00:00+00:00",
    )


def _crear_bd_base(tmp_path: Path) -> Path:
    """Crea una base SQLite inicial con 2 donantes y 2 atenciones."""
    donantes = pd.DataFrame(
        [
            {
                "donante_id": "DON-000001",
                "telefono": "+56 9 0000 0001",
                "sexo_biologico": "Femenino",
                "genero": "Femenino",
                "fecha_nacimiento": date(1994, 5, 10),
                "grupo_sanguineo": "O-",
                "nivel_estudio": "Universitaria",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
            {
                "donante_id": "DON-000002",
                "telefono": "+56 9 0000 0002",
                "sexo_biologico": "Masculino",
                "genero": "Masculino",
                "fecha_nacimiento": date(1988, 8, 20),
                "grupo_sanguineo": "O+",
                "nivel_estudio": "Media",
                "estado_elegibilidad_actual": "Elegible",
                "fecha_fin_diferimiento": None,
                "preferencia_no_llamar": False,
            },
        ]
    )
    atenciones = pd.DataFrame(
        [
            ("ATE-000001", "DON-000001", date(2026, 6, 1), 32, True, "Aceptado", "Ninguno", None, 0, "Reposición"),
            ("ATE-000002", "DON-000002", date(2026, 6, 15), 37, True, "Aceptado", "Ninguno", None, 0, "Reposición"),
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
    db_path = tmp_path / "base_ampliada.db"
    save_dataset_to_sqlite(donantes, atenciones, llamadas, db_path=db_path, replace=True)
    return db_path


def test_ingesta_incremental_deduplicacion_errores_y_respaldos(tmp_path: Path) -> None:
    """Verifica alta incremental, deduplicación exacta/natural, errores y sincronización."""
    db_path = _crear_bd_base(tmp_path)
    raw_dir = tmp_path / "raw_backup"

    # CSV mensual 1 (delimitado por ';' con columnas estilo e-Delphyn)
    csv_enero = tmp_path / "edelphyn_2027_01.csv"
    csv_enero.write_text(
        "\n".join(
            [
                "codigo_donante;fono;fecha_nac;grupo;genero;fecha_donacion;resultado;modalidad;tipo_rechazo;dias_diferimiento",
                # Duplicado exacto de DON-000001 y su atención del 2026-06-01 -> omitir ambos
                "DON-000001;+56 9 0000 0001;1994-05-10;O-;Femenino;2026-06-01;Aceptado;Reposición;;",
                # Nueva donación de DON-000001 el 2027-01-10 -> donante existente, atención nueva
                "DON-000001;+56 9 0000 0001;1994-05-10;O-;Femenino;10/01/2027;Aceptado;Altruista;;",
                # Nuevo donante DON-000003 con donación aceptada el 2026-08-15
                "DON-000003;+56 9 0000 0003;1990-02-14;A+;Masculino;2026-08-15;Aceptado;Reposición;;",
                # Nuevo donante DON-000004 con rechazo definitivo -> debe quedar Excluido_Definitivo
                "DON-000004;+56 9 0000 0004;1985-03-20;B+;Femenino;2027-01-05;Rechazado;No_Aplica;Definitivo;",
                # Error 1: fecha de nacimiento inválida
                "DON-ERR-01;+56 9 0000 9901;fecha_mala;O+;Femenino;2027-01-12;Aceptado;Reposición;;",
                # Error 2: atención aceptada con 72 años (>70 años) -> rechazada por validación clínica
                "DON-ERR-72;+56 9 0000 9902;1954-01-01;O+;Masculino;2027-01-12;Aceptado;Altruista;;",
            ]
        ),
        encoding="utf-8",
    )

    # CSV mensual 2 (delimitado por ',') con un duplicado del archivo 1 + un donante nuevo
    csv_febrero = tmp_path / "edelphyn_2027_02.csv"
    csv_febrero.write_text(
        "\n".join(
            [
                "codigo_donante,fono,fecha_nac,grupo,genero,fecha_donacion,resultado,modalidad",
                # Duplicado entre archivos del mismo lote (DON-000003 el 2026-08-15)
                "DON-000003,+56 9 0000 0003,1990-02-14,A+,Masculino,2026-08-15,Aceptado,Reposición",
                # Nuevo donante hombre trans DON-000005 que donó hace 60 días (2026-11-20)
                "DON-000005,+56 9 0000 0005,1995-07-01,O-,Masculino,2026-11-20,Aceptado,Altruista",
            ]
        ),
        encoding="utf-8",
    )

    reporte = ingestar_csvs_desde_rutas(
        rutas=[csv_enero, csv_febrero],
        db_path=db_path,
        actualizar_respaldos=True,
        raw_output_dir=raw_dir,
        fecha_referencia_estado=date(2027, 1, 20),
    )

    assert reporte.archivos_procesados == 2
    assert reporte.filas_leidas == 8
    assert reporte.donantes_nuevos == 3  # DON-3, DON-4, DON-5
    assert reporte.atenciones_nuevas == 4  # DON-1 (2027-01-10), DON-3, DON-4, DON-5
    assert reporte.atenciones_omitidas_duplicado == 2  # DON-1 (2026-06-01) y DON-3 repetido
    assert reporte.filas_con_error == 2  # DON-ERR-01 y DON-ERR-72
    assert len(reporte.errores_como_dataframe()) == 2
    assert reporte.total_donantes_bd == 5
    assert reporte.total_atenciones_bd == 6

    # Verificar respaldos generados
    assert (raw_dir / "donantes.csv").exists()
    assert (raw_dir / "donantes.parquet").exists()
    assert (raw_dir / "atenciones.csv").exists()
    assert (raw_dir / "atenciones.parquet").exists()

    # Re-ingestar exactamente los mismos archivos debe ser 100% idempotente (0 nuevos)
    reporte_re = ingestar_csvs_desde_rutas(
        rutas=[csv_enero, csv_febrero],
        db_path=db_path,
        actualizar_respaldos=False,
        fecha_referencia_estado=date(2027, 1, 20),
    )
    assert reporte_re.donantes_nuevos == 0
    assert reporte_re.atenciones_nuevas == 0
    assert reporte_re.atenciones_omitidas_duplicado == 6
    assert reporte_re.total_donantes_bd == 5
    assert reporte_re.total_atenciones_bd == 6

    # Verificar que la nueva cartera respeta intervalos clínicos tras la ingesta
    corte = date(2027, 1, 20)
    donantes_db = load_table_from_sqlite("donantes", db_path=db_path)
    atenciones_db = load_table_from_sqlite("atenciones", db_path=db_path)
    llamadas_db = load_table_from_sqlite("gestion_llamadas", db_path=db_path)

    # DON-000001 tiene 2 aceptadas -> es_nuevo solo en la primera (2026-06-01)
    at_don1 = atenciones_db[atenciones_db["donante_id"] == "DON-000001"].sort_values("fecha_atencion")
    assert at_don1["es_nuevo"].tolist() == [True, False]

    # DON-000004 quedó Excluido_Definitivo
    est_don4 = donantes_db.loc[
        donantes_db["donante_id"] == "DON-000004", "estado_elegibilidad_actual"
    ].iloc[0]
    assert est_don4 == "Excluido_Definitivo"

    cartera = construir_cartera_llamados(
        donantes_df=donantes_db,
        atenciones_df=atenciones_db,
        llamadas_df=llamadas_db,
        fecha_corte=corte,
        modelo_retorno=_dummy_bundle("prob_retorno", 0.72),
        modelo_conversion=_dummy_bundle("prob_conversion_altruista", 0.25),
    )

    ids_activos = set(cartera["donante_id"])
    # DON-000001 donó el 2027-01-10 (hace 10 días < 120d) -> EXCLUIDO de cascada y STOCK CRÍTICO
    assert "DON-000001" not in ids_activos
    # DON-000004 excluido definitivo -> EXCLUIDO
    assert "DON-000004" not in ids_activos
    # DON-000005 (Masculino) donó el 2026-11-20 (hace 61 días < 90d) -> EXCLUIDO de cascada y STOCK CRÍTICO
    assert "DON-000005" not in ids_activos
    # DON-000002 (219d) y DON-000003 (158d) -> SÍ disponibles en cascada y STOCK CRÍTICO (>50%)
    assert ids_activos == {"DON-000002", "DON-000003"}

    cascada = filtrar_lista_cascada(cartera, "Todas")
    stock = filtrar_stock_critico(cartera, umbral_retorno=0.50, grupo_sanguineo="Todos")
    assert set(cascada["donante_id"]) == {"DON-000002", "DON-000003"}
    assert set(stock["donante_id"]) == {"DON-000002", "DON-000003"}


def test_autodeteccion_mapeo_y_lectura_csv_flexible() -> None:
    """Valida lectura de CSV con punto y coma y sugerencia automática de columnas."""
    contenido = b"rut;celular;nacimiento;grupo_rh;genero;fecha_visita;modalidad\nDON-99;+56 9 0000 0099;1992-01-01;O+;Femenino;2026-05-01;Altruista\n"
    df = leer_csv_flexible(contenido)
    assert len(df) == 1

    mapeo = sugerir_mapeo_columnas(list(df.columns))
    assert mapeo["donante_id"] == "rut"
    assert mapeo["telefono"] == "celular"
    assert mapeo["fecha_nacimiento"] == "nacimiento"
    assert mapeo["grupo_sanguineo"] == "grupo_rh"
    assert mapeo["genero"] == "genero"
    assert mapeo["fecha_atencion"] == "fecha_visita"
    assert mapeo["tipo_donacion"] == "modalidad"


def test_e2e_carga_mensual_edelphyn_reglas_clinicas_y_resumen(tmp_path: Path) -> None:
    """Prueba E2E aislada (sin tocar data/db/) de carga mensual e-Delphyn y reglas clínicas.

    Valida en conjunto:
    - Filas nuevas válidas de Reposición y Altruista,
    - Omisión de filas duplicadas (contra BD y dentro del mismo CSV),
    - Exclusión de donantes bajo intervalo mínimo (<90d Masculino / <120d Femenino y No binario)
      tanto en listas regulares de cascada como en STOCK CRÍTICO,
    - Exclusión automática de donantes >70 años,
    - Regla de negocio: cascada solo Reposición, STOCK CRÍTICO ambos sin % de conversión para Altruista,
    - Indicadores clínicos de Aceptadas vs. Rechazadas (Temporal / Definitivo).
    """
    from src.ui_helpers import (
        construir_resumen_clinico_atenciones,
        preparar_tabla_stock_critico_display,
    )

    corte = date(2027, 2, 15)
    db_path = _crear_bd_base(tmp_path)  # Base temporal aislada (DON-1 y DON-2 en junio 2026)

    csv_mensual = tmp_path / "cierre_mensual_edelphyn_2027_02.csv"
    csv_mensual.write_text(
        "\n".join(
            [
                "codigo_donante;fono;fecha_nac;grupo;genero;fecha_donacion;resultado;modalidad;tipo_rechazo;dias_diferimiento",
                # 1. Duplicado contra BD base (DON-000001 el 2026-06-01) -> omitido
                "DON-000001;+56 9 0000 0001;1994-05-10;O-;Femenino;2026-06-01;Aceptado;Reposición;;",
                # 2. Nueva Reposición válida hace 145 días (2026-09-23) -> entra en Cascada y STOCK CRÍTICO
                "DON-M-REP;+56 9 0000 1001;1992-03-10;O+;Femenino;2026-09-23;Aceptado;Reposición;;",
                # 3. Duplicado intra-CSV de DON-M-REP -> omitido
                "DON-M-REP;+56 9 0000 1001;1992-03-10;O+;Femenino;2026-09-23;Aceptado;Reposición;;",
                # 4. Nuevo Altruista válido hace 160 días (2026-09-08) -> NO en Cascada, SÍ en STOCK CRÍTICO sin %
                "DON-M-ALT;+56 9 0000 1002;1989-11-20;O-;Masculino;2026-09-08;Aceptado;Altruista;;",
                # 5. Masculino que donó hace 70 días (<90d: 2026-12-07) -> EXCLUIDO de Cascada y STOCK CRÍTICO
                "DON-M-INT-M;+56 9 0000 1003;1991-01-15;A+;Masculino;2026-12-07;Aceptado;Reposición;;",
                # 6. Femenino que donó hace 105 días (<120d: 2026-11-02) -> EXCLUIDO de Cascada y STOCK CRÍTICO
                "DON-M-INT-F;+56 9 0000 1004;1993-04-22;B+;Femenino;2026-11-02;Aceptado;Altruista;;",
                # 7. No binario que donó hace 110 días (<120d: 2026-10-28) -> EXCLUIDO de Cascada y STOCK CRÍTICO
                "DON-M-INT-NB;+56 9 0000 1005;1995-07-05;O+;No binario;2026-10-28;Aceptado;Reposición;;",
                # 8. Donante >70 años (71 años al corte) con rechazo definitivo por límite etario -> EXCLUIDO
                "DON-M-71;+56 9 0000 1006;1955-08-01;O+;Masculino;2027-01-10;Rechazado;No_Aplica;Definitivo;",
                # 9. Donante con rechazo temporal (Hb baja 30d el 2027-02-01, activo al 2027-02-15) -> EXCLUIDO
                "DON-M-TEMP;+56 9 0000 1007;1996-02-12;A-;Femenino;2027-02-01;Rechazado;No_Aplica;Temporal;30",
            ]
        ),
        encoding="utf-8",
    )

    reporte = ingestar_csvs_desde_rutas(
        rutas=[csv_mensual],
        db_path=db_path,
        actualizar_respaldos=False,
        fecha_referencia_estado=corte,
    )

    assert reporte.archivos_procesados == 1
    assert reporte.filas_leidas == 9
    assert reporte.donantes_nuevos == 7
    assert reporte.atenciones_nuevas == 7
    assert reporte.atenciones_omitidas_duplicado == 2
    assert reporte.filas_con_error == 0

    donantes_db = load_table_from_sqlite("donantes", db_path=db_path)
    atenciones_db = load_table_from_sqlite("atenciones", db_path=db_path)
    llamadas_db = load_table_from_sqlite("gestion_llamadas", db_path=db_path)

    # Verificar indicadores clínicos de rechazo/diferimiento (9 atenciones totales: 7 acept, 2 rech)
    salud = construir_resumen_clinico_atenciones(atenciones_db)
    assert salud["total"] == 9
    assert salud["aceptadas"] == 7
    assert salud["rechazadas"] == 2
    assert salud["temporales"] == 1
    assert salud["definitivos"] == 1
    assert abs(salud["pct_aceptadas"] - (7 / 9)) < 1e-6
    assert abs(salud["pct_rechazadas"] - (2 / 9)) < 1e-6

    # Verificar estado definitivo automático del donante >70 años
    est_71 = donantes_db.loc[
        donantes_db["donante_id"] == "DON-M-71", "estado_elegibilidad_actual"
    ].iloc[0]
    assert est_71 == "Excluido_Definitivo"

    cartera = construir_cartera_llamados(
        donantes_df=donantes_db,
        atenciones_df=atenciones_db,
        llamadas_df=llamadas_db,
        fecha_corte=corte,
        modelo_retorno=_dummy_bundle("prob_retorno", 0.72),
        modelo_conversion=_dummy_bundle("prob_conversion_altruista", 0.24),
    )

    ids_cartera = set(cartera["donante_id"])
    # Ningún donante bajo intervalo mínimo (<90d M / <120d F y NB), >70a ni diferido temporal activo
    for excluido in ("DON-M-INT-M", "DON-M-INT-F", "DON-M-INT-NB", "DON-M-71", "DON-M-TEMP"):
        assert excluido not in ids_cartera

    # Elegibles esperados: DON-000001, DON-000002 (Reposición base), DON-M-REP (Reposición), DON-M-ALT (Altruista)
    assert ids_cartera == {"DON-000001", "DON-000002", "DON-M-REP", "DON-M-ALT"}

    # Cascada: SOLO Reposición
    cascada = filtrar_lista_cascada(cartera, "Todas")
    assert set(cascada["donante_id"]) == {"DON-000001", "DON-000002", "DON-M-REP"}
    assert "DON-M-ALT" not in set(cascada["donante_id"])
    assert (cascada["modalidad_previa"] == "Reposición").all()

    # STOCK CRÍTICO (>50%): ambos (Reposición y Altruista), sin % de conversión en Altruista
    stock = filtrar_stock_critico(cartera, umbral_retorno=0.50, grupo_sanguineo="Todos")
    assert set(stock["donante_id"]) == {"DON-000001", "DON-000002", "DON-M-REP", "DON-M-ALT"}
    tabla_stock = preparar_tabla_stock_critico_display(stock)
    fila_alt = tabla_stock[tabla_stock["ID Donante"] == "DON-M-ALT"].iloc[0]
    fila_rep = tabla_stock[tabla_stock["ID Donante"] == "DON-M-REP"].iloc[0]
    assert fila_alt["Prob. Conversión Altruista"] == "Ya es Altruista"
    assert fila_rep["Prob. Conversión Altruista"] == "24.0%"


def test_simular_cierre_mensual_avanza_mes_reglas_clinicas_y_listas(tmp_path: Path) -> None:
    """Valida 2 cierres mensuales consecutivos aislados en tmp_path sin ensuciar producción."""
    from src.data_generator import generar_dataset_sintetico
    from src.domain_rules import obtener_intervalo_minimo_dias

    mini = generar_dataset_sintetico(
        n_donantes=350,
        start_date=date(2023, 1, 1),
        end_date=date(2026, 12, 31),
        seed=99,
    )
    db_path = tmp_path / "sim_mensual.db"
    raw_dir = tmp_path / "raw_sim"
    save_dataset_to_sqlite(
        mini.donantes, mini.atenciones, mini.gestion_llamadas, db_path=db_path, replace=True
    )

    atenciones_antes = len(mini.atenciones)
    donantes_antes = len(mini.donantes)

    # Cierre 1: avanza a enero 2027 (~800–900 atenciones por defecto)
    res_ene = simular_cierre_mensual(
        db_path=db_path,
        actualizar_respaldos=True,
        raw_output_dir=raw_dir,
        seed=202701,
    )
    assert res_ene.mes_etiqueta == "2027-01"
    assert res_ene.fecha_inicio_mes == date(2027, 1, 1)
    assert res_ene.fecha_fin_mes == date(2027, 1, 31)
    assert 800 <= res_ene.reporte_ingesta.atenciones_nuevas <= 900
    assert res_ene.donantes_nuevos_en_lote > 0
    assert res_ene.retornos_existentes_en_lote > 0
    assert res_ene.reporte_ingesta.filas_con_error == 0
    assert res_ene.reporte_ingesta.atenciones_omitidas_duplicado == 0
    assert res_ene.reporte_ingesta.total_atenciones_bd == (
        atenciones_antes + res_ene.reporte_ingesta.atenciones_nuevas
    )
    assert res_ene.reporte_ingesta.total_donantes_bd == (
        donantes_antes + res_ene.reporte_ingesta.donantes_nuevos
    )
    assert (raw_dir / "atenciones.parquet").exists()

    # Re-ingestar exactamente el lote simulado debe omitir 100% como duplicados
    re_ingesta = ingestar_dataframes_incrementales(
        fuentes=[("dup_enero.csv", res_ene.lote_df)],
        db_path=db_path,
        actualizar_respaldos=False,
        fecha_referencia_estado=res_ene.fecha_fin_mes,
    )
    assert re_ingesta.atenciones_nuevas == 0
    assert re_ingesta.atenciones_omitidas_duplicado == len(res_ene.lote_df)

    # Cierre 2: avanza automáticamente a febrero 2027 (2027-02-01..2027-02-28)
    res_feb = simular_cierre_mensual(
        db_path=db_path,
        actualizar_respaldos=False,
        seed=202702,
    )
    assert res_feb.mes_etiqueta == "2027-02"
    assert res_feb.fecha_inicio_mes == date(2027, 2, 1)
    assert res_feb.fecha_fin_mes == date(2027, 2, 28)
    assert 800 <= res_feb.reporte_ingesta.atenciones_nuevas <= 900
    assert res_feb.reporte_ingesta.filas_con_error == 0

    # Validar invariantes clínicos en toda la BD ampliada tras ambos cierres
    donantes_db = load_table_from_sqlite("donantes", db_path=db_path)
    atenciones_db = load_table_from_sqlite("atenciones", db_path=db_path)
    llamadas_db = load_table_from_sqlite("gestion_llamadas", db_path=db_path)

    aceptadas = atenciones_db[atenciones_db["estado_atencion"] == "Aceptado"]
    assert (aceptadas["edad_en_atencion"] <= 70).all()
    assert (aceptadas["edad_en_atencion"] >= 17).all()

    genero_map = donantes_db.set_index("donante_id")["genero"].to_dict()
    for d_id, grp in aceptadas.groupby("donante_id"):
        fechas = sorted(grp["fecha_atencion"].tolist())
        int_req = obtener_intervalo_minimo_dias(genero_map[d_id])
        for f1, f2 in zip(fechas, fechas[1:]):
            assert (f2 - f1).days >= int_req

    # Verificar que quienes donaron aceptado en febrero 2027 NO aparecen en cascada ni STOCK CRÍTICO
    acept_feb_ids = set(
        res_feb.lote_df[res_feb.lote_df["estado_atencion"] == "Aceptado"]["donante_id"]
    )
    cartera = construir_cartera_llamados(
        donantes_df=donantes_db,
        atenciones_df=atenciones_db,
        llamadas_df=llamadas_db,
        fecha_corte=res_feb.fecha_fin_mes,
        modelo_retorno=_dummy_bundle("prob_retorno", 0.72),
        modelo_conversion=_dummy_bundle("prob_conversion_altruista", 0.25),
    )
    cascada = filtrar_lista_cascada(cartera, "Todas")
    stock = filtrar_stock_critico(cartera, umbral_retorno=0.50, grupo_sanguineo="Todos")

    assert not (acept_feb_ids & set(cascada["donante_id"]))
    assert not (acept_feb_ids & set(stock["donante_id"]))
    assert (cascada["modalidad_previa"] == "Reposición").all()


def test_generar_csv_mensual_prueba_no_modifica_bd(tmp_path: Path) -> None:
    """Descargar el CSV mensual de prueba no debe alterar SQLite hasta que se suba."""
    db_path = _crear_bd_base(tmp_path)
    antes_d = len(load_table_from_sqlite("donantes", db_path=db_path))
    antes_a = len(load_table_from_sqlite("atenciones", db_path=db_path))

    nombre, csv_bytes, f_ini, f_fin, n_filas = generar_csv_mensual_prueba(
        db_path=db_path, n_atenciones_objetivo=25, seed=321
    )
    assert nombre == "edelphyn_simulado_2026_07.csv"
    assert f_ini == date(2026, 7, 1)
    assert f_fin == date(2026, 7, 31)
    assert n_filas == 25
    assert len(csv_bytes) > 0

    # La base sigue intacta tras generar el CSV descargable
    assert len(load_table_from_sqlite("donantes", db_path=db_path)) == antes_d
    assert len(load_table_from_sqlite("atenciones", db_path=db_path)) == antes_a

    # El CSV descargado puede subirse e ingestarse manualmente sin errores
    df_leido = leer_csv_flexible(csv_bytes)
    assert len(df_leido) == 25
    rep = ingestar_dataframes_incrementales(
        fuentes=[(nombre, df_leido)],
        db_path=db_path,
        actualizar_respaldos=False,
        fecha_referencia_estado=f_fin,
    )
    assert rep.filas_con_error == 0
    assert rep.atenciones_nuevas == 25


def test_apptest_simulador_mensual_sin_widget_instantiated_error(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Clic real en 'Simular cierre del mes siguiente' en AppTest sin modificar BD productiva.

    Verifica que actualizar `fecha_corte_operativa` al mes siguiente NO lanza
    `StreamlitWidgetAlreadyInstantiatedError` y refresca la fecha de corte y vistas.
    """
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    import src.config as config_mod
    from src.data_generator import generar_dataset_sintetico

    # Preparar BD temporal aislada para no tocar data/db/donantes_umt.db
    mini = generar_dataset_sintetico(
        n_donantes=80,
        start_date=date(2023, 1, 1),
        end_date=date(2026, 12, 31),
        seed=55,
    )
    tmp_db = tmp_path / "apptest_umt.db"
    tmp_raw = tmp_path / "raw_apptest"
    save_dataset_to_sqlite(
        mini.donantes, mini.atenciones, mini.gestion_llamadas, db_path=tmp_db, replace=True
    )

    prod_db = config_mod.DB_PATH
    prod_antes = len(load_table_from_sqlite("atenciones", db_path=prod_db))

    monkeypatch.setattr(config_mod, "DB_PATH", tmp_db)
    monkeypatch.setattr(config_mod, "RAW_DATA_DIR", tmp_raw)
    st.cache_data.clear()

    try:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=45)
        at.run()
        assert not at.exception, f"Excepción al cargar app.py: {at.exception}"
        assert at.session_state["fecha_corte_operativa"] == date(2026, 12, 31)

        # Ejecutar clic real sobre el botón del Simulador de Cierre Mensual
        botones_sim = [
            b for b in at.button if "Simular cierre del mes siguiente" in b.label
        ]
        assert len(botones_sim) == 1
        botones_sim[0].click().run()

        assert not at.exception, f"Excepción al simular cierre mensual: {at.exception}"
        assert at.session_state["fecha_corte_operativa"] == date(2027, 1, 31)
        assert any("2027-01" in s.value for s in at.success)

        # Verificar que la BD temporal creció y la productiva permaneció intacta
        atenciones_tmp_despues = len(load_table_from_sqlite("atenciones", db_path=tmp_db))
        assert atenciones_tmp_despues > len(mini.atenciones)
        assert len(load_table_from_sqlite("atenciones", db_path=prod_db)) == prod_antes
    finally:
        st.cache_data.clear()



