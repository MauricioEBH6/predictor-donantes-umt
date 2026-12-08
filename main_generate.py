"""Script ejecutable para generar el dataset sintético, persistirlo y validar métricas.

Genera las tablas normalizadas `donantes`, `atenciones` y `gestion_llamadas`,
las guarda en CSV, Parquet (`data/raw/`) y SQLite (`data/db/donantes_umt.db`),
y muestra un resumen estadístico completo de validación clínica y operativa.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.config import (
    DB_PATH,
    DEFAULT_CUTOFF_DATE,
    INITIAL_DONOR_POOL_SIZE,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SIMULATION_END_DATE,
    SIMULATION_START_DATE,
)
from src.data_generator import generar_dataset_sintetico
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
    es_elegible_para_donar,
)


def _construir_resumen_listas_cascada(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    fecha_corte: date,
) -> Tuple[Counter[str], int, int]:
    """Clasifica a los donantes elegibles en `fecha_corte` por lista de llamado."""
    aceptadas = atenciones_df[atenciones_df["estado_atencion"] == "Aceptado"]
    ultima_por_donante: Dict[str, date] = (
        aceptadas.groupby("donante_id")["fecha_atencion"].max().to_dict()
    )

    llamadas_por_donante: Dict[str, List[Tuple[date, str]]] = defaultdict(list)
    for row in llamadas_df.to_dict(orient="records"):
        llamadas_por_donante[str(row["donante_id"])].append(
            (row["fecha_llamada"], str(row["lista_origen"]))
        )

    conteo_listas: Counter[str] = Counter()
    total_elegibles = 0
    total_stock_critico_90_119 = 0

    for row in donantes_df.to_dict(orient="records"):
        donante_id = str(row["donante_id"])
        ultima = ultima_por_donante.get(donante_id)
        elegible = es_elegible_para_donar(
            fecha_nacimiento=row["fecha_nacimiento"],
            genero=str(row["genero"]),
            estado_elegibilidad_actual=str(row["estado_elegibilidad_actual"]),
            fecha_fin_diferimiento=row["fecha_fin_diferimiento"],
            ultima_donacion_aceptada=ultima,
            fecha_corte=fecha_corte,
        )
        if not elegible:
            continue
        total_elegibles += 1

        llamadas_tramo = contar_llamadas_en_tramo_actual(
            llamadas_donante=llamadas_por_donante.get(donante_id, []),
            ultima_donacion_aceptada=ultima,
            fecha_corte=fecha_corte,
        )
        lista_regular: Optional[str] = clasificar_lista_cascada(
            fecha_nacimiento=row["fecha_nacimiento"],
            genero=str(row["genero"]),
            estado_elegibilidad_actual=str(row["estado_elegibilidad_actual"]),
            fecha_fin_diferimiento=row["fecha_fin_diferimiento"],
            ultima_donacion_aceptada=ultima,
            preferencia_no_llamar=bool(row["preferencia_no_llamar"]),
            fecha_corte=fecha_corte,
            llamadas_en_tramo_actual=llamadas_tramo,
            permitir_stock_critico=False,
        )
        if lista_regular is not None:
            conteo_listas[lista_regular] += 1
        else:
            lista_critica = clasificar_lista_cascada(
                fecha_nacimiento=row["fecha_nacimiento"],
                genero=str(row["genero"]),
                estado_elegibilidad_actual=str(row["estado_elegibilidad_actual"]),
                fecha_fin_diferimiento=row["fecha_fin_diferimiento"],
                ultima_donacion_aceptada=ultima,
                preferencia_no_llamar=bool(row["preferencia_no_llamar"]),
                fecha_corte=fecha_corte,
                llamadas_en_tramo_actual=llamadas_tramo,
                permitir_stock_critico=True,
            )
            if lista_critica == "stock_critico":
                total_stock_critico_90_119 += 1

    return conteo_listas, total_elegibles, total_stock_critico_90_119


def imprimir_resumen_validacion(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    fecha_corte: date = DEFAULT_CUTOFF_DATE,
) -> None:
    """Imprime un informe estadístico y de integridad clínica en consola."""
    total_donantes = len(donantes_df)
    total_atenciones = len(atenciones_df)
    total_llamadas = len(llamadas_df)

    aceptadas = atenciones_df[atenciones_df["estado_atencion"] == "Aceptado"]
    rechazadas = atenciones_df[atenciones_df["estado_atencion"] == "Rechazado"]
    n_acept = len(aceptadas)
    n_rech = len(rechazadas)

    n_temp = int((rechazadas["tipo_rechazo"] == "Temporal").sum())
    n_def = int((rechazadas["tipo_rechazo"] == "Definitivo").sum())

    n_alt = int((aceptadas["tipo_donacion"] == "Altruista").sum())
    n_rep = int((aceptadas["tipo_donacion"] == "Reposición").sum())

    # Conversión longitudinal Reposición -> Altruista
    primeras_acept = aceptadas[aceptadas["es_nuevo"]].set_index("donante_id")
    rep_iniciales = set(
        primeras_acept[primeras_acept["tipo_donacion"] == "Reposición"].index
    )
    alt_posteriores = set(
        aceptadas[(~aceptadas["es_nuevo"]) & (aceptadas["tipo_donacion"] == "Altruista")][
            "donante_id"
        ]
    )
    convertidos = len(rep_iniciales & alt_posteriores)

    print("=" * 76)
    print("RESUMEN DE VALIDACIÓN - PREDICTOR DE RETENCIÓN Y CONVERSIÓN DE DONANTES")
    print("=" * 76)
    print(f"Ventana histórica : {SIMULATION_START_DATE} a {SIMULATION_END_DATE}")
    print(f"Fecha de corte    : {fecha_corte}")
    print(f"Donantes únicos   : {total_donantes:,}")
    print(f"Total atenciones  : {total_atenciones:,}")
    print(f"Total llamadas    : {total_llamadas:,}")

    print("\n1. ACEPTACIÓN Y RECHAZOS")
    print(f"   - Aceptadas          : {n_acept:,} ({n_acept / total_atenciones:.2%})")
    print(f"   - Rechazadas         : {n_rech:,} ({n_rech / total_atenciones:.2%})")
    print(f"     * Temporal         : {n_temp:,} ({n_temp / total_atenciones:.2%} total | {n_temp / n_rech:.2%} rechazos)")
    print(f"     * Definitivo       : {n_def:,} ({n_def / total_atenciones:.2%} total | {n_def / n_rech:.2%} rechazos)")
    print("   - Top motivos de rechazo:")
    for motivo, cnt in rechazadas["motivo_rechazo"].value_counts().items():
        print(f"     * {motivo:<40}: {cnt:,} ({cnt / n_rech:.2%})")

    print("\n2. TIPO DE DONACIÓN (SOBRE ATENCIONES ACEPTADAS)")
    print(f"   - Reposición         : {n_rep:,} ({n_rep / n_acept:.2%})")
    print(f"   - Altruista          : {n_alt:,} ({n_alt / n_acept:.2%})")
    print(
        f"   - Conversión Rep->Alt: {convertidos:,} de {len(rep_iniciales):,} "
        f"donantes iniciales de reposición ({convertidos / max(1, len(rep_iniciales)):.2%})"
    )

    print("\n3. DEMOGRAFÍA: SEXO BIOLÓGICO, GÉNERO Y DIVERSIDAD")
    for sexo, cnt in donantes_df["sexo_biologico"].value_counts().items():
        print(f"   - Sexo {sexo:<12} : {cnt:,} ({cnt / total_donantes:.2%})")
    for genero, cnt in donantes_df["genero"].value_counts().items():
        print(f"   - Género {genero:<10} : {cnt:,} ({cnt / total_donantes:.2%})")
    trans_div = int(
        (
            (donantes_df["sexo_biologico"] != donantes_df["genero"])
            | (donantes_df["genero"] == "No binario")
        ).sum()
    )
    hombres_trans = int(
        (
            (donantes_df["sexo_biologico"] == "Femenino")
            & (donantes_df["genero"] == "Masculino")
        ).sum()
    )
    print(
        f"   - Personas trans/diversas: {trans_div:,} ({trans_div / total_donantes:.2%}) "
        f"[incluye {hombres_trans:,} hombres trans con intervalo 90d]"
    )

    print("\n4. RANGO ETARIO Y REGLAS DE RECONVERSIÓN")
    edad_min_at = int(atenciones_df["edad_en_atencion"].min())
    edad_max_at = int(atenciones_df["edad_en_atencion"].max())
    edad_max_acept = int(aceptadas["edad_en_atencion"].max())
    n_17_at = int((atenciones_df["edad_en_atencion"] == 17).sum())
    n_gt70_acept = int((aceptadas["edad_en_atencion"] > 70).sum())
    print(f"   - Edad en atenciones        : {edad_min_at} a {edad_max_at} años")
    print(f"   - Edad máx. en aceptadas    : {edad_max_acept} años (aceptados >70: {n_gt70_acept})")
    print(f"   - Atenciones con 17 años    : {n_17_at:,} ({n_17_at / total_atenciones:.2%}, meta <2%)")

    edades_corte = donantes_df["fecha_nacimiento"].map(
        lambda fn: calcular_edad(fn, fecha_corte)
    )
    prioridades = edades_corte.map(clasificar_prioridad_reconversion)
    for prio, cnt in prioridades.value_counts().items():
        print(f"   - Prioridad reconversión [{prio:<16}]: {cnt:,} ({cnt / total_donantes:.2%})")

    print("\n5. GRUPOS SANGUÍNEOS (DONANTES ÚNICOS)")
    for grp, cnt in donantes_df["grupo_sanguineo"].value_counts().items():
        print(f"   - {grp:<4}: {cnt:,} ({cnt / total_donantes:.2%})")

    print("\n6. ESTADO DE ELEGIBILIDAD Y PREFERENCIA NO LLAMAR AL CORTE")
    for est, cnt in donantes_df["estado_elegibilidad_actual"].value_counts().items():
        print(f"   - {est:<22}: {cnt:,} ({cnt / total_donantes:.2%})")
    n_no_llamar = int(donantes_df["preferencia_no_llamar"].sum())
    print(
        f"   - Preferencia no llamar : {n_no_llamar:,} ({n_no_llamar / total_donantes:.2%})"
    )

    conteo_listas, total_elegibles, n_stock_critico = _construir_resumen_listas_cascada(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        llamadas_df=llamadas_df,
        fecha_corte=fecha_corte,
    )
    print(f"\n7. ELEGIBLES DISPONIBLES POR LISTA DE CASCADA (CORTE: {fecha_corte})")
    print(f"   - Total donantes clínicamente elegibles hoy : {total_elegibles:,}")
    orden_listas = [
        "4to_mes",
        "4to_mes_rellamado",
        "5to_mes",
        "5to_mes_rellamado",
        "8vo_mes",
        "8vo_mes_rellamado",
    ]
    total_en_listas = 0
    for nombre in orden_listas:
        cnt = conteo_listas.get(nombre, 0)
        total_en_listas += cnt
        print(f"   - {nombre:<20}: {cnt:,}")
    print(f"   - Total en listas regulares (>=4 meses)     : {total_en_listas:,}")
    print(
        f"   - Elegibles 90-119d (solo stock_critico)    : {n_stock_critico:,}"
    )
    print("=" * 76)


def main() -> None:
    """Orquesta generación, persistencia dual (CSV/Parquet + SQLite) y validación."""
    dataset = generar_dataset_sintetico(
        n_donantes=INITIAL_DONOR_POOL_SIZE,
        start_date=SIMULATION_START_DATE,
        end_date=SIMULATION_END_DATE,
        seed=RANDOM_SEED,
    )

    archivos = save_dataset_to_files(
        donantes_df=dataset.donantes,
        atenciones_df=dataset.atenciones,
        llamadas_df=dataset.gestion_llamadas,
        output_dir=RAW_DATA_DIR,
    )
    save_dataset_to_sqlite(
        donantes_df=dataset.donantes,
        atenciones_df=dataset.atenciones,
        llamadas_df=dataset.gestion_llamadas,
        db_path=DB_PATH,
        replace=True,
    )

    # Lectura de verificación desde SQLite
    donantes_db = load_table_from_sqlite("donantes", db_path=DB_PATH)
    atenciones_db = load_table_from_sqlite("atenciones", db_path=DB_PATH)
    llamadas_db = load_table_from_sqlite("gestion_llamadas", db_path=DB_PATH)

    imprimir_resumen_validacion(
        donantes_df=donantes_db,
        atenciones_df=atenciones_db,
        llamadas_df=llamadas_db,
        fecha_corte=DEFAULT_CUTOFF_DATE,
    )
    print(f"SQLite generado en : {DB_PATH}")
    print(f"Archivos planos en : {RAW_DATA_DIR} ({len(archivos)} archivos CSV/Parquet)")


if __name__ == "__main__":
    main()
