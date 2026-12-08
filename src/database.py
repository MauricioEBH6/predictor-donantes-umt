"""Persistencia dual: base de datos relacional SQLite y archivos planos CSV/Parquet.

Implementa el esquema normalizado compatible con exportaciones e-Delphyn,
inserción transaccional parametrizada y lectura tipada desde SQLite.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from src.config import DB_PATH, RAW_DATA_DIR

ALLOWED_TABLES: Tuple[str, ...] = ("donantes", "atenciones", "gestion_llamadas")

SCHEMA_SQL: str = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS donantes (
    donante_id TEXT PRIMARY KEY,
    telefono TEXT NOT NULL,
    sexo_biologico TEXT NOT NULL CHECK (sexo_biologico IN ('Femenino', 'Masculino')),
    genero TEXT NOT NULL CHECK (genero IN ('Femenino', 'Masculino', 'No binario')),
    fecha_nacimiento TEXT NOT NULL,
    grupo_sanguineo TEXT NOT NULL CHECK (
        grupo_sanguineo IN ('O+', 'A+', 'B+', 'O-', 'A-', 'AB+', 'B-', 'AB-')
    ),
    nivel_estudio TEXT NOT NULL CHECK (
        nivel_estudio IN ('Básica', 'Media', 'Técnico Superior', 'Universitaria', 'Postgrado')
    ),
    estado_elegibilidad_actual TEXT NOT NULL CHECK (
        estado_elegibilidad_actual IN ('Elegible', 'Diferido_Temporal', 'Excluido_Definitivo')
    ),
    fecha_fin_diferimiento TEXT,
    preferencia_no_llamar INTEGER NOT NULL CHECK (preferencia_no_llamar IN (0, 1))
);

CREATE TABLE IF NOT EXISTS atenciones (
    atencion_id TEXT PRIMARY KEY,
    donante_id TEXT NOT NULL,
    fecha_atencion TEXT NOT NULL,
    edad_en_atencion INTEGER NOT NULL CHECK (edad_en_atencion >= 0),
    es_nuevo INTEGER NOT NULL CHECK (es_nuevo IN (0, 1)),
    estado_atencion TEXT NOT NULL CHECK (estado_atencion IN ('Aceptado', 'Rechazado')),
    tipo_rechazo TEXT NOT NULL CHECK (tipo_rechazo IN ('Ninguno', 'Temporal', 'Definitivo')),
    motivo_rechazo TEXT,
    dias_diferimiento INTEGER CHECK (dias_diferimiento IS NULL OR dias_diferimiento >= 0),
    tipo_donacion TEXT NOT NULL CHECK (
        tipo_donacion IN ('Altruista', 'Reposición', 'No_Aplica')
    ),
    FOREIGN KEY (donante_id) REFERENCES donantes (donante_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS gestion_llamadas (
    llamada_id TEXT PRIMARY KEY,
    donante_id TEXT NOT NULL,
    fecha_llamada TEXT NOT NULL,
    fecha_hora_registro TEXT,
    lista_origen TEXT NOT NULL CHECK (
        lista_origen IN (
            '4to_mes', '4to_mes_rellamado',
            '5to_mes', '5to_mes_rellamado',
            '8vo_mes', '8vo_mes_rellamado',
            'stock_critico'
        )
    ),
    resultado_llamada TEXT NOT NULL CHECK (
        resultado_llamada IN (
            'Cita_Agendada', 'No_Contesta', 'Rechaza_Por_Ahora', 'No_Volver_A_Llamar'
        )
    ),
    usuario_registro TEXT NOT NULL,
    FOREIGN KEY (donante_id) REFERENCES donantes (donante_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_atenciones_donante_fecha
    ON atenciones (donante_id, fecha_atencion);

CREATE INDEX IF NOT EXISTS idx_atenciones_estado
    ON atenciones (estado_atencion, tipo_donacion);

CREATE INDEX IF NOT EXISTS idx_llamadas_donante_fecha
    ON gestion_llamadas (donante_id, fecha_llamada);
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    """Abre una conexión SQLite asegurando directorio padre y claves foráneas activas."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _to_iso_date(value: Any) -> Optional[str]:
    """Convierte valores de fecha o nulos de pandas/Python a ISO-8601 (`YYYY-MM-DD`)."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _to_nullable_int(value: Any) -> Optional[int]:
    """Convierte un entero nullable (pandas NA/NaN/None) a `int` o `None`."""
    if value is None or pd.isna(value):
        return None
    return int(value)


def init_database(db_path: Path = DB_PATH, recreate: bool = False) -> None:
    """Inicializa el esquema relacional en SQLite.

    Args:
        db_path: Ruta al archivo `.db` de SQLite.
        recreate: Si es True, elimina tablas existentes antes de crearlas.
    """
    with _connect(db_path) as conn:
        if recreate:
            conn.executescript(
                """
                PRAGMA foreign_keys = OFF;
                DROP TABLE IF EXISTS gestion_llamadas;
                DROP TABLE IF EXISTS atenciones;
                DROP TABLE IF EXISTS donantes;
                PRAGMA foreign_keys = ON;
                """
            )
        conn.executescript(SCHEMA_SQL)
        conn.commit()


def save_dataset_to_sqlite(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    db_path: Path = DB_PATH,
    replace: bool = True,
) -> None:
    """Persiste las tres tablas normalizadas en SQLite con consultas parametrizadas.

    Args:
        donantes_df: DataFrame de donantes únicos.
        atenciones_df: DataFrame de atenciones históricas.
        llamadas_df: DataFrame de historial de gestión de llamadas.
        db_path: Ruta de la base de datos SQLite.
        replace: Si es True, recrea el esquema limpio antes de insertar.
    """
    init_database(db_path=db_path, recreate=replace)

    donantes_rows: List[Tuple[Any, ...]] = [
        (
            str(row["donante_id"]),
            str(row["telefono"]),
            str(row["sexo_biologico"]),
            str(row["genero"]),
            _to_iso_date(row["fecha_nacimiento"]),
            str(row["grupo_sanguineo"]),
            str(row["nivel_estudio"]),
            str(row["estado_elegibilidad_actual"]),
            _to_iso_date(row["fecha_fin_diferimiento"]),
            int(bool(row["preferencia_no_llamar"])),
        )
        for row in donantes_df.to_dict(orient="records")
    ]

    atenciones_rows: List[Tuple[Any, ...]] = [
        (
            str(row["atencion_id"]),
            str(row["donante_id"]),
            _to_iso_date(row["fecha_atencion"]),
            int(row["edad_en_atencion"]),
            int(bool(row["es_nuevo"])),
            str(row["estado_atencion"]),
            str(row["tipo_rechazo"]),
            None if pd.isna(row["motivo_rechazo"]) else str(row["motivo_rechazo"]),
            _to_nullable_int(row["dias_diferimiento"]),
            str(row["tipo_donacion"]),
        )
        for row in atenciones_df.to_dict(orient="records")
    ]

    llamadas_rows: List[Tuple[Any, ...]] = [
        (
            str(row["llamada_id"]),
            str(row["donante_id"]),
            _to_iso_date(row["fecha_llamada"]),
            str(row["lista_origen"]),
            str(row["resultado_llamada"]),
            str(row["usuario_registro"]),
        )
        for row in llamadas_df.to_dict(orient="records")
    ]

    with _connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO donantes (
                donante_id, telefono, sexo_biologico, genero, fecha_nacimiento,
                grupo_sanguineo, nivel_estudio, estado_elegibilidad_actual,
                fecha_fin_diferimiento, preferencia_no_llamar
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            donantes_rows,
        )
        conn.executemany(
            """
            INSERT INTO atenciones (
                atencion_id, donante_id, fecha_atencion, edad_en_atencion, es_nuevo,
                estado_atencion, tipo_rechazo, motivo_rechazo, dias_diferimiento,
                tipo_donacion
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            atenciones_rows,
        )
        if llamadas_rows:
            conn.executemany(
                """
                INSERT INTO gestion_llamadas (
                    llamada_id, donante_id, fecha_llamada, lista_origen,
                    resultado_llamada, usuario_registro
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                llamadas_rows,
            )
        conn.commit()


def _parse_iso_series(series: pd.Series) -> pd.Series:
    """Convierte una serie de strings ISO-8601 (con posibles nulos) a `datetime.date`."""
    return series.map(
        lambda v: None if v is None or pd.isna(v) else date.fromisoformat(str(v))
    )


def load_table_from_sqlite(
    table_name: str,
    db_path: Path = DB_PATH,
    where_clause: Optional[str] = None,
    params: Iterable[Any] = (),
) -> pd.DataFrame:
    """Lee una tabla autorizada desde SQLite con tipado limpio de fechas y booleanos.

    Args:
        table_name: Nombre de tabla perteneciente a `ALLOWED_TABLES`.
        db_path: Ruta al archivo SQLite.
        where_clause: Cláusula WHERE parametrizada opcional (sin la palabra WHERE).
        params: Parámetros posicionales para la cláusula WHERE.

    Returns:
        DataFrame con los registros leídos.

    Raises:
        ValueError: Si `table_name` no está en la lista blanca.
    """
    if table_name not in ALLOWED_TABLES:
        raise ValueError(
            f"Tabla no permitida: '{table_name}'. Debe ser una de {ALLOWED_TABLES}."
        )

    query = f"SELECT * FROM {table_name}"
    if where_clause:
        query = f"{query} WHERE {where_clause}"

    with _connect(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=tuple(params))

    if table_name == "donantes" and not df.empty:
        df["fecha_nacimiento"] = _parse_iso_series(df["fecha_nacimiento"])
        df["fecha_fin_diferimiento"] = _parse_iso_series(df["fecha_fin_diferimiento"])
        df["preferencia_no_llamar"] = df["preferencia_no_llamar"].astype(bool)
    elif table_name == "atenciones" and not df.empty:
        df["fecha_atencion"] = _parse_iso_series(df["fecha_atencion"])
        df["es_nuevo"] = df["es_nuevo"].astype(bool)
        df["dias_diferimiento"] = df["dias_diferimiento"].astype("Int64")
    elif table_name == "gestion_llamadas" and not df.empty:
        df["fecha_llamada"] = _parse_iso_series(df["fecha_llamada"])

    return df


def save_dataset_to_files(
    donantes_df: pd.DataFrame,
    atenciones_df: pd.DataFrame,
    llamadas_df: pd.DataFrame,
    output_dir: Path = RAW_DATA_DIR,
) -> Dict[str, Path]:
    """Exporta las tablas normalizadas en formatos CSV (UTF-8) y Parquet (pyarrow).

    Args:
        donantes_df: DataFrame de donantes.
        atenciones_df: DataFrame de atenciones.
        llamadas_df: DataFrame de gestión de llamadas.
        output_dir: Directorio de salida (`data/raw/`).

    Returns:
        Diccionario mapeando nombre de artefacto -> ruta creada.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "donantes": donantes_df,
        "atenciones": atenciones_df,
        "gestion_llamadas": llamadas_df,
    }
    written_paths: Dict[str, Path] = {}

    for name, df in tables.items():
        csv_path = output_dir / f"{name}.csv"
        parquet_path = output_dir / f"{name}.parquet"

        df.to_csv(csv_path, index=False, encoding="utf-8")
        df.to_parquet(parquet_path, index=False, engine="pyarrow")

        written_paths[f"{name}_csv"] = csv_path
        written_paths[f"{name}_parquet"] = parquet_path

    return written_paths
