"""Ingesta mensual incremental de archivos CSV desde e-Delphyn hacia SQLite.

Permite anexar uno o múltiples archivos CSV mensuales a la base de datos ampliada
(`donantes_umt.db`) y opcionalmente actualizar respaldos planos (`data/raw/`),
garantizando:
- Mapeo flexible de columnas con autodetección inteligente.
- Deduplicación estricta de donantes (`donante_id`) y atenciones
  (`atencion_id` y llave clínica natural `(donante_id, fecha_atencion)`).
- Validación de formato y reglas clínicas (edad 17–70 en aceptadas, fechas válidas)
  con reporte detallado de filas nuevas, omitidas por duplicado y errores.
- Recálculo automático de `es_nuevo` y del estado de elegibilidad del donante
  tras incorporar nuevas atenciones.
"""

from __future__ import annotations

import io
import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import pandas as pd

from src.config import (
    ATTENDANCE_STATES,
    BIOLOGICAL_SEXES,
    BLOOD_GROUPS_ORDER,
    DB_PATH,
    DEFAULT_CUTOFF_DATE,
    DONATION_TYPES,
    EDUCATION_LEVEL_WEIGHTS,
    ELIGIBILITY_STATES,
    GENDERS,
    MAX_DONATION_AGE,
    MIN_DONATION_AGE,
    RAW_DATA_DIR,
    REJECTION_TYPES,
)
from src.database import (
    init_database,
    load_table_from_sqlite,
    save_dataset_to_files,
)
from src.domain_rules import calcular_edad

VALID_EDUCATION_LEVELS: Tuple[str, ...] = tuple(EDUCATION_LEVEL_WEIGHTS.keys())

REQUIRED_INGESTION_FIELDS: Tuple[str, ...] = (
    "donante_id",
    "telefono",
    "fecha_nacimiento",
    "grupo_sanguineo",
    "genero",
)

OPTIONAL_INGESTION_FIELDS: Tuple[str, ...] = (
    "sexo_biologico",
    "nivel_estudio",
    "estado_elegibilidad_actual",
    "preferencia_no_llamar",
    "atencion_id",
    "fecha_atencion",
    "estado_atencion",
    "tipo_rechazo",
    "motivo_rechazo",
    "dias_diferimiento",
    "tipo_donacion",
)

COLUMN_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "donante_id": ("donante_id", "id_donante", "codigo_donante", "cod_donante", "rut", "id"),
    "telefono": ("telefono", "fono", "celular", "tel", "movil"),
    "fecha_nacimiento": ("fecha_nacimiento", "fecha_nac", "fnac", "nacimiento"),
    "grupo_sanguineo": ("grupo_sanguineo", "grupo_rh", "grupo", "abo"),
    "genero": ("genero", "identidad_genero"),
    "sexo_biologico": ("sexo_biologico", "sexo"),
    "nivel_estudio": ("nivel_estudio", "escolaridad", "estudios", "educacion"),
    "estado_elegibilidad_actual": ("estado_elegibilidad_actual", "estado_elegibilidad", "elegibilidad"),
    "preferencia_no_llamar": ("preferencia_no_llamar", "no_llamar", "excluir_llamado"),
    "atencion_id": ("atencion_id", "id_atencion", "nro_atencion", "folio"),
    "fecha_atencion": ("fecha_atencion", "fecha_donacion", "ultima_donacion", "fecha_visita", "fecha"),
    "estado_atencion": ("estado_atencion", "resultado_atencion", "resultado", "estado"),
    "tipo_rechazo": ("tipo_rechazo", "clasificacion_rechazo"),
    "motivo_rechazo": ("motivo_rechazo", "causa_rechazo", "motivo_diferimiento", "motivo"),
    "dias_diferimiento": ("dias_diferimiento", "diferimiento_dias", "dias_exclusion"),
    "tipo_donacion": ("tipo_donacion", "modalidad", "modalidad_previa", "tipo"),
}


@dataclass(frozen=True)
class IngestionErrorRow:
    """Detalle de una fila descartada por error de formato o validación clínica."""

    archivo: str
    fila: int
    donante_id: str
    motivo: str


@dataclass
class IngestionReport:
    """Resumen completo de una ingesta incremental mensual de CSV."""

    archivos_procesados: int = 0
    filas_leidas: int = 0
    donantes_nuevos: int = 0
    donantes_actualizados: int = 0
    donantes_omitidos_duplicado: int = 0
    atenciones_nuevas: int = 0
    atenciones_omitidas_duplicado: int = 0
    filas_con_error: int = 0
    errores: List[IngestionErrorRow] = field(default_factory=list)
    total_donantes_bd: int = 0
    total_atenciones_bd: int = 0

    def errores_como_dataframe(self) -> pd.DataFrame:
        """Retorna el listado de errores como DataFrame legible."""
        if not self.errores:
            return pd.DataFrame(columns=["Archivo", "Fila", "ID Donante", "Motivo"])
        return pd.DataFrame(
            [
                {
                    "Archivo": e.archivo,
                    "Fila": e.fila,
                    "ID Donante": e.donante_id,
                    "Motivo": e.motivo,
                }
                for e in self.errores
            ]
        )


def leer_csv_flexible(fuente: Union[Path, str, bytes, io.IOBase]) -> pd.DataFrame:
    """Lee un CSV soportando separador coma/punto y coma y codificación UTF-8/Latin-1."""
    raw_bytes: bytes
    if isinstance(fuente, (Path, str)):
        raw_bytes = Path(fuente).read_bytes()
    elif isinstance(fuente, bytes):
        raw_bytes = fuente
    else:
        pos = fuente.tell() if hasattr(fuente, "tell") else None
        contenido = fuente.read()
        if pos is not None and hasattr(fuente, "seek"):
            fuente.seek(pos)
        raw_bytes = contenido.encode("utf-8") if isinstance(contenido, str) else contenido

    ultimo_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            texto = raw_bytes.decode(encoding)
            primera_linea = texto.splitlines()[0] if texto.splitlines() else ""
            sep = ";" if primera_linea.count(";") > primera_linea.count(",") else ","
            return pd.read_csv(io.StringIO(texto), sep=sep, dtype=str, keep_default_na=True)
        except Exception as exc:
            ultimo_error = exc

    raise ValueError(f"No se pudo decodificar/leer el archivo CSV: {ultimo_error}")


def sugerir_mapeo_columnas(columnas: Sequence[str]) -> Dict[str, Optional[str]]:
    """Sugiere automáticamente el mapeo de columnas CSV -> esquema interno."""
    mapeo: Dict[str, Optional[str]] = {}
    cols_lower = {c.strip().lower(): c for c in columnas}
    usadas: Set[str] = set()

    for campo, sinonimos in COLUMN_SYNONYMS.items():
        encontrado: Optional[str] = None
        # 1. Coincidencia exacta primero
        for sin in sinonimos:
            if sin in cols_lower and cols_lower[sin] not in usadas:
                encontrado = cols_lower[sin]
                break
        # 2. Coincidencia parcial segura
        if encontrado is None:
            for sin in sinonimos:
                for col_l, col_orig in cols_lower.items():
                    if sin in col_l and col_orig not in usadas:
                        encontrado = col_orig
                        break
                if encontrado is not None:
                    break
        mapeo[campo] = encontrado
        if encontrado is not None:
            usadas.add(encontrado)

    return mapeo


def _limpiar_texto(valor: Any) -> str:
    """Normaliza celdas nulas/NaN a string vacío."""
    if valor is None or pd.isna(valor):
        return ""
    texto = str(valor).strip()
    return "" if texto.lower() in ("nan", "none", "null") else texto


def _parsear_fecha(valor: Any) -> Optional[date]:
    """Parsea fechas en formato ISO (`YYYY-MM-DD`) o chileno (`DD/MM/YYYY`, `DD-MM-YYYY`)."""
    texto = _limpiar_texto(valor)
    if not texto:
        return None
    # Intentar ISO estricto primero
    try:
        return date.fromisoformat(texto[:10])
    except ValueError:
        pass
    for dayfirst in (True, False):
        ts = pd.to_datetime(texto, errors="coerce", dayfirst=dayfirst)
        if not pd.isna(ts):
            return ts.date()
    return None


def _parsear_booleano(valor: Any, default: bool = False) -> bool:
    texto = _limpiar_texto(valor).lower()
    if not texto:
        return default
    if texto in ("1", "true", "si", "sí", "s", "yes", "y", "verdadero"):
        return True
    if texto in ("0", "false", "no", "n", "falso"):
        return False
    return default


def _normalizar_catalogo(
    valor: Any,
    validos: Tuple[str, ...],
    alias: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    texto = _limpiar_texto(valor)
    if not texto:
        return None
    for opcion in validos:
        if texto.lower() == opcion.lower():
            return opcion
    if alias and texto.lower() in alias:
        return alias[texto.lower()]
    return None


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _siguiente_seq_atencion(conn: sqlite3.Connection) -> int:
    row = conn.execute(
        """
        SELECT MAX(CAST(SUBSTR(atencion_id, 5) AS INTEGER))
        FROM atenciones
        WHERE atencion_id LIKE 'ATE-%'
        """
    ).fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _recalcular_estado_y_es_nuevo(
    conn: sqlite3.Connection,
    donantes_afectados: Set[str],
    fecha_referencia: date,
) -> None:
    """Sincroniza `es_nuevo`, `estado_elegibilidad_actual` y `fecha_fin_diferimiento`."""
    for d_id in donantes_afectados:
        fila_d = conn.execute(
            "SELECT fecha_nacimiento, estado_elegibilidad_actual FROM donantes WHERE donante_id = ?",
            (d_id,),
        ).fetchone()
        if not fila_d:
            continue
        f_nac = date.fromisoformat(str(fila_d[0]))
        estado_previo = str(fila_d[1])

        atenciones = conn.execute(
            """
            SELECT atencion_id, fecha_atencion, estado_atencion, tipo_rechazo, dias_diferimiento
            FROM atenciones
            WHERE donante_id = ?
            ORDER BY fecha_atencion ASC, atencion_id ASC
            """,
            (d_id,),
        ).fetchall()

        # 1. Garantizar es_nuevo = 1 SOLO en la primera atención Aceptada histórica
        primera_aceptada_id: Optional[str] = None
        for at_id, _, est_at, _, _ in atenciones:
            if est_at == "Aceptado":
                primera_aceptada_id = str(at_id)
                break

        conn.execute("UPDATE atenciones SET es_nuevo = 0 WHERE donante_id = ?", (d_id,))
        if primera_aceptada_id is not None:
            conn.execute(
                "UPDATE atenciones SET es_nuevo = 1 WHERE atencion_id = ?",
                (primera_aceptada_id,),
            )

        # 2. Recalcular estado clínico vigente al corte `fecha_referencia`
        edad_corte = calcular_edad(f_nac, fecha_referencia)
        excluido_def = (edad_corte > MAX_DONATION_AGE) or (
            estado_previo == "Excluido_Definitivo"
        )
        fin_dif: Optional[date] = None

        for _, f_at_str, est_at, tipo_rech, dias_dif in atenciones:
            f_at = date.fromisoformat(str(f_at_str))
            if tipo_rech == "Definitivo":
                excluido_def = True
                fin_dif = None
            elif tipo_rech == "Temporal" and dias_dif is not None:
                candidata = f_at + timedelta(days=int(dias_dif))
                if fin_dif is None or candidata > fin_dif:
                    fin_dif = candidata
            elif est_at == "Aceptado":
                fin_dif = None

        if excluido_def:
            nuevo_estado = "Excluido_Definitivo"
            nuevo_fin_dif: Optional[str] = None
        elif fin_dif is not None and fecha_referencia < fin_dif:
            nuevo_estado = "Diferido_Temporal"
            nuevo_fin_dif = fin_dif.isoformat()
        else:
            nuevo_estado = "Elegible"
            nuevo_fin_dif = None

        conn.execute(
            """
            UPDATE donantes
            SET estado_elegibilidad_actual = ?, fecha_fin_diferimiento = ?
            WHERE donante_id = ?
            """,
            (nuevo_estado, nuevo_fin_dif, d_id),
        )


def ingestar_dataframes_incrementales(
    fuentes: Sequence[Tuple[str, pd.DataFrame]],
    mapeo_columnas: Optional[Dict[str, Optional[str]]] = None,
    db_path: Path = DB_PATH,
    actualizar_respaldos: bool = False,
    raw_output_dir: Path = RAW_DATA_DIR,
    fecha_referencia_estado: Optional[date] = None,
) -> IngestionReport:
    """Incorpora incrementalmente uno o varios DataFrames de CSV e-Delphyn en SQLite.

    Reglas de deduplicación:
    - Donantes: clave `donante_id`. Si ya existe, se omite duplicado (actualiza
      teléfono o `preferencia_no_llamar` solo si aporta valor más reciente/restrictivo).
    - Atenciones: clave exacta `atencion_id` (si viene informada) y clave clínica
      natural `(donante_id, fecha_atencion)`. Evita duplicados contra SQLite y
      dentro del mismo lote de archivos mensuales.

    Args:
        fuentes: Secuencia de pares `(nombre_archivo, DataFrame)`.
        mapeo_columnas: Mapeo explícito campo interno -> columna del CSV. Si es None,
            se autodetecta por archivo mediante `sugerir_mapeo_columnas`.
        db_path: Ruta al archivo SQLite ampliado.
        actualizar_respaldos: Si es True, sincroniza CSV y Parquet en `raw_output_dir`.
        raw_output_dir: Directorio de archivos planos de respaldo.
        fecha_referencia_estado: Fecha de referencia para recalcular elegibilidad
            (por defecto `max(DEFAULT_CUTOFF_DATE, max_fecha_atencion_ingresada)`).

    Returns:
        `IngestionReport` con conteos exactos y listado de filas con error.
    """
    init_database(db_path=db_path, recreate=False)
    reporte = IngestionReport()

    alias_genero = {
        "f": "Femenino",
        "fem": "Femenino",
        "mujer": "Femenino",
        "m": "Masculino",
        "masc": "Masculino",
        "hombre": "Masculino",
        "nb": "No binario",
        "no_binario": "No binario",
        "no-binario": "No binario",
    }
    alias_sexo = {
        "f": "Femenino",
        "fem": "Femenino",
        "mujer": "Femenino",
        "m": "Masculino",
        "masc": "Masculino",
        "hombre": "Masculino",
    }
    alias_estado_at = {
        "aceptada": "Aceptado",
        "efectiva": "Aceptado",
        "donado": "Aceptado",
        "aprobado": "Aceptado",
        "rechazada": "Rechazado",
        "diferido": "Rechazado",
        "diferida": "Rechazado",
    }
    alias_tipo_don = {
        "reposicion": "Reposición",
        "rep": "Reposición",
        "voluntario": "Altruista",
        "voluntaria": "Altruista",
        "altruista": "Altruista",
        "no aplica": "No_Aplica",
        "no_aplica": "No_Aplica",
        "na": "No_Aplica",
    }
    alias_tipo_rech = {
        "ninguno": "Ninguno",
        "ninguna": "Ninguno",
        "temporal": "Temporal",
        "transitorio": "Temporal",
        "definitivo": "Definitivo",
        "permanente": "Definitivo",
    }

    with _connect(db_path) as conn:
        # Cargar claves existentes para deduplicación rápida O(1)
        donantes_existentes: Dict[str, Tuple[str, date, int]] = {
            str(r[0]): (str(r[1]), date.fromisoformat(str(r[2])), int(r[3]))
            for r in conn.execute(
                "SELECT donante_id, telefono, fecha_nacimiento, preferencia_no_llamar FROM donantes"
            ).fetchall()
        }
        atencion_ids_existentes: Set[str] = {
            str(r[0]) for r in conn.execute("SELECT atencion_id FROM atenciones").fetchall()
        }
        claves_atencion_existentes: Set[Tuple[str, str]] = {
            (str(r[0]), str(r[1]))
            for r in conn.execute(
                "SELECT donante_id, fecha_atencion FROM atenciones"
            ).fetchall()
        }

        seq_atencion = _siguiente_seq_atencion(conn)
        donantes_afectados: Set[str] = set()
        donantes_contados_duplicado: Set[str] = set()
        max_fecha_atencion: Optional[date] = None

        for nombre_archivo, df_raw in fuentes:
            reporte.archivos_procesados += 1
            if df_raw.empty:
                continue

            mapeo = (
                dict(mapeo_columnas)
                if mapeo_columnas is not None
                else sugerir_mapeo_columnas(list(df_raw.columns))
            )

            # Validar que existan columnas obligatorias en este CSV
            faltantes = [
                campo
                for campo in REQUIRED_INGESTION_FIELDS
                if not mapeo.get(campo) or mapeo[campo] not in df_raw.columns
            ]
            if faltantes:
                reporte.filas_con_error += len(df_raw)
                reporte.filas_leidas += len(df_raw)
                reporte.errores.append(
                    IngestionErrorRow(
                        archivo=nombre_archivo,
                        fila=0,
                        donante_id="",
                        motivo=f"Faltan columnas obligatorias en el CSV: {', '.join(faltantes)}",
                    )
                )
                continue

            for idx, row in enumerate(df_raw.to_dict(orient="records"), start=2):
                reporte.filas_leidas += 1

                d_id = _limpiar_texto(row.get(mapeo["donante_id"] or ""))
                if not d_id:
                    reporte.filas_con_error += 1
                    reporte.errores.append(
                        IngestionErrorRow(nombre_archivo, idx, "", "ID de donante vacío")
                    )
                    continue

                telefono = _limpiar_texto(row.get(mapeo["telefono"] or ""))
                if not telefono:
                    reporte.filas_con_error += 1
                    reporte.errores.append(
                        IngestionErrorRow(nombre_archivo, idx, d_id, "Teléfono vacío")
                    )
                    continue

                f_nac = _parsear_fecha(row.get(mapeo["fecha_nacimiento"] or ""))
                if f_nac is None:
                    reporte.filas_con_error += 1
                    reporte.errores.append(
                        IngestionErrorRow(
                            nombre_archivo,
                            idx,
                            d_id,
                            "Fecha de nacimiento inválida o vacía",
                        )
                    )
                    continue

                grupo = _normalizar_catalogo(
                    row.get(mapeo["grupo_sanguineo"] or ""), BLOOD_GROUPS_ORDER
                )
                if grupo is None:
                    reporte.filas_con_error += 1
                    reporte.errores.append(
                        IngestionErrorRow(
                            nombre_archivo,
                            idx,
                            d_id,
                            f"Grupo sanguíneo no reconocido: '{_limpiar_texto(row.get(mapeo['grupo_sanguineo'] or ''))}'",
                        )
                    )
                    continue

                genero = _normalizar_catalogo(
                    row.get(mapeo["genero"] or ""), GENDERS, alias_genero
                )
                if genero is None:
                    reporte.filas_con_error += 1
                    reporte.errores.append(
                        IngestionErrorRow(
                            nombre_archivo,
                            idx,
                            d_id,
                            f"Género no reconocido: '{_limpiar_texto(row.get(mapeo['genero'] or ''))}'",
                        )
                    )
                    continue

                col_sexo = mapeo.get("sexo_biologico")
                sexo_default = genero if genero in BIOLOGICAL_SEXES else "Femenino"
                sexo_bio = (
                    _normalizar_catalogo(row.get(col_sexo), BIOLOGICAL_SEXES, alias_sexo)
                    if col_sexo and col_sexo in df_raw.columns
                    else sexo_default
                ) or sexo_default

                col_edu = mapeo.get("nivel_estudio")
                nivel_edu = (
                    _normalizar_catalogo(row.get(col_edu), VALID_EDUCATION_LEVELS)
                    if col_edu and col_edu in df_raw.columns
                    else None
                ) or "Media"

                col_est_el = mapeo.get("estado_elegibilidad_actual")
                estado_el = (
                    _normalizar_catalogo(row.get(col_est_el), ELIGIBILITY_STATES)
                    if col_est_el and col_est_el in df_raw.columns
                    else None
                ) or "Elegible"

                col_no_llamar = mapeo.get("preferencia_no_llamar")
                pref_no_llamar = (
                    _parsear_booleano(row.get(col_no_llamar), default=False)
                    if col_no_llamar and col_no_llamar in df_raw.columns
                    else False
                )

                # Evaluar si esta fila trae también una atención para validar antes de insertar
                col_f_at = mapeo.get("fecha_atencion")
                f_at_raw = (
                    row.get(col_f_at)
                    if col_f_at and col_f_at in df_raw.columns
                    else None
                )
                f_at_texto = _limpiar_texto(f_at_raw)
                f_at: Optional[date] = None
                if f_at_texto:
                    f_at = _parsear_fecha(f_at_texto)
                    if f_at is None:
                        reporte.filas_con_error += 1
                        reporte.errores.append(
                            IngestionErrorRow(
                                nombre_archivo,
                                idx,
                                d_id,
                                f"Fecha de atención inválida: '{f_at_texto}'",
                            )
                        )
                        continue
                    if f_at < f_nac:
                        reporte.filas_con_error += 1
                        reporte.errores.append(
                            IngestionErrorRow(
                                nombre_archivo,
                                idx,
                                d_id,
                                "Fecha de atención anterior a fecha de nacimiento",
                            )
                        )
                        continue

                # Validar campos clínicos de la atención si viene fecha_atencion
                atencion_preparada: Optional[Tuple[Any, ...]] = None
                if f_at is not None:
                    edad_at = calcular_edad(f_nac, f_at)
                    col_est_at = mapeo.get("estado_atencion")
                    estado_at = (
                        _normalizar_catalogo(
                            row.get(col_est_at), ATTENDANCE_STATES, alias_estado_at
                        )
                        if col_est_at and col_est_at in df_raw.columns
                        else "Aceptado"
                    )
                    if estado_at is None:
                        reporte.filas_con_error += 1
                        reporte.errores.append(
                            IngestionErrorRow(
                                nombre_archivo,
                                idx,
                                d_id,
                                "Estado de atención inválido (use Aceptado o Rechazado)",
                            )
                        )
                        continue

                    if estado_at == "Aceptado" and (
                        edad_at < MIN_DONATION_AGE or edad_at > MAX_DONATION_AGE
                    ):
                        reporte.filas_con_error += 1
                        reporte.errores.append(
                            IngestionErrorRow(
                                nombre_archivo,
                                idx,
                                d_id,
                                f"Atención aceptada fuera de rango etario clínico ({edad_at} años)",
                            )
                        )
                        continue

                    if estado_at == "Aceptado":
                        tipo_rech = "Ninguno"
                        motivo_rech: Optional[str] = None
                        dias_dif: Optional[int] = 0
                        col_td = mapeo.get("tipo_donacion")
                        tipo_don = (
                            _normalizar_catalogo(
                                row.get(col_td), DONATION_TYPES, alias_tipo_don
                            )
                            if col_td and col_td in df_raw.columns
                            else "Reposición"
                        )
                        if tipo_don not in ("Altruista", "Reposición"):
                            tipo_don = "Reposición"
                    else:
                        col_tr = mapeo.get("tipo_rechazo")
                        tipo_rech = (
                            _normalizar_catalogo(
                                row.get(col_tr), REJECTION_TYPES, alias_tipo_rech
                            )
                            if col_tr and col_tr in df_raw.columns
                            else "Temporal"
                        ) or "Temporal"
                        if tipo_rech == "Ninguno":
                            tipo_rech = "Temporal"
                        col_mr = mapeo.get("motivo_rechazo")
                        motivo_txt = (
                            _limpiar_texto(row.get(col_mr))
                            if col_mr and col_mr in df_raw.columns
                            else ""
                        )
                        motivo_rech = motivo_txt or "Diferimiento informado en e-Delphyn"
                        if tipo_rech == "Definitivo":
                            dias_dif = None
                        else:
                            col_dd = mapeo.get("dias_diferimiento")
                            dd_txt = (
                                _limpiar_texto(row.get(col_dd))
                                if col_dd and col_dd in df_raw.columns
                                else ""
                            )
                            if dd_txt:
                                try:
                                    dias_dif = max(1, int(float(dd_txt)))
                                except ValueError:
                                    reporte.filas_con_error += 1
                                    reporte.errores.append(
                                        IngestionErrorRow(
                                            nombre_archivo,
                                            idx,
                                            d_id,
                                            f"Días de diferimiento inválidos: '{dd_txt}'",
                                        )
                                    )
                                    continue
                            else:
                                dias_dif = 30
                        tipo_don = "No_Aplica"

                    col_at_id = mapeo.get("atencion_id")
                    at_id_csv = (
                        _limpiar_texto(row.get(col_at_id))
                        if col_at_id and col_at_id in df_raw.columns
                        else ""
                    )

                    atencion_preparada = (
                        at_id_csv,
                        d_id,
                        f_at,
                        edad_at,
                        estado_at,
                        tipo_rech,
                        motivo_rech,
                        dias_dif,
                        tipo_don,
                    )

                # --- 1) Upsert deduplicado en tabla `donantes` ---
                if d_id not in donantes_existentes:
                    conn.execute(
                        """
                        INSERT INTO donantes (
                            donante_id, telefono, sexo_biologico, genero, fecha_nacimiento,
                            grupo_sanguineo, nivel_estudio, estado_elegibilidad_actual,
                            fecha_fin_diferimiento, preferencia_no_llamar
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            d_id,
                            telefono,
                            sexo_bio,
                            genero,
                            f_nac.isoformat(),
                            grupo,
                            nivel_edu,
                            estado_el,
                            None,
                            int(pref_no_llamar),
                        ),
                    )
                    donantes_existentes[d_id] = (telefono, f_nac, int(pref_no_llamar))
                    donantes_afectados.add(d_id)
                    reporte.donantes_nuevos += 1
                else:
                    tel_prev, _, no_llamar_prev = donantes_existentes[d_id]
                    nuevo_no_llamar = 1 if (no_llamar_prev == 1 or pref_no_llamar) else 0
                    if telefono != tel_prev or nuevo_no_llamar != no_llamar_prev:
                        conn.execute(
                            """
                            UPDATE donantes
                            SET telefono = ?, preferencia_no_llamar = ?
                            WHERE donante_id = ?
                            """,
                            (telefono, nuevo_no_llamar, d_id),
                        )
                        donantes_existentes[d_id] = (telefono, f_nac, nuevo_no_llamar)
                        reporte.donantes_actualizados += 1
                    elif d_id not in donantes_contados_duplicado:
                        reporte.donantes_omitidos_duplicado += 1
                        donantes_contados_duplicado.add(d_id)

                # --- 2) Inserción deduplicada en tabla `atenciones` ---
                if atencion_preparada is not None:
                    (
                        at_id_csv,
                        d_id_at,
                        f_at_val,
                        edad_at_val,
                        estado_at_val,
                        tipo_rech_val,
                        motivo_rech_val,
                        dias_dif_val,
                        tipo_don_val,
                    ) = atencion_preparada
                    f_at_iso = f_at_val.isoformat()
                    clave_natural = (d_id_at, f_at_iso)

                    es_duplicada = (
                        (bool(at_id_csv) and at_id_csv in atencion_ids_existentes)
                        or (clave_natural in claves_atencion_existentes)
                    )
                    if es_duplicada:
                        reporte.atenciones_omitidas_duplicado += 1
                    else:
                        if at_id_csv:
                            nuevo_at_id = at_id_csv
                        else:
                            seq_atencion += 1
                            nuevo_at_id = f"ATE-{seq_atencion:06d}"
                            while nuevo_at_id in atencion_ids_existentes:
                                seq_atencion += 1
                                nuevo_at_id = f"ATE-{seq_atencion:06d}"

                        conn.execute(
                            """
                            INSERT INTO atenciones (
                                atencion_id, donante_id, fecha_atencion, edad_en_atencion,
                                es_nuevo, estado_atencion, tipo_rechazo, motivo_rechazo,
                                dias_diferimiento, tipo_donacion
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                nuevo_at_id,
                                d_id_at,
                                f_at_iso,
                                edad_at_val,
                                0,  # Recalculado inmediatamente abajo
                                estado_at_val,
                                tipo_rech_val,
                                motivo_rech_val,
                                dias_dif_val,
                                tipo_don_val,
                            ),
                        )
                        atencion_ids_existentes.add(nuevo_at_id)
                        claves_atencion_existentes.add(clave_natural)
                        donantes_afectados.add(d_id_at)
                        reporte.atenciones_nuevas += 1
                        if max_fecha_atencion is None or f_at_val > max_fecha_atencion:
                            max_fecha_atencion = f_at_val

        # Recalcular estado clínico y bandera es_nuevo para todos los donantes afectados
        fecha_ref = fecha_referencia_estado or max(
            DEFAULT_CUTOFF_DATE, max_fecha_atencion or DEFAULT_CUTOFF_DATE
        )
        _recalcular_estado_y_es_nuevo(conn, donantes_afectados, fecha_ref)
        conn.commit()

        reporte.total_donantes_bd = int(
            conn.execute("SELECT COUNT(*) FROM donantes").fetchone()[0]
        )
        reporte.total_atenciones_bd = int(
            conn.execute("SELECT COUNT(*) FROM atenciones").fetchone()[0]
        )

    if actualizar_respaldos and (reporte.donantes_nuevos > 0 or reporte.atenciones_nuevas > 0):
        donantes_full = load_table_from_sqlite("donantes", db_path=db_path)
        atenciones_full = load_table_from_sqlite("atenciones", db_path=db_path)
        llamadas_full = load_table_from_sqlite("gestion_llamadas", db_path=db_path)
        save_dataset_to_files(
            donantes_df=donantes_full,
            atenciones_df=atenciones_full,
            llamadas_df=llamadas_full,
            output_dir=raw_output_dir,
        )

    return reporte


def ingestar_csvs_desde_rutas(
    rutas: Sequence[Union[Path, str]],
    mapeo_columnas: Optional[Dict[str, Optional[str]]] = None,
    db_path: Path = DB_PATH,
    actualizar_respaldos: bool = False,
    raw_output_dir: Path = RAW_DATA_DIR,
    fecha_referencia_estado: Optional[date] = None,
) -> IngestionReport:
    """Lee uno o más archivos CSV desde rutas locales y los ingesta incrementalmente."""
    fuentes: List[Tuple[str, pd.DataFrame]] = []
    for ruta in rutas:
        p = Path(ruta)
        if not p.exists():
            raise FileNotFoundError(f"No se encontró el archivo CSV: '{p}'.")
        if p.is_dir():
            for csv_file in sorted(p.glob("*.csv")):
                fuentes.append((csv_file.name, leer_csv_flexible(csv_file)))
        else:
            fuentes.append((p.name, leer_csv_flexible(p)))

    return ingestar_dataframes_incrementales(
        fuentes=fuentes,
        mapeo_columnas=mapeo_columnas,
        db_path=db_path,
        actualizar_respaldos=actualizar_respaldos,
        raw_output_dir=raw_output_dir,
        fecha_referencia_estado=fecha_referencia_estado,
    )


@dataclass(frozen=True)
class MonthlySimulationResult:
    """Resultado estructurado del Simulador de Cierre Mensual."""

    mes_etiqueta: str
    fecha_inicio_mes: date
    fecha_fin_mes: date
    donantes_nuevos_en_lote: int
    retornos_existentes_en_lote: int
    reporte_ingesta: IngestionReport
    lote_df: pd.DataFrame


def generar_csv_mensual_prueba(
    db_path: Path = DB_PATH,
    n_atenciones_objetivo: Optional[int] = None,
    seed: Optional[int] = None,
) -> Tuple[str, bytes, date, date, int]:
    """Genera un archivo CSV sintético de cierre mensual SIN modificar la base SQLite.

    Pensado para probar manualmente la carga de archivo CSV desde la interfaz.

    Returns:
        Tupla `(nombre_archivo, csv_bytes, fecha_inicio_mes, fecha_fin_mes, total_filas)`.
    """
    from src.data_generator import generar_lote_mensual_sintetico

    donantes_df = load_table_from_sqlite("donantes", db_path=db_path)
    atenciones_df = load_table_from_sqlite("atenciones", db_path=db_path)

    lote_df, f_ini, f_fin, resumen = generar_lote_mensual_sintetico(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        n_atenciones_objetivo=n_atenciones_objetivo,
        seed=seed,
    )
    mes_tag = f"{f_ini.year:04d}_{f_ini.month:02d}"
    nombre = f"edelphyn_simulado_{mes_tag}.csv"
    csv_bytes = lote_df.to_csv(index=False, sep=";").encode("utf-8-sig")
    return nombre, csv_bytes, f_ini, f_fin, resumen["total_lote"]


def simular_cierre_mensual(
    db_path: Path = DB_PATH,
    n_atenciones_objetivo: Optional[int] = None,
    actualizar_respaldos: bool = True,
    raw_output_dir: Path = RAW_DATA_DIR,
    seed: Optional[int] = None,
) -> MonthlySimulationResult:
    """Simula el cierre del mes calendario siguiente y lo anexa vía ingesta incremental.

    Toma la fecha máxima actual en `atenciones`, genera un lote realista (~800–900
    atenciones) respetando intervalos de 90/120 días y límite etario de 70 años, y lo
    ingesta con `ingestar_dataframes_incrementales` para preservar deduplicación,
    actualización de estados clínicos y sincronización de respaldos.
    """
    from src.data_generator import generar_lote_mensual_sintetico

    donantes_df = load_table_from_sqlite("donantes", db_path=db_path)
    atenciones_df = load_table_from_sqlite("atenciones", db_path=db_path)

    lote_df, f_ini, f_fin, resumen = generar_lote_mensual_sintetico(
        donantes_df=donantes_df,
        atenciones_df=atenciones_df,
        n_atenciones_objetivo=n_atenciones_objetivo,
        seed=seed,
    )
    mes_etiqueta = f"{f_ini.year:04d}-{f_ini.month:02d}"
    nombre_lote = f"cierre_mensual_{mes_etiqueta}.csv"

    reporte = ingestar_dataframes_incrementales(
        fuentes=[(nombre_lote, lote_df)],
        mapeo_columnas=None,  # Autodetección estándar de esquema e-Delphyn
        db_path=db_path,
        actualizar_respaldos=actualizar_respaldos,
        raw_output_dir=raw_output_dir,
        fecha_referencia_estado=f_fin,
    )

    return MonthlySimulationResult(
        mes_etiqueta=mes_etiqueta,
        fecha_inicio_mes=f_ini,
        fecha_fin_mes=f_fin,
        donantes_nuevos_en_lote=resumen["donantes_nuevos_lote"],
        retornos_existentes_en_lote=resumen["retornos_existentes_lote"],
        reporte_ingesta=reporte,
        lote_df=lote_df,
    )
