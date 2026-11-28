"""Prepara el dataset tabular (anónimo) para la red neuronal MLP del proyecto final.

Lee data/siapa_2018_2026.db EN MODO SOLO LECTURA y construye, a partir de los
datos ya validados (es_relevante = 1), un dataset tabular SIN texto crudo, sin
URLs, sin nombres propios ni datos personales.

Variables de entrada:
  - Temporales: anio, mes, sin_mes, cos_mes, es_estiaje.
  - Espaciales (one-hot de municipio): mun_guadalajara, mun_zapopan,
    mun_tlaquepaque, mun_tonala, mun_tlajomulco, mun_otros; es_zona_critica.
  - Histórica: reportes_previos_municipio (conteo acumulado PREVIO al evento).
  - Institucionales SIAPA: menc_potabilizacion_anio, menc_calidad_normativa_anio,
    indice_modificacion_presupuestal.

Variable objetivo (binaria):
  alerta_calidad = 1  (mala calidad físico-química: agua_turbia, sedimentos, olor_cloro)
  alerta_calidad = 0  (falla operativa estándar: tandeo, fuga, desabasto / quejas)

Salidas (en datos/):
  - dataset_siapa_entrenamiento.csv  (85 % estratificado, para entrenar/validar)
  - dataset_siapa_prueba_no_vistos.csv (15 % estratificado, datos nunca vistos)
  - dataset_siapa_completo.csv       (100 %)

Ejecutar:  python3 preparar_dataset_mlp.py
"""

import json
import math
import sqlite3
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DB = Path.home() / "siapa" / "data" / "siapa_2018_2026.db"
OUT = Path(__file__).resolve().parent / "datos"

RANDOM_STATE = 42

# Colonias recurrentes con problemas de calidad (zona crítica)
COLONIAS_CRITICAS = {"miravalle", "las pintas"}

# Municipios del AMG para one-hot (en orden de prioridad)
AMG = ["Guadalajara", "Zapopan", "Tlaquepaque", "Tonalá", "Tlajomulco"]
AMG_SLUG = {"guadalajara": "mun_guadalajara", "zapopan": "mun_zapopan",
            "tlaquepaque": "mun_tlaquepaque", "tonala": "mun_tonala", "tlajomulco": "mun_tlajomulco"}


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def municipio_primario(lista_json: str) -> str:
    """Devuelve el municipio AMG principal o 'otros'."""
    if not lista_json:
        return "otros"
    try:
        lista = json.loads(lista_json)
    except (json.JSONDecodeError, TypeError):
        return "otros"
    norm = {strip_accents(m).lower() for m in lista}
    for nombre in AMG:
        slug = strip_accents(nombre).lower()
        if slug in norm:
            return slug
    # "Tlajomulco de Zúñiga" ya cae en 'tlajomulco' vía la lista AMG (normalizado)
    return "otros"


def es_zona_critica(lista_json: str) -> int:
    if not lista_json:
        return 0
    try:
        colonias = json.loads(lista_json)
    except (json.JSONDecodeError, TypeError):
        return 0
    norm = {strip_accents(c).lower() for c in colonias}
    return 1 if (norm & COLONIAS_CRITICAS) else 0


def load_institucional(conn):
    """menciones por año+subcategoría y presupuesto (TOTAL EGRESOS) por año."""
    menc = conn.execute("""
        SELECT anio,
               SUM(CASE WHEN subcategoria_tecnica LIKE '%potabilizacion%' THEN 1 ELSE 0 END) potab,
               SUM(CASE WHEN subcategoria_tecnica LIKE '%calidad_normativa%' THEN 1 ELSE 0 END) calnorm
        FROM menciones_calidad_agua WHERE es_relevante = 1
        GROUP BY anio
    """).fetchall()
    menc_potab = {anio: potab or 0 for anio, potab, _ in menc}
    menc_cal = {anio: cal or 0 for anio, _, cal in menc}

    budget = {}
    for anio, idf, idl in conn.execute("""
        SELECT anio, MIN(id), MAX(id) FROM partidas_presupuestales
        WHERE concepto IN ('TOTAL EGRESOS','PRESUPUESTO TOTAL') GROUP BY anio
    """).fetchall():
        f = conn.execute("SELECT monto_aprobado FROM partidas_presupuestales WHERE id=?", (idf,)).fetchone()
        l = conn.execute("SELECT monto_aprobado, monto_modificado FROM partidas_presupuestales WHERE id=?", (idl,)).fetchone()
        aprobado = f[0]
        modificado = l[1] if l[1] is not None else l[0]
        idx = (modificado / aprobado) if (aprobado not in (None, 0) and modificado is not None) else 1.0
        budget[anio] = round(idx, 4)
    return menc_potab, menc_cal, budget


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    uri = f"file:{DB}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)

    try:
        menc_potab, menc_cal, budget = load_institucional(conn)
        df = pd.read_sql_query(
            "SELECT fecha_publicacion, anio, municipios_mencionados, colonias_detectadas, "
            "categoria_problema FROM reportes_hemerograficos_agua WHERE es_relevante = 1",
            conn,
        )
    finally:
        conn.close()

    # --- target ---
    def es_calidad(cat):
        cat = cat or ""
        return 1 if ("agua_turbia" in cat or "sedimentos" in cat or "olor_cloro" in cat) else 0

    df["alerta_calidad"] = df.categoria_problema.map(es_calidad)

    # --- temporales ---
    df["fecha_publicacion"] = pd.to_datetime(df.fecha_publicacion, errors="coerce")
    df = df.dropna(subset=["fecha_publicacion"]).reset_index(drop=True)
    df["mes"] = df.fecha_publicacion.dt.month.astype(int)
    df["sin_mes"] = [round(math.sin(2 * math.pi * m / 12), 6) for m in df.mes]
    df["cos_mes"] = [round(math.cos(2 * math.pi * m / 12), 6) for m in df.mes]
    df["es_estiaje"] = df.mes.map(lambda m: 1 if 2 <= m <= 5 else 0)

    # --- espaciales ---
    df["mun_primario"] = df.municipios_mencionados.map(municipio_primario)
    for slug, col in AMG_SLUG.items():
        df[col] = (df.mun_primario == slug).astype(int)
    df["mun_otros"] = (df.mun_primario == "otros").astype(int)
    df["es_zona_critica"] = df.colonias_detectadas.map(es_zona_critica)

    # --- histórica (conteo acumulado PREVIO por municipio, sin leakage) ---
    df = df.sort_values(["fecha_publicacion", "anio"]).reset_index(drop=True)
    df["reportes_previos_municipio"] = df.groupby("mun_primario").cumcount()

    # --- institucionales ---
    df["menc_potabilizacion_anio"] = df.anio.map(menc_potab).fillna(0).astype(int)
    df["menc_calidad_normativa_anio"] = df.anio.map(menc_cal).fillna(0).astype(int)
    df["indice_modificacion_presupuestal"] = df.anio.map(budget).fillna(1.0)

    columnas = [
        "anio", "mes", "sin_mes", "cos_mes", "es_estiaje",
        "mun_guadalajara", "mun_zapopan", "mun_tlaquepaque", "mun_tonala", "mun_tlajomulco", "mun_otros",
        "es_zona_critica", "reportes_previos_municipio",
        "menc_potabilizacion_anio", "menc_calidad_normativa_anio", "indice_modificacion_presupuestal",
        "alerta_calidad",
    ]
    df = df[columnas]

    # --- división estratificada ---
    X = df.drop(columns=["alerta_calidad"])
    y = df["alerta_calidad"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE
    )
    train = pd.concat([X_tr, y_tr], axis=1)
    test = pd.concat([X_te, y_te], axis=1)

    train.to_csv(OUT / "dataset_siapa_entrenamiento.csv", index=False)
    test.to_csv(OUT / "dataset_siapa_prueba_no_vistos.csv", index=False)
    df.to_csv(OUT / "dataset_siapa_completo.csv", index=False)

    # --- auditoría ---
    print("=" * 70)
    print("DATASET PREPARADO PARA LA RED NEURONAL MLP")
    print("=" * 70)
    print(f"  Registros totales: {len(df)}")
    print(f"  Entrenamiento (85%): {len(train)}  |  Prueba no vistos (15%): {len(test)}")
    print(f"\n  Conteo de clases (alerta_calidad):")
    print(f"    1 = Alerta de calidad: {(y == 1).sum()}")
    print(f"    0 = Operativa:         {(y == 0).sum()}")
    print(f"\n  NaN por columna (debe ser todo 0):")
    print(f"    {df.isna().sum().to_dict()}")
    print(f"\n  Tipos de dato (deben ser numéricos):")
    print(f"    {dict(df.dtypes.astype(str))}")
    print(f"\n  Primeras 5 filas:")
    print(df.head().to_string())
    print(f"\n  Archivos escritos en: {OUT}")


if __name__ == "__main__":
    main()
