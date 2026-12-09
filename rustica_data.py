"""Aggregations for the Rústica dashboard. One bounded DuckDB engine per server."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import duckdb
import numpy as np
import pandas as pd


SCOPE = "id_tienda IN (SELECT unnest(?::VARCHAR[])) AND dia BETWEEN ? AND ?"
REQUIRED = {
    "id_precuenta", "id_tienda", "hora_precuenta", "cantidad",
    "precio_unitario", "descuento_total", "categoria_familia",
}


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as file:
        if file.read(4) != b"PAR1":
            raise ValueError("El archivo no es un Parquet válido. Verifica que Git LFS haya descargado su contenido.")
    status = path.stat()
    return str(path), status.st_size, status.st_mtime_ns


class Store:
    def __init__(self, revision):
        self.lock = Lock()
        self.temp = TemporaryDirectory(prefix="rustica-")
        self.connection = duckdb.connect(
            str(Path(self.temp.name) / "indicadores.duckdb"),
            config={
                "threads": 1,
                "memory_limit": "176MB",
                "preserve_insertion_order": False,
                "temp_directory": str(Path(self.temp.name) / "spill"),
                "max_temp_directory_size": "2GB",
            },
        )
        try:
            self._prepare(revision)
            self.available = self.connection.execute("""
                SELECT list(DISTINCT id_tienda ORDER BY id_tienda), min(dia), max(dia)
                FROM operativo
            """).fetchone()
        except Exception:
            self.close()
            raise

    def close(self):
        with self.lock:
            self.connection.close()
            self.temp.cleanup()

    def _prepare(self, revision):
        file = revision[0]
        relation = self.connection.from_parquet(file)
        names = {name.strip().lower(): name for name in relation.columns}
        missing = REQUIRED - names.keys()
        if missing:
            raise ValueError("Faltan columnas del POS: " + ", ".join(sorted(missing)))
        if len(names) != len(relation.columns):
            raise ValueError("Hay nombres de columnas duplicados tras normalizar el encabezado.")

        for key in sorted(REQUIRED):
            names[key] = '"' + names[key].replace('"', '""') + '"'
        optional = {}
        for name in ("cant_adultos", "cant_ninos", "id_cajero"):
            column = names.get(name)
            optional[name] = '"' + column.replace('"', '""') + '"' if column else "NULL"
        relation.create_view("fuente")
        self.connection.execute(f"""
            CREATE TABLE lineas AS
            SELECT
                nullif(trim(cast({names['id_precuenta']} AS VARCHAR)), '') AS id_precuenta,
                nullif(trim(cast({names['id_tienda']} AS VARCHAR)), '') AS id_tienda,
                try_cast({names['hora_precuenta']} AS TIMESTAMP) AS apertura,
                cast(apertura AS DATE) AS dia,
                coalesce(try_cast({names['cantidad']} AS INTEGER), 0) AS unidades,
                coalesce(try_cast({names['precio_unitario']} AS DOUBLE), 0) AS precio,
                coalesce(try_cast({names['descuento_total']} AS DOUBLE), 0) AS descuento,
                coalesce(nullif(upper(trim(cast({names['categoria_familia']} AS VARCHAR))), ''), 'SIN CATEGORÍA') AS categoria,
                nullif(trim(cast({optional['id_cajero']} AS VARCHAR)), '') AS cajero,
                coalesce(try_cast({optional['cant_adultos']} AS INTEGER), 0)
                    + coalesce(try_cast({optional['cant_ninos']} AS INTEGER), 0) AS comensales,
                unidades * precio AS bruto,
                bruto - descuento AS neto
            FROM fuente
        """)
        self.quality = self.connection.execute("""
            SELECT count(*), count(*) FILTER (
                WHERE id_precuenta IS NULL OR id_tienda IS NULL OR dia IS NULL
            )
            FROM lineas
        """).fetchone()
        self.connection.execute("""
            CREATE TABLE precuentas AS
            SELECT id_tienda, dia, sum(neto) AS ticket, sum(descuento) AS descuento,
                   bool_or(descuento > 0) AS con_descuento, count(*)::INTEGER AS n_lineas,
                   date_part('hour', min(apertura))::TINYINT AS hora,
                   arg_min(comensales, apertura) AS comensales,
                   greatest(0, coalesce(sum(unidades) FILTER (WHERE categoria IN
                       ('TRAGOS Y COCKTELES', 'TRAGOS Y CÓCTELES', 'TRAGOS Y COCTELES')), 0))::INTEGER AS tragos,
                   greatest(0, coalesce(sum(unidades) FILTER (WHERE categoria = 'PIQUEOS'), 0))::INTEGER AS piqueos
            FROM lineas
            WHERE id_precuenta IS NOT NULL AND id_tienda IS NOT NULL AND dia IS NOT NULL
            GROUP BY id_tienda, dia, id_precuenta
            ORDER BY dia, id_tienda
        """)
        self.connection.execute("""
            CREATE TABLE categorias AS
            SELECT id_tienda, dia, categoria, sum(neto) AS ingreso
            FROM lineas
            WHERE id_precuenta IS NOT NULL AND id_tienda IS NOT NULL AND dia IS NOT NULL
            GROUP BY ALL
            ORDER BY dia, id_tienda
        """)
        self.connection.execute("""
            CREATE TABLE cajeros AS
            WITH diario AS (
                SELECT id_tienda, dia, cajero, count(*) AS lineas,
                       count(*) FILTER (WHERE unidades < 0) AS anulaciones
                FROM lineas
                WHERE id_precuenta IS NOT NULL AND id_tienda IS NOT NULL AND dia IS NOT NULL
                GROUP BY ALL
            ), codigos AS (
                SELECT cajero, row_number() OVER (ORDER BY cajero)::INTEGER AS operador
                FROM (SELECT DISTINCT cajero FROM diario WHERE cajero IS NOT NULL AND cajero <> 'SIN_CAJERO')
            )
            SELECT id_tienda, dia, coalesce(operador, 0) AS operador, lineas, anulaciones
            FROM diario LEFT JOIN codigos USING (cajero)
        """)
        self.connection.execute("""
            CREATE TABLE operativo AS
            SELECT id_tienda, dia, count(*) AS lineas,
                   count(*) FILTER (WHERE unidades < 0) AS anulaciones,
                   coalesce(sum(abs(bruto)) FILTER (WHERE unidades < 0), 0) AS monto_anulado
            FROM lineas
            WHERE id_precuenta IS NOT NULL AND id_tienda IS NOT NULL AND dia IS NOT NULL
            GROUP BY ALL
            ORDER BY dia, id_tienda
        """)
        self.connection.execute("DROP TABLE lineas")
        self.connection.execute("DROP VIEW fuente")
        self.connection.execute("CHECKPOINT")
        if fingerprint(file) != revision:
            raise ValueError("El Parquet cambió durante la lectura. Recarga para preparar la nueva versión.")

    def metadata(self):
        return self.available

    def query(self, sql, selection, trailing=()):
        stores, start, end = selection
        params = [list(stores), start, end, *trailing]
        with self.lock:
            return self.connection.execute(sql, params).fetchdf()


def calendar_data(daily, selection):
    """Only compare adjacent months with coverage in every selected store."""
    stores, start, end = selection
    months = pd.period_range(start, end, freq="M").to_timestamp()
    covered = daily.assign(mes=daily.dia.dt.to_period("M").dt.to_timestamp())
    monthly = covered.groupby(["id_tienda", "mes"], observed=True).agg(
        ingreso=("ingreso", "sum"), precuentas=("precuentas", "sum"), dias=("dia", "nunique")
    )
    index = pd.MultiIndex.from_product([stores, months], names=["id_tienda", "mes"])
    monthly = monthly.reindex(index).reset_index()
    month_end = monthly.mes + pd.offsets.MonthEnd()
    monthly["dias"] = monthly.dias.fillna(0).astype(int)
    monthly["dias_mes"] = monthly.mes.dt.days_in_month
    monthly["comparable"] = (
        (monthly.mes >= pd.Timestamp(start))
        & (month_end <= pd.Timestamp(end))
        & (monthly.dias >= monthly.dias_mes * 0.90)
    )
    monthly["ingreso_valido"] = monthly.ingreso.where(monthly.comparable)
    previous = monthly.groupby("id_tienda", sort=False).ingreso_valido.shift()
    monthly["variacion"] = (monthly.ingreso_valido / previous.where(previous > 0) - 1) * 100
    aggregate = monthly.groupby("mes", sort=True).agg(
        ingreso=("ingreso", lambda s: s.sum(min_count=1)),
        precuentas=("precuentas", lambda s: s.sum(min_count=1)),
        locales_comparables=("comparable", "sum"),
    )
    aggregate["comparable"] = aggregate.locales_comparables.eq(len(stores))
    valid = aggregate.ingreso.where(aggregate.comparable)
    aggregate["variacion"] = (valid / valid.shift().where(valid.shift() > 0) - 1) * 100
    return monthly, aggregate.reset_index()


def summary(db, selection):
    totals = db.query(f"""
        SELECT count(*) AS precuentas, count(*) FILTER (WHERE ticket > 0) AS positivas,
               median(ticket) FILTER (WHERE ticket > 0) AS mediana,
               100 * stddev_samp(ticket) FILTER (WHERE ticket > 0)
                    / nullif(avg(ticket) FILTER (WHERE ticket > 0), 0) AS cv,
               avg(ticket) FILTER (WHERE ticket > 0 AND isodow(dia) >= 6) AS fin_semana,
               avg(ticket) FILTER (WHERE ticket > 0 AND isodow(dia) < 6) AS semana
        FROM precuentas WHERE {SCOPE}
    """, selection).iloc[0].to_dict()
    daily = db.query(f"""
        SELECT id_tienda, dia, sum(ticket) AS ingreso, count(*) AS precuentas
        FROM precuentas WHERE {SCOPE} GROUP BY ALL ORDER BY dia
    """, selection)
    categories = db.query(f"""
        SELECT id_tienda, categoria, sum(ingreso) AS ingreso
        FROM categorias WHERE {SCOPE} GROUP BY ALL
    """, selection)
    operation = db.query(f"""
        SELECT id_tienda, date_trunc('month', dia) AS mes, sum(lineas)::BIGINT AS lineas,
               sum(anulaciones)::BIGINT AS anulaciones, sum(monto_anulado) AS monto_anulado
        FROM operativo WHERE {SCOPE} GROUP BY ALL ORDER BY mes, id_tienda
    """, selection)
    return totals, daily, categories, operation


def correlation(db, selection, detailed=False):
    # Spearman assigns tied counts their average rank. A weighted frequency
    # table gives the same global coefficient without sorting every precuenta.
    joint = db.query(f"""
        SELECT tragos, piqueos, count(*) AS n
        FROM precuentas WHERE {SCOPE} AND ticket > 0 GROUP BY ALL
    """, selection)
    def weighted_r(x, y, weights):
        if not len(weights):
            return float("nan")
        x = x - np.average(x, weights=weights)
        y = y - np.average(y, weights=weights)
        denom = np.sqrt(np.dot(weights, x**2) * np.dot(weights, y**2))
        return float(np.dot(weights, x*y) / denom) if denom else float("nan")

    def coefficients(group):
        if len(group) <= 1:
            return float("nan"), float("nan")
        ranks = []
        for column in ("tragos", "piqueos"):
            counts = group.groupby(column).n.sum()
            midpoint = counts.cumsum() - (counts - 1) / 2
            ranks.append(group[column].map(midpoint).to_numpy())
        weights = group.n.to_numpy()
        return weighted_r(*ranks, weights), weighted_r(group.tragos.to_numpy(), group.piqueos.to_numpy(), weights)

    rho, pearson = coefficients(joint)
    total = int(joint.n.sum())
    with_drinks = int(joint.loc[joint.tragos > 0, "n"].sum())
    with_snacks = int(joint.loc[joint.piqueos > 0, "n"].sum())
    both = int(joint.loc[(joint.tragos > 0) & (joint.piqueos > 0), "n"].sum())
    base = with_snacks / total if total else float("nan")
    conditional = both / with_drinks if with_drinks else float("nan")
    result = dict(rho=rho, pearson=pearson, total=total, both=both, base=base,
                  conditional=conditional, lift=conditional / base if base else float("nan"))
    if detailed:
        local = db.query(f"""
            SELECT id_tienda, tragos, piqueos, count(*) AS n
            FROM precuentas WHERE {SCOPE} AND ticket > 0 GROUP BY ALL
        """, selection)
        result["local"] = pd.DataFrame(
            [(name, coefficients(group)[0], group.n.sum()) for name, group in local.groupby("id_tienda")],
            columns=["Local", "Spearman", "Precuentas"],
        )
        result["profiles"] = db.query(f"""
            SELECT CASE WHEN tragos > 0 AND piqueos > 0 THEN 'Tragos y piqueos'
                        WHEN tragos > 0 THEN 'Solo tragos'
                        WHEN piqueos > 0 THEN 'Solo piqueos'
                        ELSE 'Sin tragos ni piqueos' END AS perfil,
                   count(*) AS n, avg(ticket) AS media, stddev_samp(ticket) AS desviacion,
                   median(ticket) AS mediana
            FROM precuentas WHERE {SCOPE} AND ticket > 0 GROUP BY ALL ORDER BY media
        """, selection)
    return result


def dates_label(start: date, end: date):
    return f"{start:%d/%m/%Y} al {end:%d/%m/%Y}"
