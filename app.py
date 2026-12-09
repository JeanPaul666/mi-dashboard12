"""Analítica descriptiva y diagnóstica de ventas del POS Rústica."""

import logging
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st

from rustica_data import SCOPE, Store, calendar_data, correlation, dates_label, fingerprint, summary


st.set_page_config(page_title="Ventas del POS Rústica", layout="wide", initial_sidebar_state="expanded")
LOG = logging.getLogger(__name__)
PARQUET = Path(os.environ.get("RUSTICA_PARQUET", Path(__file__).with_name("dataset_pos_silver.parquet")))
ACCESSIBILITY_VIEW = "Accesibilidad · Antes y después"
VIEWS = (
    "Resumen", "Ticket", "Mix de carta", "Anulaciones", "Ingresos",
    "Tragos y piqueos", "Inferencia", ACCESSIBILITY_VIEW,
)
PALETTES = {
    "Normal": ("#710E27", "#175273"),
    "Protanopia": ("#3F3A18", "#335276"),
    "Deuteranopia": ("#55471D", "#284773"),
    "Escala de grises": ("#242424", "#585858"),
    "Alto contraste": ("#111111", "#4A4A4A"),
}
INK = "#172C29"
PAPER = "#FFFFFF"
SECONDARY = "#F1F6F3"
MUTED = "#39554F"
WINE = PALETTES["Normal"][0]
ORIGINAL_WINE = "#7A0019"
ORIGINAL_GOLD = "#C8A24A"
ORIGINAL_GRAY = "#9AA3AF"
CONTRAST_REVISION_DATE = "8 de diciembre de 2026"
ORIGINAL_CONTRAST_PAIRS = (
    ("Títulos granate sobre blanco", ORIGINAL_WINE, PAPER, 7),
    ("Serie dorada sobre blanco", ORIGINAL_GOLD, PAPER, 3),
    ("Barras grises de meses parciales sobre blanco", ORIGINAL_GRAY, PAPER, 3),
)
CONTRAST_PAIRS = (
    ("Texto sobre blanco", INK, PAPER, 7),
    ("Texto sobre panel", INK, SECONDARY, 7),
    ("Texto secundario sobre panel", MUTED, SECONDARY, 7),
    ("Texto blanco sobre granate", PAPER, WINE, 7),
    ("Marcadores y bordes sobre panel", "#55716B", SECONDARY, 3),
)


@st.cache_resource(max_entries=1, show_spinner="Preparando los agregados de ventas…")
def database(revision):
    return Store(revision)


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def overview(revision, selection):
    return summary(database(revision), selection)


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def association(revision, selection, detailed=False):
    return correlation(database(revision), selection, detailed)


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def query(revision, selection, sql, trailing=()):
    return database(revision).query(sql, selection, trailing)


def num(value, decimals=2):
    if value is None or not np.isfinite(value):
        return "Sin dato"
    return f"{value:,.{decimals}f}".replace(",", "\u202f").replace(".", ",")


def percent(value, decimals=1):
    return f"{num(value, decimals)} %" if np.isfinite(value) else "Sin dato"


def table(frame, label, *, index=False):
    st.dataframe(frame, hide_index=not index, width="stretch", alt=label, placeholder="Sin dato")


def figure(fig, description, *, height=360):
    fig.update_layout(
        template="plotly_white", height=height, paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        font=dict(color=INK, family="Arial, sans-serif", size=15),
        hoverlabel=dict(bgcolor=PAPER, font_color=INK, bordercolor=MUTED),
        margin=dict(l=14, r=25, t=45, b=42), legend=dict(orientation="h", y=-0.22),
        separators=", ",
    )
    fig.update_xaxes(automargin=True, gridcolor="#D8E3DE", linecolor="#55716B")
    fig.update_yaxes(automargin=True, gridcolor="#D8E3DE", linecolor="#55716B")
    st.plotly_chart(fig, width="stretch", theme=None, alt=description,
                    config={"displayModeBar": False, "scrollZoom": False})
    st.markdown(description)


def bars(frame, category, metric, description, colors, *, horizontal=True):
    values = frame[metric].tolist()
    labels = frame[category].tolist()
    height = min(600, max(310, 48 * len(frame) + 90))
    trace = go.Bar(
        x=values if horizontal else labels, y=labels if horizontal else values,
        orientation="h" if horizontal else "v", marker_color=colors[0],
        marker_line=dict(color="#111111", width=1),
        text=[num(v) for v in values], textposition="outside", cliponaxis=False,
    )
    fig = go.Figure(trace)
    if horizontal:
        fig.update_xaxes(title=metric, rangemode="tozero")
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(margin=dict(r=50))
    else:
        fig.update_yaxes(title=metric, rangemode="tozero")
    figure(fig, description, height=height)


def metric_row(items):
    with st.container(horizontal=True, gap="medium", horizontal_alignment="distribute"):
        for title, value, note in items:
            st.metric(title, value, help=note, border=True, width=225)


def group_ci(n, mean, sd, level):
    if n < 2 or not np.isfinite(sd):
        return np.nan, np.nan
    gap = stats.t.ppf((1 + level) / 2, n - 1) * sd / np.sqrt(n)
    return mean - gap, mean + gap


def p_label(value):
    if not np.isfinite(value):
        return "p no calculable"
    return "p < 0,0001" if value < 0.0001 else f"p = {num(value, 4)}"


def contrast_ratio(foreground, background):
    def luminance(color):
        srgb = np.array([int(color[i:i+2], 16) for i in (1, 3, 5)]) / 255
        linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        return float(linear @ [0.2126, 0.7152, 0.0722])

    a, b = sorted((luminance(foreground), luminance(background)))
    return (b + 0.05) / (a + 0.05)


def contrast_table(pairs, label):
    rows = []
    for name, foreground, background, threshold in pairs:
        ratio = contrast_ratio(foreground, background)
        rows.append({
            "Uso": name, "Frente": foreground, "Fondo": background,
            "Relación": f"{num(ratio)}:1", "Mínimo": f"{threshold}:1",
            "Criterio": "AAA · texto normal" if threshold == 7 else "AA · no textual",
            "Resultado": "Cumple" if ratio >= threshold else "No cumple",
            "WebAIM": f"https://webaim.org/resources/contrastchecker/?fcolor={foreground[1:]}&bcolor={background[1:]}",
        })
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, alt=label,
        column_config={"WebAIM": st.column_config.LinkColumn("WebAIM", display_text="Ver prueba")},
    )


def accessibility():
    st.header("Accesibilidad · Antes y después")
    st.markdown(f"**Corrección aplicada el {CONTRAST_REVISION_DATE}.**")
    text_pairs = [pair for pair in CONTRAST_PAIRS if pair[3] == 7]
    passing = sum(contrast_ratio(foreground, background) >= threshold
                  for _, foreground, background, threshold in text_pairs)
    metric_row((("Contraste AAA de texto", f"{passing} de {len(text_pairs)} pares",
                 "WCAG 1.4.6 exige 7:1 para texto de tamaño normal."),))

    st.subheader("El mismo gráfico con las dos paletas")
    groups = ["Fin de semana", "Lunes a viernes"]
    values = [9.19, 9.93]
    comparison = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("Antes", "Después"))
    comparison.add_bar(x=groups, y=values, marker_color=[ORIGINAL_WINE, ORIGINAL_GOLD],
                       showlegend=False, row=1, col=1)
    comparison.add_bar(x=groups, y=values, marker_color=WINE, marker_line=dict(color=INK, width=1),
                       text=[num(value) for value in values], textfont_color=INK, textposition="outside",
                       showlegend=False, row=1, col=2)
    comparison.update_yaxes(range=[0, 12.5])
    comparison.update_yaxes(title_text="Ticket medio", row=1, col=1)
    figure(comparison,
           "Ejemplo reconstruido con los colores originales. Fin de semana: 9,19. Lunes a viernes: 9,93. "
           "La versión corregida muestra las cifras sobre las barras.", height=325)

    st.subheader("Antes · Qué fallaba")
    st.markdown(
        f"El dorado {ORIGINAL_GOLD} se usaba en series y el gris {ORIGINAL_GRAY} en meses parciales. "
        "Sobre blanco, ambos quedaban por debajo de 3:1 para elementos gráficos. "
        "El granate original sí superaba 7:1 como texto sobre blanco."
    )
    contrast_table(ORIGINAL_CONTRAST_PAIRS, "Auditoría de los colores del dashboard original")

    st.subheader("Después · Qué cambió")
    st.markdown(
        "Oscurecí el texto principal y secundario. En los gráficos, el mes de cobertura insuficiente "
        "lleva un patrón diagonal y una etiqueta. Las tablas y descripciones permiten leer los resultados sin depender del color."
    )
    contrast_table(CONTRAST_PAIRS, "Auditoría de contraste después de la corrección")
    st.markdown(
        "La verificación AAA corresponde al contraste de los pares de texto indicados. "
        "Para bordes y elementos gráficos, el criterio mostrado es AA de contraste no textual, con mínimo de 3:1."
    )


def open_accessibility():
    st.session_state.vista = ACCESSIBILITY_VIEW


def executive(totals, operation, by_category, monthly, assoc, colors, audience, threshold):
    top = by_category.head(3)
    total_income = by_category.sum()
    concentration = top.sum() / total_income * 100 if total_income > 0 else np.nan
    rate = 100 * operation.anulaciones.sum() / operation.lineas.sum() if operation.lineas.sum() else np.nan
    brecha = 100 * (totals["fin_semana"] / totals["semana"] - 1) if totals["semana"] > 0 else np.nan
    variation = monthly.dropna(subset=["variacion"])
    last = None if variation.empty else variation.iloc[-1]

    st.header("Resumen de la selección")
    metric_row((
        ("Ticket mediano", num(totals["mediana"]), "Precuentas con ticket positivo. Unidad monetaria del POS."),
        ("Ingreso Top 3", percent(concentration), "Participación del ingreso neto de las tres categorías líderes."),
        ("Líneas anuladas", percent(rate, 2), "Líneas con cantidad negativa sobre el total de líneas."),
    ))
    metric_row((
        ("Variación de ingresos", percent(last.variacion) if last is not None else "Sin dato",
         "Último par de meses consecutivos comparables."),
        ("Tragos y piqueos · ρ", num(assoc["rho"], 3), "Spearman de cantidades por precuenta de ticket positivo."),
        ("Brecha fin de semana", percent(brecha), "Ticket medio de sábado y domingo respecto de lunes a viernes."),
    ))
    with st.container(border=True):
        st.subheader("Decisión para la próxima revisión")
        if last is not None and last.variacion < -threshold:
            st.write(f"Los ingresos de **{last.mes:%m/%Y}** variaron **{percent(last.variacion)}** frente al mes anterior.")
            actions = {
                "Dirección": "En el siguiente comité, Dirección Comercial debe encargar la conciliación por local antes de aprobar cambios de carta o personal.",
                "Operaciones": "Antes del siguiente cierre, Operaciones debe verificar días cargados y locales activos, y separar volumen de precuentas y ticket medio.",
                "Analítica": "Antes de la próxima revisión comercial, Analítica debe reproducir la caída con locales comparables y documentar la sensibilidad a la cobertura.",
            }
        else:
            st.write("El CV del ticket es **" + percent(totals["cv"]) + "** para la selección actual.")
            actions = {
                "Dirección": "En el próximo comité, revisar el ticket típico y la dispersión por local antes de aprobar un cambio general de precios.",
                "Operaciones": "Antes del siguiente cierre, revisar comprobantes de importe extremo en el local con mayor dispersión.",
                "Analítica": "Antes de la próxima revisión, contrastar mediana, rango intercuartílico y CV con y sin los valores extremos verificados.",
            }
        st.write(actions[audience])
    if not top.empty:
        plot = top.rename("Ingreso neto").rename_axis("Categoría").reset_index()
        lead = plot.iloc[0]
        bars(plot, "Categoría", "Ingreso neto", f"{lead.Categoría} lidera el ingreso entre las categorías de la selección.", colors)
        table(plot.round(2), "Ingresos de las tres categorías líderes")


def ticket_view(revision, selection, colors):
    st.header("Ticket típico y dispersión por local")
    details = query(revision, selection, f"""
        WITH base AS (SELECT id_tienda, ticket AS v FROM precuentas WHERE {SCOPE} AND ticket > 0),
        quartiles AS (
          SELECT id_tienda, count(*) AS n, avg(v) AS media, median(v) AS mediana,
                 stddev_samp(v) AS sd, quantile_cont(v, .25) AS q1, quantile_cont(v, .75) AS q3,
                 min(v) AS minimo, max(v) AS maximo, quantile_cont(v, .90) AS p90, skewness(v) AS asimetria
          FROM base GROUP BY id_tienda
        )
        SELECT q.*, q3-q1 AS iqr, 100 * sd/nullif(media, 0) AS cv,
               count(*) FILTER (WHERE b.v < q1 - 1.5*(q3-q1) OR b.v > q3 + 1.5*(q3-q1)) AS atipicos
        FROM quartiles q JOIN base b USING (id_tienda) GROUP BY ALL ORDER BY mediana DESC
    """)
    if details.empty:
        st.info("El filtro no contiene precuentas con ticket positivo.")
        return
    top = details.iloc[0]
    highest = details.dropna(subset=["cv"]).sort_values("cv", ascending=False)
    st.write(f"**{top.id_tienda}** tiene la mediana más alta ({num(top.mediana)}). "
             "La mediana y el rango intercuartílico ayudan a comparar los importes ante valores extremos.")
    if not highest.empty:
        first = highest.iloc[0]
        st.caption(f"Mayor CV: {first.id_tienda}, {percent(first.cv, 2)}. "
                   f"Su máximo fue {num(first.maximo)}. El 35 % es un umbral exploratorio.")
    shown = details.rename(columns={"id_tienda": "Local", "mediana": "Ticket mediano"})
    bars(shown, "Local", "Ticket mediano", f"{top.id_tienda} encabeza la mediana del ticket positivo.", colors)
    table(shown.round(2), "Medianas, cuartiles, dispersión y valores atípicos por local")
    histogram = query(revision, selection, f"""
        WITH b AS (SELECT ticket FROM precuentas WHERE {SCOPE} AND ticket > 0),
        limits AS (SELECT quantile_cont(ticket, .99) AS p99 FROM b)
        SELECT CASE WHEN ticket > p99 THEN 41 ELSE least(40, floor(ticket/p99*40)::INTEGER + 1) END AS clase,
               count(*) AS precuentas, max(p99) AS p99
        FROM b CROSS JOIN limits GROUP BY 1 ORDER BY 1
    """)
    cutoff = histogram.p99.iloc[0]
    histogram["Intervalo"] = histogram.clase.map(
        lambda idx: f"> {num(cutoff)}" if idx == 41 else
        f"{num((idx-1)*cutoff/40)}–{num(idx*cutoff/40)}"
    )
    hist = go.Figure(go.Bar(x=histogram.clase, y=histogram.precuentas, marker_color=colors[0],
                           customdata=histogram.Intervalo, hovertemplate="%{customdata}: %{y} precuentas<extra></extra>"))
    hist.update_layout(xaxis_title="Intervalos hasta P99; última clase para importes por encima de P99",
                       yaxis_title="Precuentas")
    hist.update_xaxes(tickmode="array", tickvals=[1, 10, 20, 30, 40, 41],
                      ticktext=["0", num(cutoff/4, 1), num(cutoff/2, 1), num(cutoff*3/4, 1), "", f"> P99"])
    figure(hist, f"La distribución conserva las cuentas sobre P99 ({num(cutoff)}) en una clase aparte.")
    with st.expander("Datos del histograma"):
        table(histogram[["Intervalo", "precuentas"]], "Frecuencia en cada intervalo de ticket positivo")


def mix_view(categories, colors):
    st.header("Categorías que sostienen el ingreso")
    by_store = categories.groupby("id_tienda").ingreso.sum()
    ranked = categories.sort_values("ingreso", ascending=False)
    ranked = ranked.assign(puesto=ranked.groupby("id_tienda").cumcount() + 1)
    top = ranked[ranked.puesto <= 3].copy()
    top["Participación del local (%)"] = 100 * top.ingreso / top.id_tienda.map(by_store.where(by_store > 0))
    st.write("Comercial puede usar las tres categorías líderes de cada local para revisar su abastecimiento.")
    table(top.rename(columns={"id_tienda": "Local", "categoria": "Categoría", "ingreso": "Ingreso neto",
                              "puesto": "Puesto"}).round(2), "Tres categorías principales por local")
    category_total = categories.groupby("categoria").ingreso.sum().nlargest(8).rename("Ingreso neto")
    bars(category_total.rename_axis("Categoría").reset_index(), "Categoría", "Ingreso neto",
         f"{category_total.index[0]} lidera entre las categorías seleccionadas.", colors)
    with st.expander("Ingresos de todas las categorías"):
        table(ranked.drop(columns="puesto").round(2), "Ingreso por local y categoría")


def cancellation_view(operation, colors, goal):
    st.header("Líneas anuladas por local y mes")
    frame = operation.copy()
    frame["tasa"] = 100 * frame.anulaciones / frame.lineas
    frame["Estado"] = np.select(
        [frame.tasa <= goal, frame.tasa <= goal * 1.5], ["Dentro de meta", "Alerta"], default="Crítico"
    )
    frame["Mes"] = frame.mes.dt.strftime("%m/%Y")
    count_alerts = int((frame.tasa > goal).sum())
    st.write(f"**{count_alerts}** combinaciones de local y mes superan la meta de **{percent(goal)}**. "
             "Operaciones puede revisar el volumen, el motivo y los comprobantes."
             if count_alerts else f"Ningún local y mes del filtro supera la meta de {percent(goal)}.")
    rates = frame.groupby("id_tienda")[["lineas", "anulaciones"]].sum()
    rates["Tasa (%)"] = 100 * rates.anulaciones / rates.lineas
    rates = rates.sort_values("Tasa (%)", ascending=False).rename_axis("Local").reset_index()
    bars(rates, "Local", "Tasa (%)",
         f"{rates.Local.iloc[0]} tiene la mayor tasa en el filtro. El estado se indica por escrito en la tabla.", colors)
    table(frame.drop(columns="mes").sort_values("tasa", ascending=False).round(2), "Líneas, anulaciones, importes y estado por local y mes")
    st.caption("Importe anulado: valor bruto absoluto de las líneas con cantidad negativa.")


def income_view(monthly_local, monthly, colors, cutoff):
    st.header("Ingresos y cobertura mensual")
    frame = monthly.copy()
    frame["Mes"] = frame.mes.dt.strftime("%m/%Y")
    fig = go.Figure()
    for state, label, pattern, color in (
        (True, "Mes comparable", "", colors[0]), (False, "Cobertura insuficiente", "/", colors[1])
    ):
        part = frame[frame.comparable.eq(state) & frame.ingreso.notna()]
        fig.add_bar(x=part.Mes, y=part.ingreso, name=label,
                    marker=dict(color=color, pattern=dict(shape=pattern, fgcolor="#FFFFFF")))
    fig.update_layout(yaxis_title="Ingreso neto · unidad monetaria del POS", barmode="overlay")
    fig.update_xaxes(categoryorder="array", categoryarray=frame.Mes.tolist())
    fig.update_yaxes(rangemode="tozero")
    figure(fig, "Los meses excluidos de la comparación llevan un patrón diagonal y una etiqueta en la leyenda.")
    frame["Cobertura"] = np.where(frame.comparable, "Comparable", "Insuficiente")
    table(frame.drop(columns=["mes", "comparable"]).round(2), "Ingresos y variación mensual con cobertura")
    selected = monthly_local.dropna(subset=["variacion"]).loc[lambda t: t.variacion < -cutoff].sort_values("variacion")
    st.subheader("Caídas por revisar")
    if selected.empty:
        st.write(f"No se detectaron caídas superiores a {percent(cutoff)} entre meses comparables por local.")
    else:
        selected = selected.assign(Mes=selected.mes.dt.strftime("%m/%Y"))
        table(selected[["id_tienda", "Mes", "variacion", "dias", "precuentas"]].round(2),
              "Alertas de caída por local y mes")
    with st.expander("Ver cobertura por local"):
        readable = monthly_local.assign(Mes=monthly_local.mes.dt.strftime("%m/%Y"))
        table(readable.drop(columns=["mes", "ingreso_valido"]).round(2), "Días de datos y variaciones por tienda")
    st.caption("Se exige que el filtro abarque todo el mes y que el local tenga datos en al menos 90 % de sus días. "
               "La variación de cadena exige cobertura en todos los locales seleccionados y un mes anterior consecutivo con ingreso positivo.")


def association_view(revision, selection, colors, confidence):
    st.header("Tragos y piqueos por precuenta")
    result = association(revision, selection, detailed=True)
    metric_row((
        ("Spearman (ρ)", num(result["rho"], 3), "Correlación de rangos con empates."),
        ("Pearson (r)", num(result["pearson"], 3), "Asociación lineal de las cantidades."),
        ("Lift de la compra conjunta", num(result["lift"], 3), "Frecuencia condicional dividida por frecuencia base."),
    ))
    st.write(f"Piden piqueos **{percent(result['conditional'], 2)}** de las cuentas con tragos, "
             f"frente a **{percent(result['base'], 2)}** del total. "
             "Comercial puede usar esta señal para diseñar un piloto controlado y medir margen por precuenta elegible.")
    st.caption("Precuentas positivas. Las cantidades se calculan netas de anulaciones y se llevan a cero si son negativas. "
               "El consumo conjunto observado mide asociación. El piloto estimaría el efecto de ofrecer el combo.")
    p = result["profiles"].copy()
    if p.empty:
        st.info("No hay precuentas positivas para comparar perfiles.")
        return
    p[["IC inferior", "IC superior"]] = [
        group_ci(row.n, row.media, row.desviacion, confidence) for row in p.itertuples()
    ]
    fig = go.Figure(go.Bar(
        x=p.perfil, y=p.media, marker_color=colors[0], text=[num(v) for v in p.media],
        textposition="outside", cliponaxis=False,
        error_y=dict(array=p["IC superior"] - p.media, arrayminus=p.media - p["IC inferior"], color=INK),
    ))
    fig.update_yaxes(title="Ticket medio · unidad monetaria del POS", rangemode="tozero")
    best = p.iloc[-1]
    figure(fig, f"El ticket medio más alto se observa en el perfil «{best.perfil}» ({num(best.media)}).")
    table(p.drop(columns="desviacion").round(3), "Tickets e intervalos por perfil de consumo")
    table(result["local"].round(3), "Correlación de Spearman y precuentas positivas por local")
    st.caption("Se excluye comensales por anomalías de registro documentadas en el trabajo integrador.")


def inference_view(revision, selection, colors, alpha, confidence, monthly_local, daily):
    st.header("Diferencias y asociaciones estadísticas")
    groups = query(revision, selection, f"""
        SELECT isodow(dia) >= 6 AS fin_semana, count(*) AS n, avg(ticket) AS media,
               stddev_samp(ticket) AS desviacion
        FROM precuentas WHERE {SCOPE} AND ticket > 0 GROUP BY ALL
    """).set_index("fin_semana")
    groups["Grupo"] = groups.index.map({False: "Lunes a viernes", True: "Sábado y domingo"})
    if len(groups):
        groups[["IC inferior", "IC superior"]] = [
            group_ci(row.n, row.media, row.desviacion, confidence) for row in groups.itertuples()
        ]
        table(groups.reset_index(drop=True).round(4), "Medias e intervalos de confianza por tipo de día")
    if len(groups) == 2 and (groups.n >= 2).all():
        a, b = groups.loc[True], groups.loc[False]
        va, vb = a.desviacion**2 / a.n, b.desviacion**2 / b.n
        diff = a.media - b.media
        spread = np.sqrt(((a.n - 1)*a.desviacion**2 + (b.n - 1)*b.desviacion**2) / (a.n + b.n - 2))
        if va + vb > 0:
            df = (va + vb)**2 / (va**2 / (a.n - 1) + vb**2 / (b.n - 1))
            gap = stats.t.ppf((1 + confidence) / 2, df) * np.sqrt(va + vb)
            test = diff / np.sqrt(va + vb)
            p = stats.t.sf(abs(test), df) * 2
            st.write(f"Welch **t = {num(test)}**, {p_label(p)}. Tamaño de efecto **d = {num(diff/spread, 3)}**. "
                     f"Diferencia de medias {num(diff)} (IC {confidence:.0%} de {num(diff-gap)} a {num(diff+gap)}).")
            if a.media > 0 and b.media > 0:
                log_ratio = np.log(a.media / b.media)
                gap_log = stats.norm.ppf((1 + confidence) / 2) * np.sqrt(va / a.media**2 + vb / b.media**2)
                left, right = np.expm1([log_ratio - gap_log, log_ratio + gap_log]) * 100
                st.write(f"Brecha de fin de semana: **{percent(np.expm1(log_ratio)*100, 2)}** "
                         f"(IC aproximado {confidence:.0%}: {percent(left, 2)} a {percent(right, 2)}).")
                st.caption("IC relativo por método delta sobre el logaritmo de la razón. El intervalo supone independencia entre precuentas. "
                           "Para decidir cambios operativos, valida también por tienda y por fecha.")
        bars(groups, "Grupo", "media", f"El ticket medio de fin de semana fue {num(a.media)} y de lunes a viernes {num(b.media)}.", colors)
    else:
        st.info("Se necesitan por lo menos dos tickets positivos en cada grupo para el contraste de Welch.")

    st.subheader("Chi-cuadrado de independencia")
    option = st.selectbox("Cruce para evaluar", (
        "Nivel de tragos por local", "Descuento por local", "Descuento por tipo de día",
    ))
    expressions = {
        "Nivel de tragos por local": ("id_tienda", "CASE WHEN tragos = 0 THEN '0' WHEN tragos <= 2 THEN '1–2' "
                                     "WHEN tragos <= 4 THEN '3–4' ELSE '5 o más' END", "AND ticket > 0"),
        "Descuento por local": ("id_tienda", "CASE WHEN con_descuento THEN 'Con descuento' ELSE 'Sin descuento' END", ""),
        "Descuento por tipo de día": ("CASE WHEN isodow(dia) >= 6 THEN 'Sábado y domingo' ELSE 'Lunes a viernes' END",
                                      "CASE WHEN con_descuento THEN 'Con descuento' ELSE 'Sin descuento' END", ""),
    }
    row, col, extra = expressions[option]
    detail = query(revision, selection, f"""
        SELECT {row} AS grupo, {col} AS nivel, count(*) AS n
        FROM precuentas WHERE {SCOPE} {extra} GROUP BY ALL
    """)
    counts = detail.pivot(index="grupo", columns="nivel", values="n").fillna(0).astype(int)
    if option == "Nivel de tragos por local":
        counts = counts.reindex(columns=[c for c in ("0", "1–2", "3–4", "5 o más") if c in counts.columns])
    table(counts, "Frecuencias observadas para el contraste de independencia", index=True)
    if min(counts.shape) >= 2:
        test = stats.chi2_contingency(counts, correction=False)
        n = counts.to_numpy().sum()
        strength = np.sqrt(test.statistic / (n * (min(counts.shape) - 1)))
        enough = (test.expected_freq >= 5).mean()
        reliable = enough >= 0.80 and (test.expected_freq >= 1).all()
        st.write(f"**χ²({test.dof}) = {num(test.statistic)}**, {p_label(test.pvalue)}. "
                 f"V de Cramér **{num(strength, 4)}**. Total **{num(n, 0)}** precuentas.")
        st.write(f"Celdas con esperado ≥ 5: {percent(enough * 100)}. "
                 + (f"{'Se rechaza' if test.pvalue <= alpha else 'No se rechaza'} independencia con α = {num(alpha, 3)}."
                    if reliable else "Interpreta con cautela: frecuencias esperadas insuficientes."))
    else:
        st.caption("Se necesitan al menos dos filas y dos columnas con observaciones.")

    with st.expander("Contrastes complementarios", key="extra_tests", on_change="rerun") as tests:
        if tests.open:
            moment = query(revision, selection, f"""
                SELECT count(*) AS n, avg(ticket) AS media, stddev_samp(ticket) AS sd
                FROM precuentas WHERE {SCOPE} AND ticket > 0
            """).iloc[0]
            if moment.n > 1 and moment.sd > 0:
                st.subheader("Ticket frente a un objetivo")
                goal = st.number_input("Importe objetivo", min_value=0.0, value=round(moment.media * 1.05, 2), step=.1)
                alternative = st.selectbox("Hipótesis alternativa", ("Distinto", "Menor", "Mayor"))
                t = (moment.media - goal) / (moment.sd / np.sqrt(moment.n))
                left = stats.t.cdf(t, moment.n-1)
                right = stats.t.sf(t, moment.n-1)
                p = {"Distinto": 2 * min(left, right), "Menor": left, "Mayor": right}[alternative]
                st.write(f"Prueba t de una muestra: t = {num(t)}, {p_label(p)}.")
            valid_months = monthly_local.loc[monthly_local.comparable, "mes"].drop_duplicates().sort_values()
            if len(valid_months) >= 2:
                start, end = valid_months.iloc[[0, -1]]
                pair = (
                    monthly_local[monthly_local.comparable & monthly_local.mes.isin([start, end])]
                    .assign(media=lambda f: f.ingreso/f.precuentas)
                    .pivot(index="id_tienda", columns="mes", values="media").dropna()
                )
                if len(pair) >= 2 and (pair[end] - pair[start]).std() > 0:
                    paired = stats.ttest_rel(pair[end], pair[start])
                    st.write(f"Prueba t pareada entre {start:%m/%Y} y {end:%m/%Y} en {len(pair)} locales: "
                             f"t = {num(paired.statistic)}, {p_label(paired.pvalue)}.")
                    st.caption("Esta prueba complementaria usa ventas netas de todas las cuentas agrupadas por local-mes.")
            day = daily.assign(dow=daily.dia.dt.dayofweek).groupby("dow").agg(
                count=("precuentas", "sum"), dates=("dia", "nunique")
            )
            if len(day) == 7:
                expected = day.dates / day.dates.sum() * day["count"].sum()
                goodness = stats.chisquare(day["count"], expected)
                st.write(f"Bondad de ajuste de cuentas por día disponible: χ² = {num(goodness.statistic)}, "
                         f"{p_label(goodness.pvalue)}.")


st.title("Ventas del POS Rústica")
st.markdown("Pixel Data · Analítica descriptiva y diagnóstica · UNMSM")

with st.sidebar:
    st.header("Explorar")
    view = st.selectbox("Vista del tablero", VIEWS, key="vista")
    if view != ACCESSIBILITY_VIEW:
        st.button("Ver antes y después", icon=":material/contrast:", on_click=open_accessibility)
    audience = st.selectbox("Audiencia del resumen", ("Dirección", "Operaciones", "Analítica"), key="audiencia")
    mode = st.selectbox("Modo de visión de los gráficos", tuple(PALETTES), key="vision")
    colors = PALETTES[mode]

if view == ACCESSIBILITY_VIEW:
    accessibility()
    st.stop()

try:
    revision = fingerprint(PARQUET)
    db = database(revision)
    stores, first, last = db.metadata()
except FileNotFoundError:
    st.error("Coloca dataset_pos_silver.parquet junto a app.py o indica su ruta en RUSTICA_PARQUET.")
    st.stop()
except ValueError as error:
    st.error(str(error))
    st.stop()
except (OSError, duckdb.Error):
    LOG.exception("Fallo al cargar el Parquet de Rústica")
    st.error("No se pudo preparar el archivo de ventas. Revisa el Parquet y el registro del servidor.")
    st.stop()

if not stores:
    st.info("El archivo no contiene líneas con tienda, fecha y precuenta válidas.")
    st.stop()

with st.sidebar:
    with st.form("filters"):
        selected_stores = st.multiselect("Locales", stores, placeholder="Todos los locales", key="locales")
        period = st.date_input("Periodo de ventas", (first, last), min_value=first, max_value=last,
                               format="DD/MM/YYYY", key="periodo")
        st.form_submit_button("Aplicar filtros", type="primary")
    with st.expander("Parámetros de análisis"):
        cancellation_goal = st.number_input("Meta de anulación (%)", 0.1, 20.0, 2.0, 0.1)
        decline = st.slider("Umbral de caída mensual (%)", 1, 40, 10)
        alpha = st.selectbox("Nivel de significancia", (0.05, 0.01, 0.001))
        confidence = st.selectbox("Confianza del intervalo", (0.90, 0.95, 0.99), index=1)

if not isinstance(period, tuple) or len(period) != 2:
    st.info("Selecciona las fechas inicial y final. Luego aplica los filtros.")
    st.stop()

start_date, end_date = period
selected_stores = selected_stores or stores
selection = tuple(sorted(selected_stores)), start_date, end_date
try:
    totals, daily, categories, action_table = overview(revision, selection)
    if not totals["precuentas"]:
        st.info("No hay ventas para los locales y fechas elegidos.")
        st.stop()
    local_month, monthly = calendar_data(daily, selection)
    scope_label = "1 local seleccionado" if len(selected_stores) == 1 else f"{len(selected_stores)} locales seleccionados"
    st.markdown(f"{dates_label(start_date, end_date)} · {scope_label} · {num(totals['precuentas'], 0)} precuentas")
    if view == "Resumen":
        sorted_category = categories.groupby("categoria").ingreso.sum().sort_values(ascending=False)
        executive(totals, action_table, sorted_category, monthly,
                  association(revision, selection), colors, audience, decline)
        with st.expander("Fuente y preparación"):
            source, discarded = db.quality
            st.write(f"Capa Silver del POS: {num(source, 0)} líneas. "
                     f"{num(discarded, 0)} excluidas por identificador, tienda o fecha ausente.")
            st.caption("Precuenta identificada por local, fecha e identificador. Ticket neto = suma de cantidad × precio − descuento. "
                       "Importes en unidades del POS. Las comparaciones de ticket emplean precuentas positivas.")
    elif view == "Ticket":
        ticket_view(revision, selection, colors)
    elif view == "Mix de carta":
        mix_view(categories, colors)
    elif view == "Anulaciones":
        cancellation_view(action_table, colors, cancellation_goal)
    elif view == "Ingresos":
        income_view(local_month, monthly, colors, decline)
    elif view == "Tragos y piqueos":
        association_view(revision, selection, colors, confidence)
    elif view == "Inferencia":
        inference_view(revision, selection, colors, alpha, confidence, local_month, daily)
except (duckdb.Error, OSError):
    LOG.exception("Fallo al consultar los agregados de Rústica")
    st.error("La consulta no pudo completarse. Vuelve a aplicar los filtros o consulta el registro del servidor.")
