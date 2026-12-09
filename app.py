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
TICKET_VIEW = "KPI 1 · Ticket neto mediano"
MIX_VIEW = "KPI 2 · Mix de carta y concentración"
CANCEL_VIEW = "KPI 3 · Tasa de anulación"
INCOME_VIEW = "KPI 4 · Crecimiento del ingreso"
ASSOCIATION_VIEW = "KPI 5 · Correlación"
INFERENCE_VIEW = "KPI 6 · Brecha de ticket e inferencia"
VIEWS = (
    "Resumen", TICKET_VIEW, MIX_VIEW, CANCEL_VIEW, INCOME_VIEW,
    ASSOCIATION_VIEW, INFERENCE_VIEW, ACCESSIBILITY_VIEW,
)
PALETTES = {
    "Normal": ("#710E27", "#175273"),
    "Protanopia": ("#3F3A18", "#335276"),
    "Deuteranopia": ("#55471D", "#284773"),
    "Escala de grises": ("#242424", "#585858"),
    "Alto contraste": ("#111111", "#4A4A4A"),
}
# The historical preview follows the selected mode too, while its contrast
# audit below always uses the original hex codes on a white background.
ORIGINAL_PALETTES = {
    "Normal": ("#7A0019", "#C8A24A"),
    "Protanopia": ("#343215", "#B3A13D"),
    "Deuteranopia": ("#4E4514", "#BCAB4E"),
    "Escala de grises": ("#393939", "#A8A8A8"),
    "Alto contraste": ("#7A0019", "#C8A24A"),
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
    ("Barra azul de lunes a viernes sobre blanco", PALETTES["Normal"][1], PAPER, 3),
    ("Marcadores y bordes sobre panel", "#55716B", SECONDARY, 3),
)


@st.cache_resource(max_entries=1, show_spinner="Preparando los agregados de ventas…")
def database(source_key):
    parquet_revision, _backend_revision = source_key
    return Store(parquet_revision)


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


def heatmap(frame, title, unit, colors, *, diverging=False):
    if frame.empty or not frame.notna().to_numpy().any():
        st.caption("No hay valores para mostrar en la matriz.")
        return
    palette = [[0, colors[1]], [.5, PAPER], [1, colors[0]]] if diverging else [[0, PAPER], [1, colors[0]]]
    graph = go.Figure(go.Heatmap(
        z=frame.to_numpy(), x=frame.columns.tolist(), y=frame.index.tolist(),
        colorscale=palette, zmid=0 if diverging else None, colorbar_title=unit,
        hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>",
    ))
    graph.update_layout(title=title)
    figure(graph, f"{title}. La tabla inferior expone los valores por fila y columna.", height=415)
    table(frame.round(2), title, index=True)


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


def day_type_markers(colors):
    return dict(color=list(colors), line=dict(color=INK, width=1),
                pattern=dict(shape=["", "/"], fgcolor=PAPER, solidity=.22))


def accessibility(mode):
    st.header("Accesibilidad · Antes y después")
    st.markdown(f"**Corrección aplicada el {CONTRAST_REVISION_DATE}.**")
    text_pairs = [pair for pair in CONTRAST_PAIRS if pair[3] == 7]
    passing = sum(contrast_ratio(foreground, background) >= threshold
                  for _, foreground, background, threshold in text_pairs)
    metric_row((("Contraste AAA de texto", f"{passing} de {len(text_pairs)} pares",
                 "WCAG 1.4.6 exige 7:1 para texto de tamaño normal."),))

    st.subheader("El mismo gráfico con las dos paletas")
    if mode == "Alto contraste":
        st.markdown("El panel **Antes** conserva el ejemplo original. El panel **Después** usa la paleta de alto contraste.")
    else:
        st.markdown(f"**Modo de visión:** {mode}. Las tablas de auditoría usan los colores del modo Normal.")
    groups = ["Fin de semana", "Lunes a viernes"]
    values = [9.19, 9.93]
    comparison = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("Antes", "Después"))
    comparison.add_bar(x=groups, y=values, marker_color=list(ORIGINAL_PALETTES[mode]),
                       showlegend=False, row=1, col=1)
    comparison.add_bar(x=groups, y=values, marker=day_type_markers(PALETTES[mode]),
                       text=[num(value) for value in values], textfont_color=INK, textposition="outside",
                       showlegend=False, row=1, col=2)
    comparison.update_yaxes(range=[0, 12.5])
    comparison.update_yaxes(title_text="Ticket medio", row=1, col=1)
    figure(comparison,
           "Fin de semana: 9,19, barra lisa. Lunes a viernes: 9,93, barra rayada en el panel corregido. "
           "Los dos paneles muestran el mismo ticket medio por grupo.", height=325)

    st.subheader("Antes · Qué fallaba")
    st.markdown(
        f"El dorado {ORIGINAL_GOLD} se usaba en series y el gris {ORIGINAL_GRAY} en meses parciales. "
        "Sobre blanco, ambos quedaban por debajo de 3:1 para elementos gráficos. "
        "El granate original sí superaba 7:1 como texto sobre blanco."
    )
    contrast_table(ORIGINAL_CONTRAST_PAIRS, "Auditoría de los colores del dashboard original")

    st.subheader("Después · Qué cambió")
    st.markdown(
        "En el modo Normal, la barra dorada fue reemplazada por azul oscuro (#175273), "
        "con contraste de 8,43:1 frente a blanco. Las rayas y las cifras permiten distinguir los grupos "
        "también en escala de grises. Los meses con cobertura insuficiente llevan un patrón diagonal y una etiqueta."
    )
    contrast_table(CONTRAST_PAIRS, "Auditoría de contraste después de la corrección")
    st.markdown(
        "La verificación AAA corresponde al contraste de los pares de texto indicados. "
        "Para bordes y elementos gráficos, el criterio mostrado es AA de contraste no textual, con mínimo de 3:1."
    )


def open_view(view):
    st.session_state.vista = view


def executive(totals, operation, by_category, monthly, revision, selection, colors, audience, threshold):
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
    try:
        coefficients = diners_correlation(revision, selection)
        assoc = coefficients.rho.iloc[0] if not coefficients.empty else np.nan
    except (duckdb.Error, OSError):
        LOG.exception("La correlación de comensales no está disponible para el resumen de Rústica")
        assoc = np.nan
    metric_row((
        ("Variación de ingresos", percent(last.variacion) if last is not None else "Sin dato",
         "Último par de meses consecutivos comparables."),
        ("Comensales y ticket · ρ", num(assoc, 3),
         "Spearman exploratorio del KPI 5 original. Si el cálculo no está disponible, los demás indicadores se muestran."),
        ("Brecha fin de semana", percent(brecha), "Ticket medio de sábado y domingo respecto de lunes a viernes."),
    ))
    if not np.isfinite(assoc):
        st.caption("El KPI 5 queda sin valor cuando la correlación de comensales no puede calcularse para el filtro.")
    with st.container(horizontal=True, gap="small"):
        for view, label in (
            (TICKET_VIEW, "KPI 1 · Ticket"), (MIX_VIEW, "KPI 2 · Carta"),
            (CANCEL_VIEW, "KPI 3 · Anulaciones"), (INCOME_VIEW, "KPI 4 · Ingresos"),
            (ASSOCIATION_VIEW, "KPI 5 · Correlación"), (INFERENCE_VIEW, "KPI 6 · Inferencia"),
        ):
            st.button(label, on_click=open_view, args=(view,))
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
    st.header(TICKET_VIEW)
    st.markdown("**Pregunta SMART.** ¿Qué locales superaron 35 % de dispersión en el periodo para priorizar su revisión el próximo trimestre?")
    details = query(revision, selection, f"""
        WITH data AS (SELECT id_tienda, ticket AS v FROM precuentas WHERE {SCOPE} AND ticket > 0),
        base AS (SELECT * FROM data UNION ALL SELECT 'TOTAL (selección)', v FROM data),
        quartiles AS (
          SELECT id_tienda, count(*) AS n, avg(v) AS media, median(v) AS mediana,
                 mode(round_even(v, 0)) AS moda, kurtosis(v) AS curtosis,
                 stddev_samp(v) AS sd, quantile_cont(v, .25) AS q1, quantile_cont(v, .75) AS q3,
                 min(v) AS minimo, max(v) AS maximo, quantile_cont(v, .90) AS p90, skewness(v) AS asimetria
          FROM base GROUP BY id_tienda
        ), fences AS (
          SELECT b.id_tienda,
                 count(*) FILTER (WHERE b.v < q1 - 1.5*(q3-q1) OR b.v > q3 + 1.5*(q3-q1)) AS atipicos,
                 min(b.v) FILTER (WHERE b.v >= q1 - 1.5*(q3-q1)) AS bigote_inf,
                 max(b.v) FILTER (WHERE b.v <= q3 + 1.5*(q3-q1)) AS bigote_sup
          FROM quartiles q JOIN base b USING (id_tienda) GROUP BY b.id_tienda
        )
        SELECT q.*, q3-q1 AS iqr, 100 * sd/nullif(media, 0) AS cv,
               100.0 * f.atipicos/q.n AS atipicos_pct, f.bigote_inf, f.bigote_sup
        FROM quartiles q JOIN fences f USING (id_tienda) ORDER BY mediana DESC
    """)
    if details.empty:
        st.info("El filtro no contiene precuentas con ticket positivo.")
        return
    reported = details
    global_row = details.loc[details.id_tienda.eq("TOTAL (selección)")].iloc[0]
    details = details.loc[details.id_tienda.ne("TOTAL (selección)")]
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
    table(reported.drop(columns=["bigote_inf", "bigote_sup"]).round(2), "Medianas, moda, curtosis, dispersión y valores atípicos de Tukey")
    box = go.Figure(go.Box(
        x=details.id_tienda, q1=details.q1, median=details.mediana, q3=details.q3,
        lowerfence=details.bigote_inf, upperfence=details.bigote_sup, mean=details.media,
        marker_color=colors[0], boxmean=True, showlegend=False,
    ))
    box.update_layout(title="Diagrama de caja por local", yaxis_title="Ticket neto")
    figure(box, "Cuartiles y bigotes de Tukey por tienda. Los atípicos permanecen en los estadísticos de la tabla.")
    cv = details.loc[details.cv.notna()].sort_values("cv", ascending=False).copy()
    if not cv.empty:
        cv_graph = go.Figure(go.Bar(x=cv.id_tienda, y=cv.cv, marker_color=colors[0]))
        cv_graph.add_hline(y=35, line_dash="dash", annotation_text="Umbral 35 %")
        cv_graph.update_layout(title="Coeficiente de variación por local", yaxis_title="CV (%)")
        figure(cv_graph, f"{(cv.cv > 35).sum()} de {len(cv)} locales evaluables superan el umbral de 35 %.")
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
    hist.add_scatter(x=histogram.clase[:-1] if histogram.clase.iloc[-1] == 41 else histogram.clase,
                     y=histogram.loc[histogram.clase != 41, "precuentas"], mode="lines+markers",
                     name="Polígono de frecuencias", line=dict(color=colors[1], dash="dash"), marker=dict(color=PAPER, line=dict(color=colors[1], width=2)))
    for value, name, dash in ((global_row.media, "Media", "dash"), (global_row.mediana, "Mediana", "dot")):
        if value <= cutoff:
            hist.add_vline(x=1 + 40 * value/cutoff, line_dash=dash, line_color=INK, annotation_text=name)
    hist.update_layout(xaxis_title="Intervalos hasta P99; última clase para importes por encima de P99",
                       yaxis_title="Precuentas")
    hist.update_xaxes(tickmode="array", tickvals=[1, 10, 20, 30, 40, 41],
                      ticktext=["0", num(cutoff/4, 1), num(cutoff/2, 1), num(cutoff*3/4, 1), "", f"> P99"])
    figure(hist, f"La distribución conserva las cuentas sobre P99 ({num(cutoff)}) en una clase aparte.")
    with st.expander("Datos del histograma"):
        histogram["Frecuencia relativa (%)"] = histogram.precuentas / histogram.precuentas.sum() * 100
        histogram["Acumulada (%)"] = histogram["Frecuencia relativa (%)"].cumsum()
        table(histogram[["Intervalo", "precuentas", "Frecuencia relativa (%)", "Acumulada (%)"]].round(2),
              "Frecuencia absoluta, relativa y acumulada")
        st.write(f"Límites globales de Tukey: {num(global_row.q1 - 1.5*global_row.iqr)} y "
                 f"{num(global_row.q3 + 1.5*global_row.iqr)}.")
    with st.expander("Frecuencias por cuantiles", key="cuantiles_ticket", on_change="rerun") as quantiles:
        if quantiles.open:
            q = query(revision, selection, f"""
                SELECT quantile_cont(ticket, [0.2, 0.4, 0.6, 0.8, 0.95]) AS cortes
                FROM precuentas WHERE {SCOPE} AND ticket > 0
            """).cortes.iloc[0]
            exact = band_counts(revision, selection, sorted(set(q)))
            exact["Acumulada (%)"] = exact.Porcentaje.cumsum()
            table(exact.round(2), "Frecuencias absoluta, relativa y acumulada por cuantiles")


def band_counts(revision, selection, bounds):
    edges = np.asarray(bounds, dtype=float)
    result = query(revision, selection, f"""
        WITH tickets AS (SELECT ticket FROM precuentas WHERE {SCOPE} AND ticket > 0),
        b AS (SELECT list_count(list_filter(?::DOUBLE[], lambda cutoff: cutoff <= ticket)) AS banda FROM tickets)
        SELECT banda, count(*) AS n FROM b GROUP BY ALL
    """, (edges.tolist(),))
    result = result.set_index("banda").reindex(range(len(edges) + 1), fill_value=0)
    extend = [-np.inf, *edges, np.inf]
    result["Rango"] = [f"{num(a) if np.isfinite(a) else '−∞'} a {num(b) if np.isfinite(b) else '+∞'}"
                       for a, b in zip(extend, extend[1:])]
    result["Porcentaje"] = 100 * result.n / result.n.sum() if result.n.sum() else 0
    return result[["Rango", "n", "Porcentaje"]]


def mix_view(revision, selection, categories, colors):
    st.header(MIX_VIEW)
    st.markdown("**Pregunta SMART.** ¿Qué categorías lideran cada tienda y en qué cuartil está cada local para planificar las promociones del próximo trimestre?")
    by_store = categories.groupby("id_tienda").ingreso.sum()
    ranked = categories.sort_values("ingreso", ascending=False)
    ranked = ranked.assign(puesto=ranked.groupby("id_tienda").cumcount() + 1)
    top = ranked[ranked.puesto <= 3].copy()
    top["Participación del local (%)"] = 100 * top.ingreso / top.id_tienda.map(by_store.where(by_store > 0))
    st.write("Comercial puede usar las tres categorías líderes de cada local para revisar su abastecimiento.")
    table(top.rename(columns={"id_tienda": "Local", "categoria": "Categoría", "ingreso": "Ingreso neto",
                              "puesto": "Puesto"}).round(2), "Tres categorías principales por local")
    concentration = (
        (100 * top.groupby("id_tienda").ingreso.sum() / by_store.where(by_store > 0))
        .rename("Top 3 (%)").to_frame().assign(ingreso=by_store).sort_values("ingreso", ascending=False)
    )
    if len(concentration) >= 4:
        concentration["Cuartil"] = pd.qcut(by_store.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
    table(concentration.round(2), "Concentración y cuartil de ingresos por local", index=True)
    category_total = categories.groupby("categoria").ingreso.sum().sort_values(ascending=False)
    pareto = category_total.head(15)
    graph = go.Figure(go.Bar(x=pareto.index.tolist(), y=pareto.tolist(), marker_color=colors[0], name="Ingreso"))
    if category_total.sum() > 0:
        graph.add_scatter(x=pareto.index.tolist(), y=(100 * pareto.cumsum()/category_total.sum()).tolist(),
                          yaxis="y2", mode="lines+markers", name="Porcentaje acumulado",
                          line=dict(color=colors[1], dash="dash"), marker_symbol="diamond")
        graph.update_layout(yaxis2=dict(overlaying="y", side="right", title="Acumulado (%)"))
    graph.update_layout(title="Pareto de las 15 categorías principales", yaxis_title="Ingreso neto")
    figure(graph, f"{pareto.index[0]} lidera el ingreso neto en la selección.", height=465)
    composition = categories.pivot(index="id_tienda", columns="categoria", values="ingreso").fillna(0)
    heatmap(100 * composition.div(by_store.where(by_store > 0), axis=0), "Mix de ingresos por tienda y categoría", "%", colors)
    with st.expander("Ingresos de todas las categorías"):
        table(ranked.drop(columns="puesto").round(2), "Ingreso por local y categoría")
    st.subheader("Segmentación y cruces")
    with st.expander("Segmentos por desviación estándar y rangos personalizados", key="segmentos", on_change="rerun") as detail:
        if detail.open:
            outcome = query(revision, selection, f"""
                SELECT avg(ticket) AS media, stddev_samp(ticket) AS sd
                FROM precuentas WHERE {SCOPE} AND ticket > 0
            """).iloc[0]
            if np.isfinite(outcome.sd) and outcome.sd > 0:
                table(band_counts(revision, selection, [outcome.media + i*outcome.sd for i in (-1, 0, 1, 2)]).round(2),
                      "Segmentación con cortes respecto a la media y desviación estándar")
            with st.form("rangos_ticket"):
                text = st.text_input("Límites de ticket separados por coma", "0,5,10,20,40,80")
                st.form_submit_button("Calcular rangos")
            try:
                cuts = sorted(set(float(part.strip()) for part in text.split(",") if part.strip()))
                if not cuts or len(cuts) > 30 or not np.isfinite(cuts).all():
                    raise ValueError
            except ValueError:
                st.warning("Usa entre 1 y 30 números finitos separados por comas.")
            else:
                table(band_counts(revision, selection, cuts).round(2), "Distribución por rangos elegidos")
    counts = query(revision, selection, f"""
        SELECT id_tienda, con_descuento, isodow(dia) >= 6 AS fin_semana, count(*) AS precuentas,
               sum(ticket) AS ingreso
        FROM precuentas WHERE {SCOPE} GROUP BY ALL
    """)
    cross = counts.pivot_table(index="id_tienda", columns="con_descuento", values="precuentas", aggfunc="sum", fill_value=0)
    cross = cross.reindex(columns=[False, True], fill_value=0).rename(columns={False: "Sin descuento", True: "Con descuento"})
    cross.loc["Total"] = cross.sum()
    cross["% con descuento"] = 100 * cross["Con descuento"] / cross.sum(axis=1)
    table(cross.round(2), "Tabla cruzada de descuentos por tienda", index=True)
    amounts = counts.groupby(["id_tienda", "fin_semana"], as_index=False).ingreso.sum()
    grouped = go.Figure()
    for weekend, label, color, pattern in ((False, "Lunes a viernes", colors[0], ""), (True, "Fin de semana", colors[1], "/")):
        rows = amounts[amounts.fin_semana.eq(weekend)]
        grouped.add_bar(x=rows.id_tienda, y=rows.ingreso, name=label, marker=dict(color=color, pattern_shape=pattern))
    grouped.update_layout(barmode="group", title="Ingreso neto por tienda y tipo de día")
    figure(grouped, "Las barras rayadas representan el fin de semana.")
    table(amounts.assign(Tipo=amounts.fin_semana.map({True: "Fin de semana", False: "Lunes a viernes"})).drop(columns="fin_semana").round(2),
          "Ingresos por tienda y tipo de día")


def cancellation_view(revision, selection, operation, colors, goal):
    st.header(CANCEL_VIEW)
    st.markdown("**Pregunta SMART.** ¿Qué tiendas superan la meta de anulaciones mensual y requieren una revisión operativa en el siguiente cierre?")
    with st.expander("Ficha técnica · KPI-OPE-003"):
        table(pd.DataFrame([
            ("Definición", "Líneas con cantidad negativa / total de líneas × 100"),
            ("Propósito", "Revisar anulaciones y procedimientos de operación"),
            ("Fuente y frecuencia", "Capa Silver del POS · mensual"),
            ("Responsable", "Gerencia de Operaciones"),
            ("Meta", percent(goal)),
            ("Rangos", f"Dentro de meta ≤ {percent(goal)}. Alerta hasta {percent(goal*1.5)}. Crítico al superar ese valor."),
        ], columns=["Campo", "Detalle"]), "Ficha técnica de tasa de anulación")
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
    heatmap(frame.pivot(index="id_tienda", columns="Mes", values="tasa"), "Anulaciones por tienda y mes", "% de líneas", colors)
    with st.expander("Diagnóstico por cajero", key="cajeros", on_change="rerun") as cashiers:
        if cashiers.open:
            minimum = st.number_input("Mínimo de líneas por cajero", 50, 5000, 500, 50)
            ranking = query(revision, selection, f"""
                SELECT CASE WHEN operador = 0 THEN 'SIN CAJERO' ELSE 'Operador ' || operador END AS Cajero,
                       sum(lineas)::BIGINT AS lineas, sum(anulaciones)::BIGINT AS anulaciones,
                       100.0 * sum(anulaciones) / sum(lineas) AS tasa
                FROM cajeros WHERE {SCOPE} GROUP BY operador HAVING sum(lineas) >= ?
                ORDER BY tasa DESC, operador LIMIT 10
            """, (minimum,))
            ranking["Estado"] = np.select([ranking.tasa <= goal, ranking.tasa <= goal*1.5],
                                         ["Dentro de meta", "Alerta"], default="Crítico")
            table(ranking.round(2), "Diez operadores con mayor tasa de anulación")
            st.caption("Los cajeros se muestran con códigos internos de esta versión de datos.")
    st.caption("Importe anulado: valor bruto absoluto de las líneas con cantidad negativa.")


def income_view(revision, selection, monthly_local, monthly, colors, cutoff):
    st.header(INCOME_VIEW)
    st.markdown("**Pregunta SMART.** ¿Cuáles son las caídas de ingreso mensual que Comercial debe investigar en el siguiente cierre?")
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
    local_change = monthly_local.assign(Mes=monthly_local.mes.dt.strftime("%m/%Y"))
    heatmap(local_change.pivot(index="id_tienda", columns="Mes", values="variacion"),
            "Variación mensual por tienda", "%", colors, diverging=True)
    stores = query(revision, selection, f"""
        SELECT id_tienda AS Local, sum(ticket) AS "Ingreso neto", count(*) AS Precuentas,
               avg(ticket) AS "Ticket medio", sum(comensales) AS "Comensales registrados",
               sum(ticket) / nullif(sum(comensales),0) AS "Ingreso por comensal (exploratorio)"
        FROM precuentas WHERE {SCOPE} GROUP BY ALL ORDER BY "Ingreso neto" DESC
    """)
    bars(stores, "Local", "Ingreso neto", "Ranking de ingresos acumulados por tienda.", colors)
    table(stores.round(2), "Ingresos, precuentas, ticket medio y comensales registrados por local")
    st.caption("La razón por comensal es exploratoria: la fuente contiene registros de tamaño de mesa anómalos.")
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


def diners_correlation(revision, selection, per_store=False):
    store_id = "id_tienda" if per_store else "'Selección'"
    return query(revision, selection, f"""
        WITH counts AS (
            SELECT {store_id} AS id_tienda, comensales, ticket, count(*)::DOUBLE AS n
            FROM precuentas WHERE {SCOPE} AND ticket > 0 AND comensales > 0
            GROUP BY ALL
        ), diners AS (
            SELECT id_tienda, comensales, sum(n) AS freq,
                   sum(freq) OVER (PARTITION BY id_tienda ORDER BY comensales)
                       - (freq - 1)/2 AS x
            FROM counts GROUP BY id_tienda, comensales
        ), tickets AS (
            SELECT id_tienda, ticket, sum(n) AS freq,
                   sum(freq) OVER (PARTITION BY id_tienda ORDER BY ticket)
                       - (freq - 1)/2 AS y
            FROM counts GROUP BY id_tienda, ticket
        ), moments AS (
            SELECT c.id_tienda, sum(c.n) AS n,
                   coalesce(sum(c.n) FILTER (WHERE c.comensales > 1000), 0) AS extremos,
                   sum(c.n*x) AS sx, sum(c.n*y) AS sy,
                   sum(c.n*x*x) AS sxx, sum(c.n*y*y) AS syy, sum(c.n*x*y) AS sxy,
                   sum(c.n*c.comensales) AS sa, sum(c.n*c.ticket) AS sb,
                   sum(c.n*c.comensales*c.comensales) AS saa,
                   sum(c.n*c.ticket*c.ticket) AS sbb, sum(c.n*c.comensales*c.ticket) AS sab
            FROM counts c JOIN diners USING (id_tienda, comensales)
                          JOIN tickets USING (id_tienda, ticket)
            GROUP BY c.id_tienda
        )
        SELECT id_tienda, n, extremos,
               (sxy-sx*sy/n) / nullif(sqrt(greatest(0, sxx-sx*sx/n)*greatest(0, syy-sy*sy/n)), 0) AS rho,
               (sab-sa*sb/n) / nullif(sqrt(greatest(0, saa-sa*sa/n)*greatest(0, sbb-sb*sb/n)), 0) AS pearson
        FROM moments ORDER BY id_tienda
    """)


def diners_view(revision, selection, colors):
    outcomes = diners_correlation(revision, selection)
    st.markdown("**Pregunta SMART.** ¿Qué asociación tienen los comensales registrados y el ticket neto en el periodo, para decidir si corresponde evaluar ofertas por tamaño de mesa el próximo trimestre?")
    if outcomes.empty or outcomes.n.iloc[0] < 2:
        st.info("Se necesitan por lo menos dos precuentas con ticket y comensales positivos.")
        return
    result = outcomes.iloc[0]
    st.markdown(f"Se analizaron **{num(result.n, 0)}** precuentas. "
                f"Hay **{num(result.extremos, 0)}** con más de 1 000 comensales registrados. Interpreta el resultado como exploratorio.")
    sample = query(revision, selection, f"""
        SELECT comensales, ticket, n_lineas, descuento, hora
        FROM precuentas WHERE {SCOPE} AND ticket > 0 AND comensales > 0
        ORDER BY hash(id_tienda, dia, comensales, ticket, n_lineas, descuento, hora) LIMIT 20000
    """)
    kendall = stats.kendalltau(sample.comensales, sample.ticket)
    metric_row((
        ("Pearson (r)", num(result.pearson, 3), "Base filtrada completa."),
        ("Spearman (ρ)", num(result.rho, 3), "Rangos promedio para empates en la base filtrada."),
        ("Kendall (τ)", num(kendall.statistic, 3), f"Muestra reproducible de {num(len(sample), 0)} precuentas."),
    ))
    methods = {"Pearson": "pearson", "Spearman": "spearman", "Kendall": "kendall"}
    method = st.selectbox("Método de la matriz", tuple(methods))
    correlation_matrix = sample.corr(method=methods[method])
    heatmap(correlation_matrix, f"Matriz de {method} · muestra de {num(len(sample), 0)} precuentas", "Coeficiente", colors, diverging=True)
    dispersion = sample.head(1800)
    graph = go.Figure(go.Scatter(
        x=dispersion.comensales, y=dispersion.ticket, mode="markers", marker=dict(color=colors[0], size=6),
        name="Precuentas",
    ))
    if dispersion.comensales.nunique() > 1:
        slope, intercept = np.polyfit(dispersion.comensales, dispersion.ticket, 1)
        limits = np.array([dispersion.comensales.min(), dispersion.comensales.max()])
        graph.add_scatter(x=limits, y=intercept + slope*limits, mode="lines", name="Tendencia lineal",
                          line=dict(color=colors[1], dash="dash"))
    graph.update_layout(title="Comensales registrados y ticket", xaxis_title="Comensales", yaxis_title="Ticket neto")
    figure(graph, f"Dispersión reproducible de {num(len(dispersion), 0)} registros. Los valores extremos permanecen visibles.")
    local = diners_correlation(revision, selection, per_store=True)
    by_store = go.Figure(go.Bar(x=local.id_tienda, y=local.rho, marker_color=colors[0]))
    by_store.add_hline(y=.50, line_dash="dash", annotation_text="Referencia ρ = 0,50")
    by_store.update_layout(title="Spearman de comensales y ticket por tienda", yaxis_title="Spearman (ρ)", yaxis_range=[-1, 1])
    figure(by_store, "Comparación de asociaciones por tienda. La línea marca una referencia exploratoria de 0,50.")
    table(local.round(3), "Correlación de comensales y ticket por tienda")
    sensitivity = query(revision, selection, f"""
        WITH b AS (SELECT comensales, ticket FROM precuentas WHERE {SCOPE} AND ticket > 0 AND comensales > 0),
        limits AS (SELECT quantile_cont(ticket, .25) AS q1, quantile_cont(ticket, .75) AS q3 FROM b)
        SELECT count(*) AS n, CASE WHEN stddev_pop(comensales) > 0 AND stddev_pop(ticket) > 0
                                   THEN corr(comensales, ticket) END AS r
        FROM b CROSS JOIN limits
        WHERE ticket BETWEEN q1 - 1.5*(q3-q1) AND q3 + 1.5*(q3-q1)
    """).iloc[0]
    st.markdown(f"**Sensibilidad.** Pearson al excluir atípicos de ticket por Tukey: "
                f"**{num(sensitivity.r, 3)}** con {num(sensitivity.n, 0)} precuentas.")
    st.caption("La hora, los descuentos y la composición de cada tienda pueden influir en la asociación. Los gráficos no identifican una causa.")


def association_view(revision, selection, colors, confidence):
    st.header(ASSOCIATION_VIEW)
    analysis = st.selectbox("Análisis de correlación", ("Comensales y ticket", "Tragos y piqueos"))
    if analysis == "Comensales y ticket":
        diners_view(revision, selection, colors)
        return
    st.subheader("Tragos y piqueos por precuenta")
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
    st.header(INFERENCE_VIEW)
    st.markdown("**Pregunta SMART.** ¿La brecha de ticket entre fin de semana y días laborables es relevante para la próxima planificación de personal y promociones?")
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
        displayed = groups.reindex([True, False])
        interval_chart = go.Figure(go.Bar(
            x=displayed.Grupo, y=displayed.media,
            marker=day_type_markers(colors),
            error_y=dict(array=displayed["IC superior"] - displayed.media,
                         arrayminus=displayed.media - displayed["IC inferior"], color=INK),
        ))
        interval_chart.update_layout(title="Ticket medio con intervalos de confianza", yaxis_title="Ticket neto")
        figure(interval_chart, f"El ticket medio de fin de semana fue {num(a.media)} y de lunes a viernes {num(b.media)}.")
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
            st.subheader("Mann–Whitney · fin de semana frente a días laborables")
            sampled = query(revision, selection, f"""
                WITH base AS (
                    SELECT isodow(dia) >= 6 AS fin_semana, ticket, id_tienda, dia, hora, n_lineas
                    FROM precuentas WHERE {SCOPE} AND ticket > 0
                ), ranked AS (
                    SELECT fin_semana, ticket,
                      row_number() OVER (PARTITION BY fin_semana ORDER BY hash(id_tienda, dia, hora, n_lineas, ticket)) AS r
                    FROM base
                )
                SELECT fin_semana, ticket FROM ranked WHERE r <= 12500
            """)
            weekend = sampled.loc[sampled.fin_semana, "ticket"]
            weekday = sampled.loc[~sampled.fin_semana, "ticket"]
            if len(weekend) >= 2 and len(weekday) >= 2:
                u = stats.mannwhitneyu(weekend, weekday, alternative="two-sided", method="asymptotic")
                st.write(f"U = {num(u.statistic, 0)}, {p_label(u.pvalue)}. "
                         f"Muestra reproducible: {num(len(weekend), 0)} y {num(len(weekday), 0)} precuentas.")
            else:
                st.caption("Se requieren dos observaciones por grupo.")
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
                low, high = group_ci(moment.n, moment.media, moment.sd, confidence)
                st.write(f"Prueba t de una muestra: t = {num(t)}, {p_label(p)}. "
                         f"Media de {num(moment.media)} (IC {confidence:.0%}: {num(low)} a {num(high)}).")
            valid_months = monthly_local.loc[monthly_local.comparable, "mes"].drop_duplicates().sort_values()
            if len(valid_months) >= 2:
                start, end = valid_months.iloc[[0, -1]]
                positive_months = query(revision, selection, f"""
                    SELECT id_tienda, date_trunc('month', dia) AS mes, avg(ticket) AS media
                    FROM precuentas WHERE {SCOPE} AND ticket > 0 GROUP BY ALL
                """)
                pair = (
                    monthly_local.loc[monthly_local.comparable & monthly_local.mes.isin([start, end]), ["id_tienda", "mes"]]
                    .merge(positive_months, on=["id_tienda", "mes"])
                    .pivot(index="id_tienda", columns="mes", values="media").dropna()
                )
                if len(pair.columns) == 2 and len(pair) >= 2 and (pair[end] - pair[start]).std() > 0:
                    paired = stats.ttest_rel(pair[end], pair[start])
                    st.write(f"Prueba t pareada entre {start:%m/%Y} y {end:%m/%Y} en {len(pair)} locales: "
                             f"t = {num(paired.statistic)}, {p_label(paired.pvalue)}.")
                    st.caption("La comparación usa tickets positivos promediados por tienda y mes.")
            day = daily.assign(dow=daily.dia.dt.dayofweek).groupby("dow").agg(
                count=("precuentas", "sum"), dates=("dia", "nunique")
            )
            if len(day) == 7:
                expected = day.dates / day.dates.sum() * day["count"].sum()
                goodness = stats.chisquare(day["count"], expected)
                size = np.sqrt(goodness.statistic / day["count"].sum())
                st.write(f"Bondad de ajuste de cuentas por día disponible: χ² = {num(goodness.statistic)}, "
                         f"{p_label(goodness.pvalue)}, w = {num(size, 3)}.")
                labels = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
                fit = pd.DataFrame({"Día": labels, "Observado": day["count"].to_numpy(), "Esperado": expected.to_numpy()})
                chart = go.Figure()
                chart.add_bar(x=labels, y=fit.Observado, name="Observado", marker_color=colors[0])
                chart.add_bar(x=labels, y=fit.Esperado, name="Esperado", marker=dict(color=colors[1], pattern_shape="/"))
                chart.update_layout(barmode="group", yaxis_title="Precuentas")
                figure(chart, "Precuentas por día de la semana. Las barras rayadas muestran la cantidad esperada por días disponibles.")
                table(fit.round(2), "Precuentas observadas y esperadas por día")


st.title("Ventas del POS Rústica")
st.markdown("Pixel Data · Analítica descriptiva y diagnóstica · UNMSM")

with st.sidebar:
    st.header("Explorar")
    view = st.selectbox("Vista del tablero", VIEWS, key="vista")
    if view != ACCESSIBILITY_VIEW:
        st.button("Ver antes y después", icon=":material/contrast:", on_click=open_view, args=(ACCESSIBILITY_VIEW,))
    audience = st.selectbox("Audiencia del resumen", ("Dirección", "Operaciones", "Analítica"), key="audiencia")
    mode = st.selectbox("Modo de visión de los gráficos", tuple(PALETTES), key="vision")
    colors = PALETTES[mode]

if view == ACCESSIBILITY_VIEW:
    accessibility(mode)
    st.stop()

try:
    backend = Path(__file__).with_name("rustica_data.py").stat()
    revision = fingerprint(PARQUET), ("pos-v3", backend.st_size, backend.st_mtime_ns)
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
        alpha = st.selectbox("Nivel de significancia", (0.05, 0.01, 0.001), index=2)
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
                  revision, selection, colors, audience, decline)
        with st.expander("Fuente y preparación"):
            source, discarded = db.quality
            st.write(f"Capa Silver del POS: {num(source, 0)} líneas. "
                     f"{num(discarded, 0)} excluidas por identificador, tienda o fecha ausente.")
            st.caption("Precuenta identificada por local, fecha e identificador. Ticket neto = suma de cantidad × precio − descuento. "
                       "Importes en unidades del POS. Las comparaciones de ticket emplean precuentas positivas.")
    elif view == TICKET_VIEW:
        ticket_view(revision, selection, colors)
    elif view == MIX_VIEW:
        mix_view(revision, selection, categories, colors)
    elif view == CANCEL_VIEW:
        cancellation_view(revision, selection, action_table, colors, cancellation_goal)
    elif view == INCOME_VIEW:
        income_view(revision, selection, local_month, monthly, colors, decline)
    elif view == ASSOCIATION_VIEW:
        association_view(revision, selection, colors, confidence)
    elif view == INFERENCE_VIEW:
        inference_view(revision, selection, colors, alpha, confidence, local_month, daily)
except (duckdb.Error, OSError):
    LOG.exception("Fallo al consultar los agregados de Rústica")
    st.error("La consulta no pudo completarse. Vuelve a aplicar los filtros o consulta el registro del servidor.")
