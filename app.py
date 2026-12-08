"""
Dashboard de ventas - Rústica (Proyecto Analítica de Datos e IA - UNMSM)
Ejecutar:  streamlit run dashboard_rustica.py
Requisitos: pip install streamlit pandas numpy plotly
"""
import io
import math
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Configuración y estilo
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Rústica | Dashboard de Ventas", page_icon="🍕",
                   layout="wide", initial_sidebar_state="expanded")

GOLD, ORANGE, TEAL, GREEN, PURPLE = "#F5B700", "#E4572E", "#17BEBB", "#76B041", "#A06CD5"
PALETTE = [GOLD, ORANGE, TEAL, GREEN, PURPLE, "#FF8C42", "#4EA5D9", "#D1495B"]
DOW_ES = {0: "Lunes", 1: "Martes", 2: "Miércoles", 3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo"}
DOW_ORDER = list(DOW_ES.values())
MES_ES = {1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun",
          7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic"}
DAYPART_ORDER = ["Madrugada", "Mañana", "Almuerzo", "After office", "Noche"]

st.markdown(f"""
<style>
.stApp {{ background: radial-gradient(circle at 15% 0%, #1b1b1f 0%, #0d0d10 55%); }}
section[data-testid="stSidebar"] {{ background:#111114; border-right:1px solid #2a2a2f; }}
.hero {{ display:flex; align-items:center; gap:18px; padding:18px 24px; margin-bottom:14px;
        border-radius:16px; background:linear-gradient(100deg,#000 0%,#1c1608 60%,#3a2a05 100%);
        border:1px solid {GOLD}55; }}
.hero .logo {{ width:54px; height:54px; border-radius:50%; background:#000; border:2px solid {GOLD};
        display:flex; align-items:center; justify-content:center; font-weight:900; font-size:28px;
        color:{GOLD}; font-style:italic; }}
.hero h1 {{ margin:0; font-size:1.7rem; color:#fff; }}
.hero p {{ margin:0; color:#b9b9c0; font-size:.9rem; }}
div[data-testid="stMetric"] {{ background:#17171b; border:1px solid #2b2b31; border-left:4px solid {GOLD};
        padding:14px 16px; border-radius:12px; }}
div[data-testid="stMetricValue"] {{ color:#fff; font-size:1.55rem; }}
div[data-testid="stMetricLabel"] p {{ color:#a8a8b0; font-size:.8rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap:6px; }}
.stTabs [data-baseweb="tab"] {{ background:#17171b; border-radius:10px 10px 0 0; padding:10px 18px; }}
.stTabs [aria-selected="true"] {{ background:{GOLD}22; border-bottom:3px solid {GOLD}; }}
.note {{ background:#17171b; border:1px dashed {GOLD}66; padding:10px 14px; border-radius:10px;
        color:#c9c9d0; font-size:.85rem; }}
h2, h3 {{ color:#fff; }}
</style>
""", unsafe_allow_html=True)


def style_fig(fig, height=380, legend=True):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=height, margin=dict(l=10, r=10, t=45, b=10), colorway=PALETTE,
                      font=dict(color="#e6e6ea"), showlegend=legend,
                      legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor="#26262c")
    fig.update_yaxes(gridcolor="#26262c")
    return fig


def soles(x):
    return f"UMP {x:,.0f}"


def delta_pct(cur, prev):
    if prev in (0, None) or pd.isna(prev):
        return None
    return f"{(cur / prev - 1) * 100:+.1f}%"


# ----------------------------------------------------------------------------
# Carga y preparación de datos
# ----------------------------------------------------------------------------
NUM_COLS = ["adultos", "ninos", "totalprecuenta", "cantidad", "precio", "descuento_total", "totaldetalle"]
CAT_COLS = ["idtienda", "producto", "categoria", "subcategoria", "idpromocion", "idmotivosrechazos",
            "horapedido", "horaprecuenta", "fechaproceso"]
NEEDED = ["idprecuenta", "idtienda", "fechaproceso", "horaprecuenta", "adultos", "ninos", "totalprecuenta",
          "nroorden", "idarticulos", "producto", "horapedido", "cantidad", "precio", "descuento_total",
          "totaldetalle", "idmotivosrechazos", "idpromocion", "categoria", "subcategoria"]
NULL_TOKENS = {"", "nan", "none", "0", "0.0", "null"}


def _norm(c):
    return str(c).strip().strip('"').lower()


def _map_cat(s, func, default):
    """Aplica func solo a las categorías únicas (rápido en archivos grandes) y lo expande a todas las filas."""
    cats = s.cat.categories
    codes = s.cat.codes.to_numpy()
    if len(cats) == 0:  # columna totalmente vacía
        return np.full(len(codes), default)
    arr = np.asarray(func(pd.Series(cats).astype(str)))
    return np.where(codes >= 0, arr[np.clip(codes, 0, max(len(arr) - 1, 0))], default)


def _hours(cats):
    h = cats.str.extract(r"(\d{1,2}):(\d{2})")[0]
    return pd.to_numeric(h, errors="coerce").to_numpy(dtype=float)


DATE_FORMATS = {"Automático (recomendado)": None, "Mes/Día/Año  (ej. 1/31/2025)": "%m/%d/%Y",
                "Día/Mes/Año  (ej. 31/1/2025)": "%d/%m/%Y", "Año-Mes-Día  (ej. 2025-01-31)": "%Y-%m-%d"}


def _parse_dates(cats, fmt, auto_fix=False):
    """Parsea fechas únicas. En automático prueba varios formatos y elige el que deja más fechas válidas.
    Con auto_fix detecta fechas con día y mes intercambiados (p. ej. 2025-02-01 que en realidad es 2025-01-02):
    son fechas aisladas posteriores al último mes con cobertura densa cuyo intercambio cae en un día faltante
    de ese último mes."""
    orig = cats.astype(str)
    c = orig.str.strip().str.split(" ").str[0].str.split("T").str[0]
    cands = [fmt] if fmt else ["%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%m-%d-%Y"]
    best, best_n, best_f = None, -1, None
    for f in cands:
        parsed = pd.to_datetime(c, format=f, errors="coerce")
        n = int(parsed.notna().sum())
        if n > best_n:
            best, best_n, best_f = parsed, n, f
    best = best.dt.normalize()
    fixed = []
    if auto_fix:
        valid = best.dropna()
        if len(valid):
            per = valid.dt.to_period("M")
            counts = valid.groupby(per).size()
            dense = counts[counts >= 10].index
            if len(dense):
                last = dense.max()
                have = set(valid)
                best = best.copy()
                for idx, d in valid[per > last].items():
                    if d.day <= 12:
                        t = pd.Timestamp(year=d.year, month=d.day, day=d.month)
                        if t.to_period("M") in (last, last + 1) and t not in have:
                            fixed.append((orig.loc[idx], t))
                            best.loc[idx] = t
                            have.add(t)
    return best.to_numpy(), best_f, fixed


def _open(source):
    return io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source


@st.cache_resource(show_spinner="Cargando y depurando datos (archivos grandes pueden tardar 1-2 min)...")
def load_data(source, mtime, decimal: str, datefmt, auto_fix=True) -> pd.DataFrame:
    # separador y codificación
    if isinstance(source, (bytes, bytearray)):
        head_bytes = bytes(source[:5000])
    else:
        with open(source, "rb") as f:
            head_bytes = f.read(5000)
    try:
        head = head_bytes.decode("utf-8-sig", errors="strict").split("\n")[0]
        encodings = ["utf-8-sig", "latin-1"]
    except UnicodeDecodeError:
        head = head_bytes.decode("latin-1").split("\n")[0]
        encodings = ["latin-1"]
    sep = max([",", ";", "\t", "|"], key=head.count)
    raw_lines = [ln[:250] for ln in head_bytes.decode("utf-8-sig", errors="replace").splitlines()[:3]]

    def _read(enc, numeric_as_str=False):
        src = _open(source)
        header = pd.read_csv(src, sep=sep, nrows=0, encoding=enc).columns
        real = {_norm(c): c for c in header}
        use = [real[c] for c in NEEDED if c in real]
        dtypes = {}
        for c in CAT_COLS:
            if c in real:
                dtypes[real[c]] = "category"
        for c in NUM_COLS:
            if c in real:
                dtypes[real[c]] = "object" if numeric_as_str else "float64"
        src = _open(source)
        return pd.read_csv(src, sep=sep, encoding=enc, usecols=use, dtype=dtypes,
                           decimal=decimal, low_memory=False)

    df = None
    for enc in encodings:
        try:
            try:
                df = _read(enc)
            except ValueError:
                df = _read(enc, numeric_as_str=True)
                for c in NUM_COLS:
                    if c in {_norm(x) for x in df.columns}:
                        pass
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError("No se pudo leer el archivo con las codificaciones probadas.")
    df.columns = [_norm(c) for c in df.columns]
    for c in NUM_COLS:
        if c in df.columns and df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # fechas y horas (se parsean solo los valores únicos)
    used = {}

    def _dates(c):
        arr, f, fixed = _parse_dates(c, datefmt, auto_fix)
        used["f"] = f
        used["fixed"] = fixed
        used["sample"] = [(str(a), "NaT" if pd.isna(b) else str(pd.Timestamp(b).date()))
                          for a, b in zip(c.head(6), arr[:6])]
        return arr

    df["fecha"] = _map_cat(df["fechaproceso"], _dates, np.datetime64("NaT", "ns"))
    df["fecha"] = pd.to_datetime(df["fecha"])
    _fx = used.get("fixed", [])
    fix_rows = int(df["fechaproceso"].isin([a for a, _ in _fx]).sum()) if _fx else 0
    hp = _map_cat(df["horapedido"], _hours, np.nan) if "horapedido" in df.columns else np.full(len(df), np.nan)
    hpre = _map_cat(df["horaprecuenta"], _hours, np.nan) if "horaprecuenta" in df.columns else np.full(len(df), np.nan)
    df["hora"] = np.where(np.isnan(hp), hpre, hp)
    df = df.drop(columns=[c for c in ["horapedido", "horaprecuenta", "fechaproceso"] if c in df.columns])

    df["daypart"] = pd.cut(df["hora"], bins=[-1, 5, 11, 16, 18, 24], labels=DAYPART_ORDER)
    df["dow"] = df["fecha"].dt.dayofweek.map(DOW_ES)
    df["anio"] = df["fecha"].dt.year
    df["mes"] = df["fecha"].dt.month
    df["tienda"] = _map_cat(df["idtienda"], lambda c: pd.Series(np.where(c.str.strip().str.upper().str.startswith("LOCAL"), c.str.strip().str.replace("_", " ", regex=False).str.title(), "Local " + c.str.strip())), "Local ?")

    df["rechazado"] = _map_cat(df["idmotivosrechazos"],
                               lambda c: ~c.str.strip().str.lower().isin(NULL_TOKENS), False).astype(bool)
    df["con_promo"] = _map_cat(df["idpromocion"],
                               lambda c: ~c.str.strip().str.lower().isin(NULL_TOKENS), False).astype(bool)

    for c, fill in [("producto", "(sin nombre)"), ("categoria", "(sin categoría)"),
                    ("subcategoria", "(sin subcategoría)")]:
        df[c] = df[c].astype(object).fillna(fill)
    for c in ["idtienda", "idpromocion", "idmotivosrechazos"]:
        df[c] = df[c].astype(object)
    df.attrs["date_format"] = used.get("f")
    df.attrs["fix_n"] = len(_fx)
    df.attrs["fix_rows"] = fix_rows
    df.attrs["fix_examples"] = [f"{a} → {t:%Y-%m-%d}" for a, t in _fx[:4]]
    df.attrs["sep"] = sep
    df.attrs["raw_head"] = raw_lines
    df.attrs["date_sample"] = used.get("sample", [])
    return df


def ticket_table(d: pd.DataFrame) -> pd.DataFrame:
    """Una fila por cuenta (idprecuenta). totalprecuenta se repite por línea: se usa la suma de totaldetalle."""
    t = d.groupby(["idtienda", "tienda", "fecha", "idprecuenta"], observed=True).agg(
        venta=("totaldetalle", "sum"), hora=("hora", "min"),
        adultos=("adultos", "max"), ninos=("ninos", "max")).reset_index()
    t["personas"] = t["adultos"].fillna(0) + t["ninos"].fillna(0)
    t["daypart"] = pd.cut(t["hora"], bins=[-1, 5, 11, 16, 18, 24], labels=DAYPART_ORDER)
    t["dow"] = t["fecha"].dt.dayofweek.map(DOW_ES)
    return t


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📂 Datos")
    ruta = st.text_input("Ruta del CSV en tu PC (recomendado para archivos grandes)",
                         placeholder=r"C:\Users\jeanf\Downloads\ventas.csv")
    up = st.file_uploader("...o sube un CSV (máx. 200 MB)", type=["csv", "txt"])
    decimal = st.radio("Separador decimal", [".", ","], horizontal=True)
    datefmt_label = st.selectbox("Formato de fechas", list(DATE_FORMATS))
    datefmt = DATE_FORMATS[datefmt_label]
    auto_fix = st.checkbox("Corregir fechas con día y mes intercambiados (automático)", value=True)

ruta = ruta.strip().strip('"')
if ruta:
    if not os.path.isfile(ruta):
        st.sidebar.error("No se encontró ese archivo. Revisa la ruta.")
        st.stop()
    source, mtime = ruta, os.path.getmtime(ruta)
elif up is not None:
    source, mtime = up.getvalue(), 0
else:
    source = None

if source is None:
    st.markdown("""<div class="hero"><div class="logo">R</div><div>
    <h1>Dashboard de Ventas · Rústica</h1><p>Indica la ruta de tu CSV o súbelo en la barra lateral para comenzar.</p></div></div>""",
                unsafe_allow_html=True)
    st.info("Campos esperados: idprecuenta, idtienda, idpersonalcajero, fechaproceso, HoraPrecuenta, adultos, "
            "ninos, idreservacion, totalprecuenta, nroorden, idarticulos, producto, HoraPedido, cantidad, precio, "
            "descuento_total, totaldetalle, idmotivosrechazos, obsrechazo, idpromocion, idmesas, idfamilias, "
            "categoria, idsubfamilia, subcategoria, idusuario.")
    st.stop()

data = load_data(source, mtime, decimal, datefmt, auto_fix)
if data.attrs.get("fix_n"):
    st.sidebar.success(f"Se corrigieron {data.attrs['fix_n']} fechas con día y mes intercambiados "
                       f"({data.attrs['fix_rows']:,} filas). Ej.: " + " · ".join(data.attrs["fix_examples"]))
_ok = data["fecha"].notna().mean() * 100
st.sidebar.caption(f"Formato de fecha usado: {data.attrs.get('date_format')} · fechas válidas: {_ok:.1f}%")
if _ok < 99:
    st.sidebar.warning("Hay fechas que no se pudieron leer. Prueba otro formato en la lista.")
with st.sidebar.expander("🔍 Diagnóstico de lectura"):
    st.write("Separador detectado:", repr(data.attrs.get("sep")))
    st.write("Primeras líneas del archivo (texto real, sin pasar por Excel):")
    st.code("\n".join(data.attrs.get("raw_head", [])), language=None)
    st.write("Fechas únicas: texto original → fecha leída")
    st.dataframe(pd.DataFrame(data.attrs.get("date_sample", []), columns=["Original", "Leída"]),
                 hide_index=True, use_container_width=True)
    st.write(f"Filas cargadas: {len(data):,} · Cuentas: {data['idprecuenta'].nunique():,} · "
             f"Rango: {data['fecha'].min():%d/%m/%Y} → {data['fecha'].max():%d/%m/%Y}")
missing = [c for c in ["idprecuenta", "idtienda", "fecha", "totaldetalle", "producto"] if c not in data.columns]
if missing:
    st.error(f"Faltan columnas obligatorias: {missing}")
    st.stop()

with st.sidebar:
    st.markdown("### 🎛️ Filtros")
    fmin, fmax = data["fecha"].min(), data["fecha"].max()
    rango = st.date_input("Rango de fechas", (fmin.date(), fmax.date()),
                          min_value=fmin.date(), max_value=fmax.date())
    locales = sorted(data["tienda"].unique())
    sel_loc = st.multiselect("Locales", locales, default=locales)
    cats = sorted(data["categoria"].unique())
    sel_cat = st.multiselect("Categorías", cats, default=cats)
    sel_dp = st.multiselect("Franja del día", DAYPART_ORDER, default=DAYPART_ORDER)
    excl_rech = st.checkbox("Excluir líneas rechazadas", value=True)
    st.caption("Franjas: Madrugada 0-5h · Mañana 6-11h · Almuerzo 12-16h · After office 17-18h · Noche 19h+")

if isinstance(rango, tuple) and len(rango) == 2:
    d0, d1 = pd.Timestamp(rango[0]), pd.Timestamp(rango[1])
else:
    d0, d1 = fmin, fmax

df = data[(data["fecha"] >= d0) & (data["fecha"] <= d1) & data["tienda"].isin(sel_loc)
          & data["categoria"].isin(sel_cat)]
df = df[df["daypart"].isin(sel_dp) | df["daypart"].isna()]
if excl_rech:
    df = df[~df["rechazado"]]
if df.empty:
    st.warning("No hay datos con los filtros seleccionados.")
    st.stop()

tk = ticket_table(df)

# ----------------------------------------------------------------------------
# Encabezado y KPIs
# ----------------------------------------------------------------------------
st.markdown(f"""<div class="hero"><div class="logo">R</div><div>
<h1>Dashboard de Ventas · Rústica</h1>
<p>{len(sel_loc)} locales · {df['fecha'].min():%d/%m/%Y} → {df['fecha'].max():%d/%m/%Y} ·
{len(df):,} líneas de pedido · {tk['idprecuenta'].nunique():,} cuentas</p></div></div>""", unsafe_allow_html=True)

ventas = df["totaldetalle"].sum()
n_tk = len(tk)
tkp = ventas / n_tk if n_tk else 0
unid = df["cantidad"].sum()
bruto = (df["cantidad"] * df["precio"]).sum()
desc = df["descuento_total"].sum()
desc_pct = desc / bruto * 100 if bruto else 0
ppc = tk["venta"].sum() / tk["personas"].sum() if tk["personas"].sum() else np.nan

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Venta total", soles(ventas))
c2.metric("Cuentas (tickets)", f"{n_tk:,}")
c3.metric("Ticket promedio (TKP)", f"UMP {tkp:,.2f}")
c4.metric("Unidades vendidas", f"{unid:,.0f}")
c5.metric("Descuento / venta bruta", f"{desc_pct:.1f}%")

# Ventas ayer / semana / mes (respecto al último día con datos del filtro)
last = df["fecha"].max()
dv = df.groupby("fecha")["totaldetalle"].sum()
v_ayer, v_ayer_prev = dv.get(last, 0), dv.get(last - pd.Timedelta(days=7), 0)
v_sem = dv[(dv.index > last - pd.Timedelta(days=7)) & (dv.index <= last)].sum()
v_sem_prev = dv[(dv.index > last - pd.Timedelta(days=14)) & (dv.index <= last - pd.Timedelta(days=7))].sum()
mes_ini = last.replace(day=1)
v_mes = dv[dv.index >= mes_ini].sum()
prev_ini = (mes_ini - pd.Timedelta(days=1)).replace(day=1)
prev_fin = prev_ini + pd.Timedelta(days=(last - mes_ini).days)
v_mes_prev = dv[(dv.index >= prev_ini) & (dv.index <= prev_fin)].sum()

k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Último día ({last:%d/%m})", soles(v_ayer), delta_pct(v_ayer, v_ayer_prev), help="Vs. mismo día de la semana anterior")
k2.metric("Últimos 7 días", soles(v_sem), delta_pct(v_sem, v_sem_prev), help="Vs. los 7 días previos")
k3.metric(f"Mes en curso ({MES_ES[last.month]})", soles(v_mes), delta_pct(v_mes, v_mes_prev), help="Vs. mismo tramo del mes anterior")
k4.metric("Venta por persona", f"UMP {ppc:,.2f}" if not pd.isna(ppc) else "n/d")

st.write("")
tabs = st.tabs(["📈 Resumen", "🍽️ Productos", "⏰ Horarios y dotación", "🏷️ Promociones",
                "🔮 Pronóstico base", "🧪 Calidad de datos", "📐 Estadística (EDA)"])

# ----------------------------------------------------------------------------
# TAB 1 - Resumen
# ----------------------------------------------------------------------------
with tabs[0]:
    a, b = st.columns([1.1, 1])
    with a:
        by_loc = df.groupby("tienda")["totaldetalle"].sum().sort_values().reset_index()
        fig = px.bar(by_loc, x="totaldetalle", y="tienda", orientation="h", text_auto=".3s",
                     title="Venta acumulada por local", labels={"totaldetalle": "Venta (UMP)", "tienda": ""})
        fig.update_traces(marker_color=GOLD)
        st.plotly_chart(style_fig(fig, 420, False), use_container_width=True)
    with b:
        by_cat = df.groupby("categoria")["totaldetalle"].sum().reset_index()
        fig = px.pie(by_cat, names="categoria", values="totaldetalle", hole=.55, title="Mix por categoría")
        fig.update_traces(textinfo="percent", marker=dict(line=dict(color="#0d0d10", width=2)))
        st.plotly_chart(style_fig(fig, 420), use_container_width=True)

    a, b = st.columns(2)
    with a:
        evo = df.groupby("fecha")["totaldetalle"].sum().reset_index()
        evo["Media móvil 7d"] = evo["totaldetalle"].rolling(7, min_periods=1).mean()
        fig = go.Figure()
        fig.add_bar(x=evo["fecha"], y=evo["totaldetalle"], name="Venta diaria", marker_color=GOLD + "88")
        fig.add_scatter(x=evo["fecha"], y=evo["Media móvil 7d"], name="Media móvil 7d",
                        line=dict(color=ORANGE, width=3))
        fig.update_layout(title="Evolución diaria de ventas")
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with b:
        mm = df.groupby(["anio", "mes"])["totaldetalle"].sum().reset_index()
        mm["Mes"] = mm["mes"].map(MES_ES)
        mm["anio"] = mm["anio"].astype(int).astype(str)
        fig = px.line(mm, x="Mes", y="totaldetalle", color="anio", markers=True,
                      category_orders={"Mes": list(MES_ES.values())},
                      title="Comparativo mensual por año", labels={"totaldetalle": "Venta (UMP)"})
        st.plotly_chart(style_fig(fig), use_container_width=True)
        st.caption("El dataset cubre 01/2024 a 01/2025: solo enero tiene dos años para comparar.")

    a, b = st.columns(2)
    with a:
        sub = df.groupby(["categoria", "subcategoria"])["totaldetalle"].sum().reset_index()
        fig = px.treemap(sub, path=["categoria", "subcategoria"], values="totaldetalle",
                         title="Venta por categoría y subcategoría", color_discrete_sequence=PALETTE)
        st.plotly_chart(style_fig(fig, 420, False), use_container_width=True)
    with b:
        dw = df.groupby("dow")["totaldetalle"].sum().reindex(DOW_ORDER).reset_index()
        fig = px.bar(dw, x="dow", y="totaldetalle", title="Venta por día de la semana",
                     labels={"dow": "", "totaldetalle": "Venta (UMP)"}, text_auto=".3s")
        fig.update_traces(marker_color=TEAL)
        st.plotly_chart(style_fig(fig, 420, False), use_container_width=True)

    st.markdown("#### Ranking de locales")
    rk = tk.groupby("tienda").agg(Venta=("venta", "sum"), Cuentas=("idprecuenta", "nunique"),
                                  TKP=("venta", "mean"), Personas=("personas", "sum")).reset_index()
    rk["Venta/persona"] = rk["Venta"] / rk["Personas"].replace(0, np.nan)
    rk["% del total"] = rk["Venta"] / rk["Venta"].sum() * 100
    rk = rk.sort_values("Venta", ascending=False).rename(columns={"tienda": "Local"})
    st.dataframe(rk.style.format({"Venta": "UMP {:,.0f}", "Cuentas": "{:,.0f}", "TKP": "UMP {:,.2f}",
                                  "Personas": "{:,.0f}", "Venta/persona": "UMP {:,.2f}", "% del total": "{:.1f}%"}),
                 use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# TAB 2 - Productos
# ----------------------------------------------------------------------------
with tabs[1]:
    n_top = st.slider("Cantidad de productos en el top", 5, 30, 15)
    metrica = st.radio("Ordenar por", ["Venta (UMP)", "Unidades"], horizontal=True)
    col = "totaldetalle" if metrica.startswith("Venta") else "cantidad"
    top = df.groupby("producto").agg(venta=("totaldetalle", "sum"), unidades=("cantidad", "sum"),
                                     categoria=("categoria", "first")).reset_index()
    top = top.sort_values("venta" if col == "totaldetalle" else "unidades", ascending=False).head(n_top)
    a, b = st.columns([1.2, 1])
    with a:
        fig = px.bar(top.iloc[::-1], x="venta" if col == "totaldetalle" else "unidades", y="producto",
                     orientation="h", color="categoria", text_auto=".3s", title=f"Top {n_top} productos")
        st.plotly_chart(style_fig(fig, 130 + 28 * n_top), use_container_width=True)
    with b:
        allp = df.groupby("producto")["totaldetalle"].sum().sort_values(ascending=False)
        cum = allp.cumsum() / allp.sum() * 100
        pareto = pd.DataFrame({"n": range(1, len(cum) + 1), "pct": cum.values})
        n80 = int((cum <= 80).sum()) + 1
        fig = px.area(pareto, x="n", y="pct", title="Curva de Pareto de productos",
                      labels={"n": "N° de productos", "pct": "% venta acumulada"})
        fig.update_traces(line_color=GOLD, fillcolor=GOLD + "33")
        fig.add_hline(y=80, line_dash="dash", line_color=ORANGE)
        st.plotly_chart(style_fig(fig, 130 + 28 * n_top, False), use_container_width=True)
        st.markdown(f"<div class='note'>El 80 % de la venta se concentra en <b>{n80}</b> de "
                    f"<b>{len(allp):,}</b> productos ({n80 / len(allp) * 100:.1f}%).</div>", unsafe_allow_html=True)

    st.markdown("#### Producto × local (top 10 productos)")
    p10 = df.groupby("producto")["totaldetalle"].sum().nlargest(10).index
    hm = df[df["producto"].isin(p10)].pivot_table(index="producto", columns="tienda",
                                                  values="totaldetalle", aggfunc="sum", fill_value=0)
    fig = px.imshow(hm, aspect="auto", color_continuous_scale=["#17171b", ORANGE, GOLD], text_auto=".2s")
    st.plotly_chart(style_fig(fig, 420, False), use_container_width=True)

# ----------------------------------------------------------------------------
# TAB 3 - Horarios y dotación
# ----------------------------------------------------------------------------
with tabs[2]:
    a, b = st.columns(2)
    with a:
        th = tk.dropna(subset=["hora"]).groupby("hora").agg(TKP=("venta", "mean"), Cuentas=("idprecuenta", "nunique")).reset_index()
        fig = go.Figure()
        fig.add_bar(x=th["hora"], y=th["Cuentas"], name="Cuentas", marker_color=GOLD + "77", yaxis="y")
        fig.add_scatter(x=th["hora"], y=th["TKP"], name="TKP (UMP)", line=dict(color=TEAL, width=3), yaxis="y2")
        fig.update_layout(title="Cuentas y ticket promedio por hora", xaxis_title="Hora del día",
                          yaxis=dict(title="Cuentas"), yaxis2=dict(title="TKP", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with b:
        dp = tk.groupby("daypart", observed=True).agg(Venta=("venta", "sum"), TKP=("venta", "mean")).reindex(DAYPART_ORDER).reset_index()
        fig = px.bar(dp, x="daypart", y="Venta", text_auto=".3s", title="Venta por franja del día (daypart)",
                     labels={"daypart": ""})
        fig.update_traces(marker_color=ORANGE)
        st.plotly_chart(style_fig(fig, 380, False), use_container_width=True)

    st.markdown("#### Mapa de calor: cuentas promedio por hora y día de la semana")
    base = tk.dropna(subset=["hora"]).groupby(["tienda", "fecha", "dow", "hora"]).agg(
        cuentas=("idprecuenta", "nunique"), venta=("venta", "sum")).reset_index()
    prom = base.groupby(["tienda", "dow", "hora"]).agg(cuentas=("cuentas", "mean"), venta=("venta", "mean")).reset_index()
    vista = st.radio("Medida", ["Cuentas por hora", "Venta por hora (UMP)"], horizontal=True)
    mcol = "cuentas" if vista.startswith("Cuentas") else "venta"
    pv = prom.groupby(["dow", "hora"])[mcol].sum().reset_index().pivot(index="dow", columns="hora", values=mcol)
    pv = pv.reindex(DOW_ORDER)
    fig = px.imshow(pv, aspect="auto", color_continuous_scale=["#111114", ORANGE, GOLD],
                    labels=dict(x="Hora", y="", color=""))
    st.plotly_chart(style_fig(fig, 340, False), use_container_width=True)

    st.markdown("#### Horas pico / valle y dotación sugerida (OA4)")
    cA, cB, cC = st.columns([1, 1, 1])
    loc_sel = cA.selectbox("Local", sorted(sel_loc))
    dia_sel = cB.selectbox("Día", DOW_ORDER, index=4)
    cap = cC.slider("Cuentas que atiende 1 mozo por hora", 2, 20, 8,
                    help="Parámetro a calibrar con el SME / jefes de local.")
    x = prom[(prom["tienda"] == loc_sel) & (prom["dow"] == dia_sel)].sort_values("hora").copy()
    if x.empty:
        st.info("Sin datos para ese local y día.")
    else:
        q75, q25 = x["cuentas"].quantile(.75), x["cuentas"].quantile(.25)
        x["Tipo"] = np.where(x["cuentas"] >= q75, "Pico", np.where(x["cuentas"] <= q25, "Valle", "Normal"))
        x["Mozos sugeridos"] = np.ceil(x["cuentas"] / cap).astype(int)
        fig = px.bar(x, x="hora", y="cuentas", color="Tipo", title=f"{loc_sel} · {dia_sel}",
                     color_discrete_map={"Pico": ORANGE, "Normal": GOLD + "99", "Valle": TEAL},
                     labels={"cuentas": "Cuentas promedio", "hora": "Hora"})
        st.plotly_chart(style_fig(fig, 340), use_container_width=True)
        t = x[["hora", "cuentas", "venta", "Tipo", "Mozos sugeridos"]].rename(
            columns={"hora": "Hora", "cuentas": "Cuentas prom.", "venta": "Venta prom. (UMP)"})
        st.dataframe(t.style.format({"Hora": "{:.0f}:00", "Cuentas prom.": "{:.1f}", "Venta prom. (UMP)": "{:,.0f}"}),
                     use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# TAB 4 - Promociones y descuentos
# ----------------------------------------------------------------------------
with tabs[3]:
    a, b = st.columns(2)
    with a:
        pr = df.groupby("con_promo").agg(Venta=("totaldetalle", "sum"), Lineas=("totaldetalle", "size"),
                                         Desc=("descuento_total", "sum")).reset_index()
        pr["Grupo"] = pr["con_promo"].map({True: "Con promoción", False: "Sin promoción"})
        fig = px.pie(pr, names="Grupo", values="Venta", hole=.55, title="Venta con vs. sin promoción",
                     color="Grupo", color_discrete_map={"Con promoción": ORANGE, "Sin promoción": GOLD})
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with b:
        dc = df.groupby("categoria").agg(desc=("descuento_total", "sum"),
                                         bruto=("precio", lambda s: 0)).reset_index()
        dc["bruto"] = df.assign(b=df["cantidad"] * df["precio"]).groupby("categoria")["b"].sum().values
        dc["% desc."] = dc["desc"] / dc["bruto"].replace(0, np.nan) * 100
        dc = dc.sort_values("% desc.", ascending=False)
        fig = px.bar(dc, x="categoria", y="% desc.", text_auto=".1f", title="% de descuento por categoría",
                     labels={"categoria": ""})
        fig.update_traces(marker_color=PURPLE)
        st.plotly_chart(style_fig(fig, 380, False), use_container_width=True)

    if df["con_promo"].any():
        pp = df[df["con_promo"]].groupby("idpromocion").agg(
            Venta=("totaldetalle", "sum"), Descuento=("descuento_total", "sum"),
            Unidades=("cantidad", "sum"), Cuentas=("idprecuenta", "nunique")).reset_index()
        pp = pp.sort_values("Venta", ascending=False).head(15)
        st.markdown("#### Top promociones (por código)")
        st.dataframe(pp.style.format({"Venta": "UMP {:,.0f}", "Descuento": "UMP {:,.0f}", "Unidades": "{:,.0f}",
                                      "Cuentas": "{:,.0f}"}), use_container_width=True, hide_index=True)
        tkp_p = df[df["con_promo"]].groupby("idprecuenta")["totaldetalle"].sum().mean()
        tkp_n = df[~df["con_promo"]].groupby("idprecuenta")["totaldetalle"].sum().mean()
        st.markdown(f"<div class='note'>TKP de cuentas con promoción: <b>UMP {tkp_p:,.2f}</b> · "
                    f"sin promoción: <b>UMP {tkp_n:,.2f}</b> (referencial, no ajustado por mix).</div>",
                    unsafe_allow_html=True)
    else:
        st.info("No se detectaron registros con idpromocion en el filtro actual.")

    st.markdown("#### Rechazos")
    rej = data[data["rechazado"] & data["tienda"].isin(sel_loc) & (data["fecha"] >= d0) & (data["fecha"] <= d1)]
    if rej.empty:
        st.caption("No hay líneas rechazadas en el período.")
    else:
        r1, r2 = st.columns(2)
        r1.metric("Líneas rechazadas", f"{len(rej):,}", f"{len(rej) / max(len(data), 1) * 100:.2f}% del total")
        r2.metric("Importe rechazado", soles(rej["totaldetalle"].sum()))
        mt = rej.groupby("idmotivosrechazos").size().sort_values(ascending=False).head(10).reset_index(name="líneas")
        fig = px.bar(mt, x="idmotivosrechazos", y="líneas", title="Motivos de rechazo más frecuentes",
                     labels={"idmotivosrechazos": "Motivo"})
        fig.update_traces(marker_color=ORANGE)
        st.plotly_chart(style_fig(fig, 320, False), use_container_width=True)

# ----------------------------------------------------------------------------
# TAB 5 - Pronóstico base
# ----------------------------------------------------------------------------
with tabs[4]:
    st.markdown("<div class='note'>Línea base para OA3: promedio de las últimas <i>N</i> semanas para el mismo día de "
                "la semana. Sirve como referencia contra la cual comparar los modelos posteriores "
                "(Prophet / gradient boosting). No considera feriados.</div>", unsafe_allow_html=True)
    st.write("")
    f1, f2, f3 = st.columns(3)
    loc_f = f1.selectbox("Local a pronosticar", sorted(sel_loc), key="floc")
    n_sem = f2.slider("Semanas de historia", 2, 8, 4)
    horiz = f3.slider("Horizonte (días)", 1, 7, 3)

    s_all = df[df["tienda"] == loc_f].groupby("fecha")["totaldetalle"].sum().sort_index()
    s = s_all[s_all > 0]  # solo días con ventas: un día sin registros no es una venta de cero
    if len(s) < 14:
        st.info("Se necesitan al menos 14 días con ventas para este local con los filtros actuales.")
    else:
        last_day = s.index.max()
        win_ini = last_day - pd.Timedelta(days=41)
        n_win = int((s.index >= win_ini).sum())
        if n_win < 30:
            st.warning(f"{loc_f} tiene ventas en solo {n_win} de los últimos 42 días (hasta el "
                       f"{last_day:%d/%m/%Y}). Con tan poca cobertura el pronóstico no es confiable: revisa las "
                       f"fechas del CSV, los filtros de la barra lateral y la tabla de cobertura en "
                       f"'Calidad de datos'.")

        def pred_for(day, hist):
            same = hist[(hist.index < day) & (hist.index.dayofweek == day.dayofweek)].tail(n_sem)
            return same.mean() if len(same) else np.nan

        fut = [last_day + pd.Timedelta(days=i) for i in range(1, horiz + 1)]
        fc = pd.Series([pred_for(d, s) for d in fut], index=fut)
        back_days = s.index[-14:]
        bt = pd.DataFrame({"real": s.loc[back_days], "pred": [pred_for(d, s) for d in back_days]}).dropna()
        mape = (abs(bt["real"] - bt["pred"]) / bt["real"]).mean() * 100 if len(bt) else np.nan

        m1, m2 = st.columns(2)
        m1.metric("MAPE línea base (últimos 14 días con ventas)", f"{mape:.1f}%" if not pd.isna(mape) else "n/d",
                  help="Meta del proyecto: ≤ 15 % por local y día")
        m2.metric("Meta de negocio (OA3)", "≤ 15%")

        fig = go.Figure()
        hist = s[s.index >= win_ini]
        fig.add_scatter(x=hist.index, y=hist.values, name="Real", mode="lines+markers",
                        line=dict(color=GOLD, width=2), marker=dict(size=5))
        fig.add_scatter(x=bt.index, y=bt["pred"], name="Backtest", line=dict(color=TEAL, dash="dot"))
        fig.add_scatter(x=fc.index, y=fc.values, name="Pronóstico", mode="lines+markers",
                        line=dict(color=ORANGE, width=3), marker=dict(size=9))
        fig.update_layout(title=f"{loc_f}: venta diaria real vs. pronóstico base")
        st.plotly_chart(style_fig(fig, 400), use_container_width=True)
        out = pd.DataFrame({"Fecha": fc.index.strftime("%d/%m/%Y"),
                            "Día": [DOW_ES[d.dayofweek] for d in fc.index],
                            "Venta pronosticada (UMP)": fc.values.round(0)})
        st.dataframe(out, use_container_width=True, hide_index=True)

    with st.expander(f"Diagnóstico: días con ventas por mes · {loc_f}"):
        if s_all.empty:
            st.write("Sin datos.")
        else:
            dm = s_all[s_all > 0].groupby(s_all[s_all > 0].index.to_period("M")).agg(["count", "sum"])
            dm.index = dm.index.astype(str)
            dm.columns = ["Días con ventas", "Venta (UMP)"]
            st.dataframe(dm.style.format({"Venta (UMP)": "{:,.0f}"}), use_container_width=True)
            st.caption(f"Primer día: {s_all.index.min():%d/%m/%Y} · último día: {s_all.index.max():%d/%m/%Y}")

# ----------------------------------------------------------------------------
# TAB 6 - Calidad de datos
# ----------------------------------------------------------------------------
with tabs[5]:
    st.markdown("Matriz de verificación de calidad (sección 4.4 del informe), calculada sobre **todo el CSV** cargado.")
    n = len(data)
    key = [c for c in ["idprecuenta", "nroorden", "idarticulos", "fechaproceso", "horapedido", "cantidad", "totaldetalle"] if c in data.columns]
    dup = int(data.duplicated(subset=key).sum())
    f_ok = data["fecha"].notna().mean() * 100
    calc = (data["cantidad"] * data["precio"] - data["descuento_total"].fillna(0))
    recon = ((calc - data["totaldetalle"]).abs() <= 0.05)
    recon_pct = recon[data["totaldetalle"].notna()].mean() * 100
    q1, q3 = data["totaldetalle"].quantile([.25, .75])
    lim = q3 + 3 * (q3 - q1)
    outl = int((data["totaldetalle"] > lim).sum())
    neg = int((data["cantidad"] < 0).sum())
    sin_hora = int(data["hora"].isna().sum())

    r = pd.DataFrame([
        ("Valores faltantes", "Campos clave con nulos", f"{data[['idprecuenta','idtienda','fecha','producto','totaldetalle']].isna().any(axis=1).mean() * 100:.2f}% de filas"),
        ("Registros duplicados", "Cantidad y %", f"{dup:,} ({dup / n * 100:.2f}%) · meta < 1%"),
        ("Fechas válidas", "% de fechas interpretables", f"{f_ok:.2f}%"),
        ("Fechas día↔mes intercambiadas", "Corregidas automáticamente", f"{data.attrs.get('fix_n', 0)} fechas únicas · {data.attrs.get('fix_rows', 0):,} filas"),
        ("Reconciliación de importes", "cantidad×precio − descuento ≈ totaldetalle", f"{recon_pct:.2f}% cumple"),
        ("Valores atípicos", f"totaldetalle > Q3 + 3·IQR (UMP {lim:,.0f})", f"{outl:,} casos"),
        ("Cantidades negativas", "cantidad < 0", f"{neg:,} casos"),
        ("Hora no interpretable", "HoraPedido / HoraPrecuenta", f"{sin_hora:,} filas"),
    ], columns=["Prueba", "Indicador", "Resultado"])
    st.dataframe(r, use_container_width=True, hide_index=True)

    st.markdown("#### % de nulos por campo")
    nul = (data.isna().mean() * 100).sort_values(ascending=False)
    nul = nul[nul > 0].reset_index()
    nul.columns = ["Campo", "% nulos"]
    if nul.empty:
        st.success("Ningún campo presenta valores nulos.")
    else:
        fig = px.bar(nul.head(20), x="% nulos", y="Campo", orientation="h", text_auto=".1f")
        fig.update_traces(marker_color=GOLD)
        st.plotly_chart(style_fig(fig, 120 + 24 * min(len(nul), 20), False), use_container_width=True)

    st.markdown("#### Cobertura temporal (oportunidad)")
    cov = data.groupby(["tienda", "fecha"]).size().reset_index(name="n")
    allr = pd.date_range(data["fecha"].min(), data["fecha"].max())
    gaps = []
    for tnd, g in cov.groupby("tienda"):
        miss = len(allr.difference(g["fecha"]))
        gaps.append((tnd, g["fecha"].nunique(), miss))
    gp = pd.DataFrame(gaps, columns=["Local", "Días con datos", "Días sin registros"])
    st.dataframe(gp, use_container_width=True, hide_index=True)

    with st.expander("Vista previa de los datos depurados"):
        st.dataframe(data.head(200), use_container_width=True)
        csv = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ Descargar datos filtrados (CSV)", csv, "rustica_filtrado.csv", "text/csv")

# ----------------------------------------------------------------------------
# TAB 7 - Estadística descriptiva y pruebas (EDA, sección 4.3 del informe)
# ----------------------------------------------------------------------------
with tabs[6]:
    st.markdown("### Medidas de tendencia central y dispersión")
    dl = df.groupby(["tienda", "fecha"])["totaldetalle"].sum()
    cl = tk.groupby(["tienda", "fecha"]).size()
    variables = {
        "Importe por línea (UMP)": df["totaldetalle"],
        "Venta por cuenta / ticket (UMP)": tk["venta"],
        "Cantidad por línea": df["cantidad"],
        "Precio unitario (UMP)": df["precio"],
        "Descuento por línea (UMP)": df["descuento_total"],
        "Personas por cuenta": tk["personas"],
        "Venta diaria por local (UMP)": dl,
        "Cuentas por día y local": cl,
    }

    def resumen(x):
        x = pd.to_numeric(x, errors="coerce").dropna()
        if x.empty:
            return {}
        moda = x.round(2).mode()
        mean = x.mean()
        return {"n": len(x), "Media": mean, "Mediana": x.median(),
                "Moda": moda.iloc[0] if len(moda) else np.nan, "Desv. est.": x.std(),
                "CV %": x.std() / mean * 100 if mean else np.nan, "Mín": x.min(),
                "P25": x.quantile(.25), "P75": x.quantile(.75), "P95": x.quantile(.95), "Máx": x.max(),
                "Asimetría": x.skew(), "Curtosis": x.kurt()}

    tabla = pd.DataFrame({k: resumen(v) for k, v in variables.items()}).T
    st.dataframe(tabla.style.format("{:,.2f}", na_rep="–").format("{:,.0f}", subset=["n"]),
                 use_container_width=True)
    st.markdown("<div class='note'>Los importes tienen cola larga a la derecha (asimetría positiva): conviene reportar la "
                "<b>mediana</b> y los percentiles junto con la media. La moda se calcula con valores redondeados a 2 "
                "decimales; en importes continuos es solo referencial. Importes en UMP.</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Moda de variables categóricas")
    def _moda(s_):
        m = s_.dropna().mode()
        return str(m.iloc[0]) if len(m) else "n/d"
    modas = pd.DataFrame([
        ("Local con más líneas de venta", _moda(df["tienda"])),
        ("Producto más frecuente", _moda(df["producto"])),
        ("Categoría más frecuente", _moda(df["categoria"])),
        ("Día de la semana con más cuentas", _moda(tk["dow"])),
        ("Franja del día con más cuentas", _moda(tk["daypart"].astype(object))),
        ("Hora con más cuentas", f"{_moda(tk['hora'])}:00"),
    ], columns=["Variable", "Moda"])
    st.dataframe(modas, use_container_width=True, hide_index=True)

    st.markdown("#### Distribución de una variable")
    cA, cB = st.columns([2, 1])
    vname = cA.selectbox("Variable", list(variables), key="eda_var")
    recorte = cB.checkbox("Recortar al percentil 99", value=True)
    xv = pd.to_numeric(variables[vname], errors="coerce").dropna()
    xp = xv[xv <= xv.quantile(.99)] if recorte else xv
    fig = px.histogram(xp, nbins=60, labels={"value": vname}, title=f"Histograma: {vname}")
    fig.update_traces(marker_color=GOLD)
    fig.add_vline(x=xv.mean(), line_color=ORANGE, annotation_text="media")
    fig.add_vline(x=xv.median(), line_color=TEAL, line_dash="dash", annotation_text="mediana")
    st.plotly_chart(style_fig(fig, 360, False), use_container_width=True)
    q1_, q3_ = xv.quantile([.25, .75])
    iqr = q3_ - q1_
    n_out = int(((xv < q1_ - 1.5 * iqr) | (xv > q3_ + 1.5 * iqr)).sum())
    st.caption(f"Valores atípicos por regla del IQR (1.5·IQR): {n_out:,} de {len(xv):,} ({n_out / len(xv) * 100:.2f}%). "
               "Revísalos antes de eliminarlos: en ventas, los picos pueden ser reales (eventos, grupos grandes).")

    st.markdown("### Pruebas estadísticas")
    try:
        from scipy import stats
    except ImportError:
        st.info("Para ver las pruebas instala scipy:  pip install scipy")
        stats = None

    if stats is not None:
        MAXN = 300_000
        tks = tk if len(tk) <= MAXN else tk.sample(MAXN, random_state=1)

        def p_txt(p_):
            return "< 0.001" if p_ < 0.001 else f"{p_:.3f}"

        def efecto_txt(e, umbrales=(0.01, 0.06, 0.14)):
            e = abs(e)
            return ("insignificante" if e < umbrales[0] else "pequeño" if e < umbrales[1]
                    else "mediano" if e < umbrales[2] else "grande")

        filas = []
        # 1) Normalidad de la venta diaria de un local
        loc_n = st.selectbox("Local para la prueba de normalidad", sorted(sel_loc), key="eda_loc")
        dloc = dl.xs(loc_n, level="tienda") if loc_n in dl.index.get_level_values(0) else pd.Series(dtype=float)
        if len(dloc) >= 20:
            stt, pv_ = stats.normaltest(dloc.values)
            filas.append(("Normalidad (D'Agostino-Pearson)", f"¿La venta diaria de {loc_n} es normal?",
                          f"K² = {stt:,.1f}", p_txt(pv_), f"asimetría = {dloc.skew():.2f}",
                          "No es normal: usar pruebas no paramétricas" if pv_ < 0.05 else "No se rechaza normalidad"))
        # 2) Kruskal-Wallis entre locales
        grupos = [g["venta"].values for _, g in tks.groupby("tienda") if len(g) > 5]
        if len(grupos) >= 2:
            H, pv_ = stats.kruskal(*grupos)
            eps = (H - len(grupos) + 1) / (len(tks) - len(grupos))
            filas.append(("Kruskal-Wallis", "¿El ticket difiere entre locales?", f"H = {H:,.1f}", p_txt(pv_),
                          f"ε² = {eps:.3f} ({efecto_txt(eps)})",
                          ("Hay diferencias" if pv_ < 0.05 else "Sin diferencias") +
                          f"; efecto {efecto_txt(eps)}"))
        # 3) Mann-Whitney: fin de semana vs. entre semana
        fin = tks[tks["dow"].isin(["Viernes", "Sábado", "Domingo"])]["venta"].dropna()
        sem = tks[~tks["dow"].isin(["Viernes", "Sábado", "Domingo"])]["venta"].dropna()
        if len(fin) > 5 and len(sem) > 5:
            U, pv_ = stats.mannwhitneyu(fin, sem, alternative="two-sided")
            rb = 2 * U / (len(fin) * len(sem)) - 1
            filas.append(("Mann-Whitney U", "¿El ticket de Vie-Dom difiere de Lun-Jue?", f"U = {U:,.0f}", p_txt(pv_),
                          f"r = {rb:+.3f} ({efecto_txt(rb, (0.1, 0.3, 0.5))})",
                          ("Vie-Dom tiende a ser mayor" if rb > 0 else "Vie-Dom tiende a ser menor")
                          if pv_ < 0.05 else "Sin diferencia"))
        dfin = dl[dl.index.get_level_values("fecha").dayofweek >= 4]
        dsem = dl[dl.index.get_level_values("fecha").dayofweek < 4]
        if len(dfin) > 5 and len(dsem) > 5:
            U, pv_ = stats.mannwhitneyu(dfin, dsem, alternative="two-sided")
            rb = 2 * U / (len(dfin) * len(dsem)) - 1
            filas.append(("Mann-Whitney U", "¿La venta diaria de Vie-Dom difiere de Lun-Jue?", f"U = {U:,.0f}",
                          p_txt(pv_), f"r = {rb:+.3f} ({efecto_txt(rb, (0.1, 0.3, 0.5))})",
                          ("Vie-Dom vende más por día" if rb > 0 else "Vie-Dom vende menos por día")
                          if pv_ < 0.05 else "Sin diferencia"))
        # 4) Spearman personas vs venta por cuenta
        tp = tks[tks["personas"] > 0]
        if len(tp) > 10 and tp["personas"].nunique() > 1 and tp["venta"].nunique() > 1:
            rho, pv_ = stats.spearmanr(tp["personas"], tp["venta"])
            filas.append(("Correlación de Spearman", "¿Más personas por cuenta implica mayor ticket?",
                          f"ρ = {rho:.3f}", p_txt(pv_), f"|ρ| {efecto_txt(rho, (0.1, 0.3, 0.5))}",
                          "Relación positiva" if (pv_ < 0.05 and rho > 0) else "Relación negativa" if (pv_ < 0.05 and rho < 0) else "Sin relación"))
        # 5) Chi-cuadrado local x franja
        ct = pd.crosstab(tks["tienda"], tks["daypart"].astype(object))
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi, pv_, dof, _ = stats.chi2_contingency(ct)
            v = (chi / (ct.values.sum() * (min(ct.shape) - 1))) ** 0.5
            filas.append(("Chi-cuadrado", "¿La distribución por franja horaria depende del local?",
                          f"χ² = {chi:,.0f} (gl = {dof})", p_txt(pv_), f"V de Cramér = {v:.3f} ({efecto_txt(v, (0.1, 0.3, 0.5))})",
                          ("Los locales tienen perfiles horarios distintos" if pv_ < 0.05 else "Perfiles similares") +
                          f"; asociación {efecto_txt(v, (0.1, 0.3, 0.5))}"))
        if filas:
            st.dataframe(pd.DataFrame(filas, columns=["Prueba", "Pregunta", "Estadístico", "p-valor", "Tamaño del efecto", "Lectura"]),
                         use_container_width=True, hide_index=True)
        st.markdown("<div class='note'>Con cientos de miles de cuentas casi cualquier diferencia sale 'significativa' "
                    "(p &lt; 0.001): <b>decide con el tamaño del efecto</b>, no solo con el p-valor. Las cuentas de un mismo "
                    "día no son independientes, así que los p-valores son orientativos; por eso se incluye la comparación "
                    "a nivel de venta diaria. Pruebas no paramétricas porque los importes no son normales. "
                    f"Las pruebas a nivel de cuenta usan hasta {MAXN:,} cuentas (muestra aleatoria si hay más).</div>",
                    unsafe_allow_html=True)

st.caption("Proyecto: Analítica de Datos e IA · UNMSM · Importes en UMP (Unidad Monetaria Protegida): valores transformados que no representan soles reales. Locales e identificadores anonimizados.")
