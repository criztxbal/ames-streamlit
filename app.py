"""
Dashboard del proyecto final de Estadística Avanzada · Ames, Iowa

Estructura de cada sección:  encabezado → indicadores → resultados (izquierda) | historia (derecha)
La columna derecha siempre responde lo mismo: qué hicimos, qué obtuvimos y qué significa.
Los resultados salen del notebook (`extraer_resultados.py` → carpeta `resultados/`) y los
widgets en vivo usan `datos/`.

    streamlit run app.py
"""
import itertools
import re
from contextlib import contextmanager
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st
from cycler import cycler
from numpy.polynomial import chebyshev as cheb
from sklearn.linear_model import Lasso, Ridge, lasso_path
from sklearn.model_selection import KFold
from statsmodels.stats.outliers_influence import variance_inflation_factor

RAIZ = Path(__file__).parent
RES, DATOS = RAIZ / "resultados", RAIZ / "datos"

st.set_page_config(page_title="Ames · Proyecto final", page_icon="🏠", layout="wide", initial_sidebar_state="expanded")

CURATED = ["OverallQual", "OverallCond", "GrLivArea", "TotalBsmtSF", "GarageCars", "GarageArea", "LogLotArea",
           "HouseAge", "RemodAge", "FullBath", "TotRmsAbvGrd", "Fireplaces", "KitchenQual", "ExterQual", "BsmtQual",
           "WoodDeckSF", "OpenPorchSF", "CentralAir"]

# paleta de la plantilla: tinta, coral → rosa, beige
INK, CORAL, PINK, ROSA, GRIS, CARD = "#12141F", "#F2704F", "#EE4D8C", "#F6CBC5", "#CFCBC3", "#F6F4F1"

plt.rcParams.update({"axes.grid": True, "grid.alpha": .35, "grid.color": "#D9D5CC", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD,
                     "text.color": "#2B2D38", "axes.labelcolor": "#2B2D38", "xtick.color": "#5C5A55", "ytick.color": "#5C5A55",
                     "axes.edgecolor": "#B3AEA4", "font.size": 9,
                     "axes.prop_cycle": cycler(color=[CORAL, PINK, INK, "#E8A33D", "#6C7AE0", "#2FA39A"])})

# ============================================================================ estilo
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--ink:#12141F;--coral:#F2704F;--pink:#EE4D8C;--rosa:#F6CBC5;--gris:#CFCBC3;--card:#F6F4F1;--fondo:#ECEAE6;
      --muted:#7B7870;--line:#E0DCD5;--grad:linear-gradient(135deg,#F47B4A 0%,#F0508E 100%)}
.stApp{background:var(--fondo);font-family:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',sans-serif}
.stApp p,.stApp label,.stApp button,.stApp h1,.stApp h2,.stApp h3,.stApp [data-baseweb="tab"],
.stApp [data-testid="stMetricValue"],.stApp [data-testid="stMetricLabel"],.stApp [data-testid="stCaptionContainer"]{
    font-family:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',sans-serif}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding:1.4rem 2.2rem 2.5rem;max-width:1500px}
#MainMenu,footer{visibility:hidden}

/* barra lateral oscura con navegación */
section[data-testid="stSidebar"]{background:var(--ink);border-radius:0 34px 34px 0}
section[data-testid="stSidebar"][aria-expanded="true"]{width:270px!important;min-width:270px!important}
.brand{display:flex;gap:.75rem;align-items:center;margin:.8rem 0 1.6rem .2rem}
.brand-i{width:46px;height:46px;border-radius:15px;background:var(--grad);display:grid;place-items:center;flex:0 0 auto}
.brand-t{color:#fff;font-weight:800;font-size:1.05rem;line-height:1.15}
.brand-s{color:#9C9AA6;font-size:.72rem;font-weight:500;line-height:1.3}
section[data-testid="stSidebar"] div[role="radiogroup"]{gap:.3rem}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]{display:flex!important;width:100%!important;margin:0!important;
    padding:.68rem 1rem!important;border-radius:999px;color:#B9B7C2;font-weight:600;font-size:.88rem;cursor:pointer;transition:background .15s}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] *{color:inherit!important}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover{background:rgba(255,255,255,.07)}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child{display:none!important}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"]{background:#DAD7D1;color:var(--ink)}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"]::after{content:"";width:8px;height:8px;
    border-radius:50%;background:var(--coral);margin-left:auto;align-self:center}

/* encabezado de sección */
.ph-t{font-weight:800;font-size:2.3rem;letter-spacing:-.025em;line-height:1.1;color:var(--ink)}
.ph-s{color:var(--muted);font-weight:500;font-size:.95rem;margin-top:.35rem}
.dots{display:flex;align-items:center;gap:.35rem;margin-top:.7rem}
.dots i{width:8px;height:8px;border-radius:99px;background:var(--gris)}
.dots i.on{background:var(--ink)} .dots i.now{width:26px;background:var(--grad)}
.dots span{margin-left:.5rem;font-size:.78rem;font-weight:600;color:var(--muted)}
.st-key-nav_prev button,.st-key-nav_next button,[class*="st-key-ver_"] button{border-radius:999px;font-weight:700;
    padding:.5rem 1.2rem;border:1px solid var(--line)}
.st-key-nav_prev button{background:var(--card)}
.st-key-nav_next button,[class*="st-key-ver_"] button{background:var(--ink);border-color:var(--ink)}
.st-key-nav_next button *,[class*="st-key-ver_"] button *{color:#fff!important}
.st-key-nav_next button:hover,[class*="st-key-ver_"] button:hover{background:#2A2D3F;border-color:#2A2D3F}
.stApp button:disabled{opacity:.4}

/* indicadores */
.hero{background:var(--grad);border-radius:30px;padding:1.3rem 1.6rem 1.4rem;color:#fff;min-height:136px;
    box-shadow:0 14px 30px -14px rgba(240,80,142,.55)}
.hero-l{font-weight:600;font-size:.95rem;opacity:.95;line-height:1.35}
.hero-v{font-weight:800;font-size:2.9rem;letter-spacing:-.03em;line-height:1.1;margin-top:.5rem}
.hero-v.sm{font-size:2.1rem;margin-top:.8rem}
.kpi{background:var(--card);border-radius:30px;padding:1.3rem 1.5rem;min-height:136px}
.kpi-v{font-weight:800;font-size:1.95rem;letter-spacing:-.02em;color:var(--ink);line-height:1.15}
.kpi-v.sm{font-size:1.45rem;padding-top:.3rem}
.kpi-l{font-weight:500;font-size:.88rem;color:var(--muted);margin-top:.45rem;line-height:1.35}

/* tarjetas de resultados */
[class*="st-key-card_"]{background:var(--card);border-radius:28px;padding:1.2rem 1.4rem 1.3rem;gap:.7rem;margin-bottom:.9rem}
.card-h{display:flex;justify-content:space-between;align-items:center}
.card-h b{font-size:1.02rem;font-weight:700;color:var(--ink)}
.tag{background:var(--rosa);color:#7A2E22;font-size:.7rem;font-weight:700;padding:.18rem .65rem;border-radius:99px}
.sec{font-weight:700;font-size:1.05rem;color:var(--ink);margin:.2rem 0 .7rem .3rem}
[data-baseweb="tab"]{font-weight:600}
[data-testid="stMetric"]{background:#EFEDE8;border-radius:18px;padding:.7rem .9rem}
[data-testid="stMetricLabel"]{color:var(--muted)}
[data-testid="stMetricValue"]{font-weight:800;letter-spacing:-.02em}
[data-testid="stImage"] img{border-radius:16px}
[data-testid="stDataFrame"],[data-testid="stTable"]{border-radius:16px;overflow:hidden}

/* columna derecha: qué hicimos · qué obtuvimos · qué significa */
.rc{background:var(--card);border-radius:28px;padding:1.15rem 1.3rem 1.25rem;margin-bottom:.9rem}
.rc-h{display:flex;align-items:center;gap:.7rem;margin-bottom:.65rem}
.rc-h b{font-weight:700;font-size:1rem;color:var(--ink)}
.tile{width:38px;height:38px;border-radius:12px;background:var(--rosa);display:grid;place-items:center;flex:0 0 auto}
.tile svg{width:19px;height:19px;stroke:var(--ink);fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.rc-b{font-size:.92rem;line-height:1.55;color:#33353F}
.rc-b b{color:var(--ink)}
.rc.dark{background:var(--ink)}
.rc.dark .rc-h b,.rc.dark .rc-b b{color:#fff} .rc.dark .rc-b{color:#D9D7DF}
.rc.dark .tile{background:var(--grad)} .rc.dark .tile svg{stroke:#fff}
.rc-d{margin-top:.85rem;padding-top:.85rem;border-top:1px solid rgba(255,255,255,.16)}
.rc-d em{display:block;font-style:normal;font-weight:800;color:#FF9A7A;font-size:.78rem;margin-bottom:.25rem}

/* filas: hipótesis y ruta del proyecto */
.chip{display:inline-block;background:var(--rosa);color:var(--ink);font-weight:700;font-size:.72rem;padding:.2rem .65rem;
    border-radius:99px;margin:0 .4rem .3rem 0}
.hrow{display:flex;align-items:center;gap:.9rem;background:#EFEDE8;border-radius:18px;padding:.65rem .95rem;margin:.4rem 0}
.hrow .chip{margin:0}
.hrow-t{flex:1;font-size:.9rem;line-height:1.35;color:var(--ink);font-weight:600}
.hrow-t small{display:block;color:var(--muted);font-size:.8rem;font-weight:500;margin-top:.1rem}
.pill{font-size:.72rem;font-weight:700;padding:.22rem .7rem;border-radius:99px;white-space:nowrap}
.pill.ok{background:#DCEFE3;color:#23764A} .pill.med{background:#F8E5C8;color:#98600C}
[class*="st-key-row_"]{background:var(--card);border-radius:22px;padding:.75rem 1.1rem;gap:0}
.num{width:38px;height:38px;border-radius:12px;background:var(--rosa);display:grid;place-items:center;font-weight:800;color:var(--ink)}
.r-t{font-weight:700;font-size:.96rem;color:var(--ink)} .r-h{font-size:.8rem;color:var(--muted);margin-top:.1rem}
.r-o{font-size:.88rem;color:#33353F;line-height:1.4} .r-o b{color:var(--ink)}

@media (max-width:900px){.ph-t{font-size:1.7rem}.hero-v{font-size:2.2rem}}
</style>
""", unsafe_allow_html=True)

CNT = itertools.count()

ICONO = {"Resumen": "space_dashboard", "1 · Problema y datos": "database", "2 · Regresión": "show_chart",
         "3 · Más allá de la recta": "timeline", "4 · Validación y selección": "fact_check", "5 · Ridge y Lasso": "tune",
         "6 · PCA y PCR": "bubble_chart", "7 · Bootstrap": "shuffle", "8 · Resultado final": "emoji_events"}

SVG = {"hice": '<svg viewBox="0 0 24 24"><path d="M4 6h16M4 12h10M4 18h7"/></svg>',
       "obtuve": '<svg viewBox="0 0 24 24"><path d="M5 20V11M12 20V4M19 20v-6"/></svg>',
       "significa": '<svg viewBox="0 0 24 24"><path d="M12 3l2.2 5.8L20 11l-5.8 2.2L12 19l-2.2-5.8L4 11l5.8-2.2z"/></svg>',
       "pregunta": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.4-1 1-1 1.7M12 17h.01"/></svg>'}
CASA = ('<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/><path d="M10 20v-6h4v6"/></svg>')

HIP = [("H1", "Superficie y calidad dominan el precio", "ok", "Superficie y calidad lideran; añadir el barrio sube el R² de 0.53 a 0.75."),
       ("H2", "Hay efectos no lineales (antigüedad)", "ok", "Solo la antigüedad es claramente no lineal (grado 2)."),
       ("H3", "Interacción: antigüedad × aire central", "med", "Interacción significativa pero casi irrelevante (+0.016 de R²)."),
       ("H4", "La colinealidad favorece a Ridge, Lasso y PCR", "med", "Ridge y Lasso mejoran a MCO; PCR no."),
       ("H5", "Solo parte de lo que elige Lasso es estable", "ok", "Solo 35 de 157 variables de Lasso son estables.")]


# ============================================================================ componentes
def md(s):
    """**negrita** → <b>, para texto dentro de bloques HTML (donde Markdown no se procesa)."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


@contextmanager
def card(titulo, tag=None):
    with st.container(key=f"card_{next(CNT)}"):
        t = f'<span class="tag">{tag}</span>' if tag else ""
        st.markdown(f'<div class="card-h"><b>{titulo}</b>{t}</div>', unsafe_allow_html=True)
        yield


def cabecera(titulo, sub):
    i = NOMBRES.index(st.session_state.pagina)
    puntos = "".join(f'<i class="{"now" if j == i else "on" if j < i else ""}"></i>' for j in range(1, len(NOMBRES)))
    lugar = "Vista general" if i == 0 else f"Sección {i} de {len(NOMBRES) - 1}"
    c = st.columns([5, 1.15, 1.3], vertical_alignment="center")
    c[0].markdown(f'<div class="ph-t">{titulo}</div><div class="ph-s">{sub}</div><div class="dots">{puntos}<span>{lugar}</span></div>',
                  unsafe_allow_html=True)
    c[1].button("← Anterior", on_click=mover, args=(-1,), disabled=i == 0, key="nav_prev", width="stretch")
    c[2].button("Siguiente →", on_click=mover, args=(1,), disabled=i == len(NOMBRES) - 1, key="nav_next", width="stretch")
    st.write("")


def kpis(items):
    cols = st.columns([1.45] + [1] * (len(items) - 1), gap="medium")
    for i, (c, (v, l)) in enumerate(zip(cols, items)):
        sm_ = " sm" if len(v) > (9 if i == 0 else 12) else ""
        if i == 0:
            c.markdown(f'<div class="hero"><div class="hero-l">{l}</div><div class="hero-v{sm_}">{v}</div></div>', unsafe_allow_html=True)
        else:
            c.markdown(f'<div class="kpi"><div class="kpi-v{sm_}">{v}</div><div class="kpi-l">{l}</div></div>', unsafe_allow_html=True)


def tarjeta(titulo, cuerpo, icono, oscura=False, cierre=None, etq="Decisión"):
    d = f'<div class="rc-d"><em>{etq}</em>{md(cierre)}</div>' if cierre else ""
    st.markdown(f'<div class="rc{" dark" if oscura else ""}"><div class="rc-h"><span class="tile">{SVG[icono]}</span>'
                f'<b>{titulo}</b></div><div class="rc-b">{md(cuerpo)}{d}</div></div>', unsafe_allow_html=True)


def historia(hicimos, obtuvimos, significa, decidimos):
    tarjeta("Qué hicimos", hicimos, "hice")
    tarjeta("Qué obtuvimos", obtuvimos, "obtuve")
    tarjeta("Qué significa", significa, "significa", oscura=True, cierre=decidimos)


def mover(delta):
    i = NOMBRES.index(st.session_state.pagina) + delta
    st.session_state.pagina = NOMBRES[max(0, min(len(NOMBRES) - 1, i))]


def ir(nombre):
    st.session_state.pagina = nombre


def cuerpo():
    return st.columns([2.3, 1], gap="large")


@st.cache_data
def tabla(celda, k):
    return pd.read_csv(RES / f"c{celda:03d}_{k}.csv", index_col=0)


def img(celda, k):
    st.image(str(RES / f"c{celda:03d}_{k}.png"), width="stretch")


@st.cache_data
def datos():
    return pd.read_csv(DATOS / "ames_limpio.csv", index_col="Id")


def usd(v):
    return f"${v:,.0f}"


def mostrar_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


# ============================================================================ modelos en vivo
@st.cache_resource
def m_slr():
    return smf.ols("LogPrice ~ GLA100", datos()).fit()


@st.cache_resource
def m_multi():
    return smf.ols("LogPrice ~ " + " + ".join(CURATED), datos()).fit()


@st.cache_resource
def m_barrio():
    return smf.ols('LogPrice ~ GLA100 + C(Neighborhood, Treatment(reference="NAmes"))', datos()).fit()


@st.cache_data
def coef_estandarizados():
    d = datos()
    Xs = (d[CURATED] - d[CURATED].mean()) / d[CURATED].std()
    r = sm.OLS(d.LogPrice, sm.add_constant(Xs)).fit()
    ci = r.conf_int().drop("const")
    return pd.DataFrame({"coef": r.params.drop("const"), "lo": ci[0], "hi": ci[1], "p": r.pvalues.drop("const")})


@st.cache_data
def vifs():
    X = sm.add_constant(datos()[CURATED].astype(float))
    return pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])], index=CURATED).sort_values()


@st.cache_data
def curva_cv_polinomio():
    d = datos()
    x, y = d.Age10.to_numpy(), d.LogPrice.to_numpy()
    base = lambda x_, g, lo, hi: cheb.chebvander(2 * (x_ - lo) / (hi - lo) - 1, g)
    filas = []
    for g in range(1, 9):
        A = base(x, g, x.min(), x.max())
        b = np.linalg.lstsq(A, y, rcond=None)[0]
        err = []
        for tr, te in KFold(10, shuffle=True, random_state=1).split(x):
            lo, hi = x[tr].min(), x[tr].max()
            bt = np.linalg.lstsq(base(x[tr], g, lo, hi), y[tr], rcond=None)[0]
            err.append(np.mean((y[te] - base(x[te], g, lo, hi) @ bt) ** 2))
        filas.append({"grado": g, "train": np.mean((y - A @ b) ** 2), "cv": np.mean(err)})
    return pd.DataFrame(filas).set_index("grado")


@st.cache_data
def particion():
    z = np.load(DATOS / "particion.npz")
    return {k: z[k] for k in z.files}


@st.cache_data
def trayectorias():
    p = particion()
    al_l, co_l, _ = lasso_path(p["Z_tr"], p["y_tr"])
    al_r = np.logspace(-2, 5, 100)
    co_r = np.array([Ridge(alpha=a).fit(p["Z_tr"], p["y_tr"]).coef_ for a in al_r]).T
    return al_l, co_l, al_r, co_r


@st.cache_data
def bootstrap_coef(B, semilla):
    d = datos()
    Xs = ((d[CURATED] - d[CURATED].mean()) / d[CURATED].std()).to_numpy()
    y = d.LogPrice.to_numpy()
    A = np.column_stack([np.ones(len(Xs)), Xs])
    r = np.random.default_rng(semilla)
    out = np.empty((B, A.shape[1]))
    for b in range(B):
        i = r.integers(0, len(y), len(y))
        Ai = A[i]
        out[b] = np.linalg.solve(Ai.T @ Ai, Ai.T @ y[i])
    cl = sm.OLS(y, A).fit()
    return out, cl.params, cl.bse, cl.conf_int()


# ============================================================================ widgets
@st.fragment
def w_simple():
    d, m = datos(), m_slr()
    area = st.slider("Superficie habitable (pies²)", int(d.GrLivArea.min()), int(d.GrLivArea.max()), 1500, step=50, key="slr_area")
    pr = m.get_prediction(pd.DataFrame({"GLA100": [area / 100]})).summary_frame(alpha=.05).iloc[0]
    c = st.columns(3)
    c[0].metric("Precio típico", usd(np.exp(pr["mean"])))
    c[1].metric("IC 95 % del típico", f"{usd(np.exp(pr.mean_ci_lower))} – {usd(np.exp(pr.mean_ci_upper))}")
    c[2].metric("IP 95 % de UNA casa", f"{usd(np.exp(pr.obs_ci_lower))} – {usd(np.exp(pr.obs_ci_upper))}")
    g = pd.DataFrame({"GLA100": np.linspace(d.GLA100.min(), d.GLA100.max(), 100)})
    sf = m.get_prediction(g).summary_frame()
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.scatter(d.GrLivArea, d.SalePrice / 1000, s=6, alpha=.25, color="gray")
    ax.fill_between(g.GLA100 * 100, np.exp(sf.obs_ci_lower) / 1000, np.exp(sf.obs_ci_upper) / 1000, alpha=.18, color=PINK, label="IP 95 % (una casa)")
    ax.fill_between(g.GLA100 * 100, np.exp(sf.mean_ci_lower) / 1000, np.exp(sf.mean_ci_upper) / 1000, alpha=.7, color=CORAL, label="IC 95 % (precio típico)")
    ax.plot(g.GLA100 * 100, np.exp(sf["mean"]) / 1000, color=INK, lw=2)
    ax.axvline(area, color="k", ls="--", lw=1)
    ax.set(xlabel="Superficie habitable (pies²)", ylabel="Precio (miles de USD)"); ax.legend(fontsize=8)
    mostrar_fig(fig)


@st.fragment
def w_calculadora():
    d, m = datos(), m_multi()
    v = d[CURATED].median().to_dict()
    c = st.columns(3)
    v["OverallQual"] = c[0].slider("Calidad general (1–10)", 1, 10, int(v["OverallQual"]), key="k_oq")
    v["GrLivArea"] = c[1].slider("Superficie habitable (pies²)", 400, 4000, int(v["GrLivArea"]), step=50, key="k_gla")
    v["TotalBsmtSF"] = c[2].slider("Sótano (pies²)", 0, 3000, int(v["TotalBsmtSF"]), step=50, key="k_bs")
    c = st.columns(3)
    v["GarageCars"] = c[0].slider("Cochera (autos)", 0, 4, int(v["GarageCars"]), key="k_gc")
    v["HouseAge"] = c[1].slider("Antigüedad (años)", 0, 140, int(v["HouseAge"]), key="k_ha")
    v["CentralAir"] = int(c[2].toggle("Aire acondicionado central", value=True, key="k_ca"))
    pr = m.get_prediction(pd.DataFrame([v])[CURATED]).summary_frame(alpha=.05).iloc[0]
    c = st.columns(2)
    c[0].metric("Precio estimado (mediana)", usd(np.exp(pr["mean"])))
    c[1].metric("Intervalo de predicción 95 %", f"{usd(np.exp(pr.obs_ci_lower))} – {usd(np.exp(pr.obs_ci_upper))}")
    st.caption("Las demás variables están en la mediana de Ames.")


@st.fragment
def w_curva():
    d, cv = datos(), curva_cv_polinomio()
    g = st.slider("Grado del polinomio en la antigüedad", 1, 8, 1, key="curva_g")
    x, y = d.Age10.to_numpy(), d.LogPrice.to_numpy()
    lo, hi = x.min(), x.max()
    base = lambda x_, gr: cheb.chebvander(2 * (x_ - lo) / (hi - lo) - 1, gr)
    u = np.linspace(lo, hi, 300)
    curva = lambda gr: base(u, gr) @ np.linalg.lstsq(base(x, gr), y, rcond=None)[0]
    c = st.columns([3, 1])
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.scatter(d.HouseAge, d.LogPrice, s=6, alpha=.25, color="gray")
    ax.plot(u * 10, curva(1), color="#B3AEA4", lw=1.5, ls="--", label="recta")
    ax.plot(u * 10, curva(g), color=PINK, lw=2.8, label=f"grado {g}")
    ax.set(xlabel="Antigüedad (años)", ylabel="log(precio)", ylim=(10.3, 13.4)); ax.legend(fontsize=8)
    with c[0]:
        mostrar_fig(fig)
    c[1].metric("R²", f"{1 - cv.loc[g, 'train'] / np.var(y):.3f}")
    c[1].caption("El salto está entre grado 1 y 2; después la curva casi no cambia.")


@st.fragment
def w_cv():
    cv = curva_cv_polinomio()
    g = st.slider("Grado del polinomio", 1, 8, 2, key="cv_g")
    fig, ax = plt.subplots(figsize=(7.5, 3.1))
    ax.plot(cv.index, cv["train"], "o-", color=PINK, label="error de entrenamiento")
    ax.plot(cv.index, cv["cv"], "o-", color=CORAL, label="error de validación cruzada")
    ax.axvline(g, color=INK, ls="--", lw=1)
    ax.set(xlabel="Grado", ylabel="MSE"); ax.legend(fontsize=8)
    mostrar_fig(fig)
    c = st.columns(2)
    c[0].metric("MSE entrenamiento", f"{cv.loc[g, 'train']:.4f}")
    c[1].metric("MSE validación cruzada", f"{cv.loc[g, 'cv']:.4f}")


@st.fragment
def w_subconjunto():
    sel = tabla(70, 0)
    n = st.slider("Variables en el modelo", 1, 18, 11, key="sub_n")
    ahora = set(sel.columns[sel.loc[n].eq("*")])
    antes = set(sel.columns[sel.loc[n - 1].eq("*")]) if n > 1 else set()
    elegido = {15: "R² ajustado y CV (mínimo)", 13: "Cp de Mallows", 11: "BIC", 8: "CV con regla 1-SE"}.get(n)
    if elegido:
        st.success(f"Tamaño elegido por: **{elegido}**")
    st.markdown("**Entra:** " + (", ".join(sorted(ahora - antes)) or "—") + "  \n**Sale:** " + (", ".join(sorted(antes - ahora)) or "—"))
    st.markdown("**Incluidas:** " + ", ".join(v for v in sel.columns if v in ahora))


@st.fragment
def w_barrio():
    d, m = datos(), m_barrio()
    barrios = sorted(d.Neighborhood.unique())
    a = st.selectbox("Barrio A", barrios, index=barrios.index("NAmes"), key="nb_a")
    b = st.selectbox("Barrio B", barrios, index=barrios.index("NridgHt") if "NridgHt" in barrios else 0, key="nb_b")
    area = st.slider("Superficie (pies²)", 600, 3500, 1500, step=50, key="nb_area")
    p = lambda n: float(np.exp(m.predict(pd.DataFrame({"GLA100": [area / 100], "Neighborhood": [n]}))[0]))
    pa, pb = p(a), p(b)
    c = st.columns(3)
    c[0].metric(a, usd(pa)); c[1].metric(b, usd(pb)); c[2].metric("B vs A", f"{(pb / pa - 1) * 100:+.0f} %")


@st.fragment
def w_regularizacion():
    p = particion()
    nombres = p["nombres"]
    al_l, co_l, al_r, co_r = trayectorias()
    met = st.radio("Método", ["Lasso", "Ridge"], horizontal=True, key="reg_met")
    cfg = {"Lasso": dict(rango=(-4.0, 0.0), cv=np.log10(0.00391), uno=np.log10(0.00903)),
           "Ridge": dict(rango=(-2.0, 5.0), cv=np.log10(52.7), uno=None)}[met]
    k = f"reg_{met}"
    st.session_state.setdefault(k, float(cfg["cv"]))
    c = st.columns([1, 1, 3])
    c[0].button("α del CV", on_click=lambda: st.session_state.update({k: float(cfg["cv"])}), key=f"b1_{met}")
    if cfg["uno"] is not None:
        c[1].button("α 1-SE", on_click=lambda: st.session_state.update({k: float(cfg["uno"])}), key=f"b2_{met}")
    la = c[2].slider("log10(α): más a la derecha = más penalización", cfg["rango"][0], cfg["rango"][1], step=0.01, key=k)
    a = 10 ** la
    mod = (Lasso(alpha=a, max_iter=50000) if met == "Lasso" else Ridge(alpha=a)).fit(p["Z_tr"], p["y_tr"])
    rm = lambda Z, y: float(np.sqrt(np.mean((y - mod.predict(Z)) ** 2)))
    coef = pd.Series(mod.coef_, index=nombres)
    m_ = st.columns(3)
    m_[0].metric("Variables ≠ 0 (de 157)", int((coef.abs() > 1e-10).sum()))
    m_[1].metric("RMSE entrenamiento", f"{rm(p['Z_tr'], p['y_tr']):.3f}")
    m_[2].metric("RMSE prueba", f"{rm(p['Z_te'], p['y_te']):.3f}")
    al, co = (al_l, co_l) if met == "Lasso" else (al_r, co_r)
    top = pd.Series(np.abs(co)[:, np.argmin(np.abs(np.log10(al) - cfg["cv"]))], index=nombres).nlargest(6).index
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7), gridspec_kw={"width_ratios": [1.15, 1]})
    for j, v in enumerate(nombres):
        dest = v in top
        ax[0].plot(np.log10(al), co[j], lw=1.8 if dest else .5, alpha=1 if dest else .4, color=None if dest else "gray", label=v if dest else None)
    ax[0].axvline(la, color=PINK, ls="--"); ax[0].axhline(0, c="k", lw=.6)
    ax[0].set(xlabel="log10(α)", ylabel="Coeficiente estandarizado", title="Trayectoria de los coeficientes"); ax[0].legend(fontsize=6.5, ncol=2)
    t = coef.reindex(coef.abs().nlargest(10).index)[::-1]
    ax[1].barh(t.index, t.values, color=np.where(t.values > 0, CORAL, PINK))
    ax[1].set(xlabel="Coeficiente", title="10 más grandes con este α"); ax[1].tick_params(axis="y", labelsize=7.5)
    plt.tight_layout(); mostrar_fig(fig)
    st.caption("En el notebook α se elige con CV dentro del entrenamiento; aquí el RMSE de prueba solo ilustra el efecto.")


@st.fragment
def w_bootstrap():
    d = datos()
    st.session_state.setdefault("boot_seed", 1)
    c = st.columns([2, 2, 1])
    var = c[0].selectbox("Coeficiente", CURATED, index=CURATED.index("OpenPorchSF"), key="boot_var")
    B = c[1].select_slider("Remuestreos B", [50, 100, 200, 500, 1000, 2000, 3000], value=2000, key="boot_B")
    c[2].write(""); c[2].write("")
    c[2].button("🎲 Remuestrear", on_click=lambda: st.session_state.update(boot_seed=st.session_state.boot_seed + 1))
    out, pcl, secl, icl = bootstrap_coef(B, st.session_state.boot_seed)
    j = CURATED.index(var) + 1
    ic_b = np.percentile(out[:, j], [2.5, 97.5])
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    ax.hist(out[:, j], bins=40, color=GRIS, alpha=.85, edgecolor="white")
    ax.axvline(pcl[j], color="k", lw=1.4, label="estimación MCO")
    for v_, col, lab in [(ic_b, PINK, "IC bootstrap"), (icl[j], CORAL, "IC clásico")]:
        ax.axvline(v_[0], color=col, ls="--", lw=2, label=lab); ax.axvline(v_[1], color=col, ls="--", lw=2)
    ax.set(xlabel=f"Coeficiente de {var} (por desviación estándar)", ylabel="Frecuencia"); ax.legend(fontsize=8)
    mostrar_fig(fig)
    m = st.columns(3)
    m[0].metric("EE clásico", f"{secl[j]:.4f}")
    m[1].metric("EE bootstrap", f"{out[:, j].std(ddof=1):.4f}", f"{out[:, j].std(ddof=1) / secl[j]:.2f}× el clásico", delta_color="off")
    r = np.random.default_rng(st.session_state.boot_seed).integers(0, len(d), len(d))
    m[2].metric("Casas distintas en 1 remuestreo", f"{len(np.unique(r)) / len(d):.0%}", help="Con reemplazo entra en promedio ≈ 63.2 % de las casas.")



# ============================================================================ secciones
RUTA = [
    ("1 · Problema y datos", "Limpieza y exploración de 1,460 casas", "Precio asimétrico → modelar **log(precio)**; 2 casas atípicas fuera"),
    ("2 · Regresión", "Regresión simple y múltiple", "R² de **0.53** a **0.90** con 18 variables"),
    ("3 · Más allá de la recta", "Curvas, splines, interacción y barrio", "Solo la antigüedad es curva; el barrio sube el R² a **0.75**"),
    ("4 · Validación y selección", "Validación cruzada y mejor subconjunto", "Los criterios eligen de **8 a 15** variables (BIC: 11)"),
    ("5 · Ridge y Lasso", "Regularización con 157 columnas", "Error de prueba **0.130 → 0.119**; Lasso anula 93"),
    ("6 · PCA y PCR", "Componentes principales para predecir", "PCR = MCO (**0.1296**): comprimir no mejora"),
    ("7 · Bootstrap", "2,000 remuestreos de las 1,458 casas", "Solo **35 de 157** variables de Lasso son estables"),
    ("8 · Resultado final", "Comparación en la partición de prueba", "Lasso gana **6 de 10** particiones · error **12.6 %**"),
]


def pag_resumen():
    cabecera("Resumen del proyecto", "¿Qué determina el precio de una vivienda? · Ames, Iowa · 2006–2010")
    kpis([("12.6 %", "error típico del mejor modelo (Lasso)"), ("1,458", "casas analizadas"),
          ("0.53 → 0.90", "R² · regresión simple → múltiple"), ("35 de 157", "variables estables según bootstrap")])
    L, R = cuerpo()
    with L:
        st.markdown('<div class="sec">Ruta del proyecto: qué hicimos y qué obtuvimos</div>', unsafe_allow_html=True)
        for i, (n, h, o) in enumerate(RUTA, 1):
            with st.container(key=f"row_{i}"):
                c = st.columns([0.45, 2.2, 3, 0.8], vertical_alignment="center")
                c[0].markdown(f'<div class="num">{i}</div>', unsafe_allow_html=True)
                c[1].markdown(f'<div class="r-t">{n.split(" · ", 1)[1]}</div><div class="r-h">{h}</div>', unsafe_allow_html=True)
                c[2].markdown(f'<div class="r-o">{md(o)}</div>', unsafe_allow_html=True)
                c[3].button("Ver", key=f"ver_{i}", on_click=ir, args=(n,), width="stretch")
    with R:
        tarjeta("La pregunta", "**¿Qué características determinan el precio de venta y qué tan bien puede predecirse?**<br>"
                "Comparamos modelos de la materia con un mismo protocolo.<br><br>"
                '<span class="chip">Entrenamiento 50 %</span><span class="chip">Prueba 50 %</span><span class="chip">CV de 10 pliegues</span>', "pregunta")
        tarjeta("Conclusión", "**Predecir:** Lasso (mínimo), error típico 12.6 %.<br>**Interpretar:** bloque curado o subconjunto por BIC, ≈ 14.4 %.",
                "significa", oscura=True, cierre="Asociaciones, no causas · una sola ciudad · los valores p tras seleccionar son optimistas.", etq="Limitaciones")


def pag_problema():
    cabecera("Problema y datos", "Pregunta, hipótesis y preparación de los datos")
    kpis([("1,458", "casas analizadas (de 1,460)"), ("157", "columnas explicativas (de 79 variables originales)"), ("$163,000", "precio mediano")])
    d = datos()
    L, R = cuerpo()
    with L:
        with card("Pregunta e hipótesis"):
            st.markdown("**¿Qué características determinan el precio de venta y qué tan bien puede predecirse?**")
            for k, t, _, _ in HIP:
                st.markdown(f'<div class="hrow"><span class="chip">{k}</span><div class="hrow-t">{t}</div></div>', unsafe_allow_html=True)
        with card("Los datos"):
            t = st.tabs(["El precio es asimétrico → log", "Qué se asocia con el precio", "Limpieza de atípicas"])
            with t[0]:
                fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.2))
                ax[0].hist(d.SalePrice / 1000, bins=35, color=PINK, edgecolor="white"); ax[0].set(title=f"Precio (asimetría {d.SalePrice.skew():.2f})", xlabel="miles de USD")
                ax[1].hist(d.LogPrice, bins=35, color=CORAL, edgecolor="white"); ax[1].set(title=f"log(precio) ({d.LogPrice.skew():.2f})", xlabel="log(USD)")
                ax[0].set_yticks([]); ax[1].set_yticks([]); plt.tight_layout(); mostrar_fig(fig)
            with t[1]:
                r = d[CURATED].corrwith(d.LogPrice)
                r = r.reindex(r.abs().nlargest(8).index)[::-1]
                fig, ax = plt.subplots(figsize=(7.5, 3.2))
                ax.barh(r.index, r.values, color=np.where(r.values > 0, CORAL, PINK)); ax.set(xlabel="Correlación con log(precio)")
                plt.tight_layout(); mostrar_fig(fig)
            with t[2]:
                img(11, 0)
    with R:
        historia("Depuramos 1,460 casas × 79 variables: quitamos 12 casi constantes y 2 casas atípicas, y armamos dos bloques: "
                 "**18 variables curadas** (interpretar) y **157 columnas** (predecir).",
                 "El precio es muy asimétrico (**1.88**); con log(precio) baja a **0.12**. Varias variables se parecen entre sí.",
                 "El modelo lineal funciona mejor con errores parecidos en todo el rango de precios, y el log lo logra. "
                 "Además, cada coeficiente se lee como un cambio porcentual aproximado.",
                 "Modelar log(precio), quitar 2 atípicas y comparar todos los modelos con un protocolo común.")


def pag_regresion():
    cabecera("Regresión simple y múltiple", "Punto de partida y primeras señales")
    kpis([("0.526", "R² · solo superficie"), ("0.764", "R² · + calidad general"), ("0.900", "R² · 18 variables")])
    L, R = cuerpo()
    with L:
        with card("Predice el precio", tag="Interactivo"):
            t = st.tabs(["Simple: IC vs. IP", "Múltiple: calculadora"])
            with t[0]:
                w_simple()
            with t[1]:
                w_calculadora()
        with card("Qué dicen los modelos"):
            t = st.tabs(["¿Qué pesa más?", "Colinealidad (VIF)", "Modelos lado a lado"])
            with t[0]:
                ce = coef_estandarizados().sort_values("coef")
                sig = ce.p < .05
                fig, ax = plt.subplots(figsize=(7.5, 4.6))
                ax.errorbar(ce.coef, range(len(ce)), xerr=[ce.coef - ce.lo, ce.hi - ce.coef], fmt="none", ecolor="#B3AEA4", capsize=2)
                ax.scatter(ce.coef, range(len(ce)), c=np.where(sig, CORAL, PINK), s=40, zorder=3)
                ax.axvline(0, color="k", lw=.8); ax.set_yticks(range(len(ce))); ax.set_yticklabels(ce.index, fontsize=8)
                ax.set(xlabel="Efecto de +1 desviación estándar sobre log(precio), IC 95 %"); plt.tight_layout(); mostrar_fig(fig)
                st.caption("Rosa = no significativa al 5 %: FullBath, TotRmsAbvGrd, OpenPorchSF.")
            with t[1]:
                v = vifs()
                fig, ax = plt.subplots(figsize=(7.5, 4.2))
                ax.barh(v.index, v.values, color=np.where(v.values > 5, PINK, CORAL)); ax.axvline(5, color=INK, ls="--", lw=1)
                ax.set(xlabel="Factor de inflación de la varianza (regla práctica: > 5 preocupa)"); ax.tick_params(axis="y", labelsize=7.5)
                plt.tight_layout(); mostrar_fig(fig)
            with t[2]:
                tb = tabla(27, 1)[["k (predictores)", "R²", "R² ajust.", "RSE"]]
                st.dataframe(tb.style.format({"k (predictores)": "{:.0f}", "R²": "{:.3f}", "R² ajust.": "{:.3f}", "RSE": "{:.3f}"}), width="stretch")
                st.caption("RSE en escala log: 0.127 ≈ 13 % de error típico dentro de la muestra.")
    with R:
        historia("Ajustamos una regresión simple (solo superficie), le sumamos la calidad general y después 18 variables elegidas a mano.",
                 "El R² sube de **0.53** a **0.76** y a **0.90**. Tres variables no aportan y cochera y superficie tienen VIF > 5.",
                 "Agregar variables explica más, pero algunas se repiten entre sí (colinealidad) y el efecto de cada una se estima peor.",
                 "No basta con agregar variables: hay que decidir cuántas y cómo → selección y regularización.")


def pag_forma():
    cabecera("Más allá de la recta", "No linealidad, splines, interacción y barrio")
    kpis([("0.345 → 0.406", "R² de la antigüedad con grado 2"), ("+0.016", "R² que gana la interacción"), ("0.53 → 0.75", "R² al añadir el barrio")])
    L, R = cuerpo()
    with L:
        with card("Cuatro preguntas, cuatro respuestas", tag="Interactivo"):
            t = st.tabs(["¿La antigüedad es curva?", "¿Más flexibilidad?", "¿Interacción con el aire?", "¿Importa el barrio?"])
            with t[0]:
                w_curva()
            with t[1]:
                c = st.columns([1.3, 1])
                with c[0]:
                    img(55, 1)
                with c[1]:
                    r = tabla(64, 0)["RMSE CV (media)"].sort_values(ascending=False)
                    fig, ax = plt.subplots(figsize=(5, 3.4))
                    ax.scatter(r.values, range(len(r)), color=CORAL, s=70, zorder=3); ax.set_yticks(range(len(r))); ax.set_yticklabels(r.index, fontsize=8)
                    ax.set(xlabel="RMSE de validación cruzada", xlim=(.30, .33)); plt.tight_layout(); mostrar_fig(fig)
            with t[2]:
                c = st.columns([1.5, 1])
                with c[0]:
                    img(41, 0)
                with c[1]:
                    st.metric("Prueba F de la interacción", "36.5", "p < 0.001", delta_color="off")
                    st.metric("R² sin → con interacción", "0.364 → 0.380")
                    st.metric("Casas sin aire central", "95 de 1,458")
            with t[3]:
                w_barrio()
                img(43, 1)
    with R:
        historia("Probamos cuatro ideas: una curva en la antigüedad, splines, la interacción antigüedad × aire central y el efecto del barrio.",
                 "Solo la **antigüedad** es curva (grado 2); los splines no mejoran; la interacción suma **+0.016** de R²; el **barrio** lleva el R² de **0.53 a 0.75**.",
                 "Algo puede ser estadísticamente significativo y aun así pequeño: la interacción lo es (F = 36.5) pero casi no cambia las predicciones. El barrio sí.",
                 "Conservar el término cuadrático en la antigüedad; la interacción queda como ejemplo de significancia ≠ relevancia práctica.")


def pag_validacion():
    cabecera("Validación cruzada y selección de variables", "Cómo elegir sin engañarnos")
    kpis([("729 / 729", "entrenamiento / prueba"), ("262,143", "modelos evaluados en 0.5 s"), ("11 · 8", "variables: BIC · CV con 1-SE")])
    L, R = cuerpo()
    with L:
        with card("Elegir el modelo", tag="Interactivo"):
            t = st.tabs(["Entrenamiento vs. validación", "Mejor modelo de cada tamaño", "¿Qué tamaño elige cada criterio?"])
            with t[0]:
                w_cv()
            with t[1]:
                w_subconjunto()
            with t[2]:
                c = st.columns([1.5, 1])
                with c[0]:
                    img(69, 1)
                with c[1]:
                    st.table(pd.DataFrame({"Criterio": ["R² ajustado", "Cp de Mallows", "BIC", "CV (mínimo)", "CV (1-SE)"], "Variables": [15, 13, 11, 15, 8]}).set_index("Criterio"))
                    st.caption("Forward queda hasta +10.6 % en RSS sobre el óptimo; backward, +4.7 %.")
    with R:
        historia("Dividimos las casas en 729 / 729, usamos validación cruzada de 10 pliegues y evaluamos los 262,143 subconjuntos posibles con 4 criterios.",
                 "El error de entrenamiento siempre baja; el de validación se aplana. Los criterios eligen de **8 a 15** variables (BIC: **11**).",
                 "Un modelo que se ajusta de más a los datos que ya vio predice peor los nuevos. La validación cruzada mide esa diferencia y la regla 1-SE prefiere el modelo más simple que rinde casi igual.",
                 "Decidir con validación cruzada y usar la regla 1-SE o el BIC cuando importa la sencillez.")


def pag_regularizacion():
    cabecera("Regularización: Ridge y Lasso", "157 columnas, muchas colineales")
    kpis([("0.130 → 0.119", "RMSE de prueba · MCO → Lasso"), ("93 de 157", "coeficientes que Lasso lleva a cero"), ("64 · 44", "variables con λ mínimo · regla 1-SE")])
    L, R = cuerpo()
    with L:
        with card("Mueve la penalización", tag="Interactivo"):
            w_regularizacion()
        with card("Error de prueba por método"):
            r = tabla(86, 0)["RMSE prueba"].drop("Solo intercepto (referencia)").sort_values(ascending=False)
            fig, ax = plt.subplots(figsize=(7.5, 3.3))
            ax.scatter(r.values, range(len(r)), color=np.where(r.index == "Lasso (min)", CORAL, GRIS), s=90, zorder=3)
            ax.set_yticks(range(len(r))); ax.set_yticklabels(r.index, fontsize=8.5); ax.set(xlabel="RMSE de prueba (log)", xlim=(.115, .135))
            plt.tight_layout(); mostrar_fig(fig)
            st.caption("MCO sin penalizar 0.130 · Ridge 0.125 · Lasso 0.119.")
    with R:
        historia("Penalizamos los coeficientes de las 157 columnas con Ridge y Lasso y elegimos la penalización α por validación cruzada.",
                 "RMSE de prueba: MCO **0.130**, Ridge **0.125**, Lasso **0.119**. Lasso lleva **93 de 157** coeficientes a cero.",
                 "Con variables muy parecidas entre sí, encoger los coeficientes estabiliza el modelo; Lasso además descarta las que sobran.",
                 "Elegir α por validación cruzada y quedarnos con Lasso (λ mínimo) para predecir.")


def pag_pca():
    cabecera("Componentes principales y PCR", "¿Resumir las variables ayuda a predecir?")
    kpis([("26 %", "de la varianza en PC1"), ("10 · 15", "componentes: Kaiser · 80 % de varianza"), ("M = 157", "PCR elige todas = MCO")])
    L, R = cuerpo()
    with L:
        with card("De PCA a regresión por componentes"):
            t = st.tabs(["¿Cuántas componentes?", "¿Qué significan?", "PCR contra MCO"])
            with t[0]:
                c = st.columns([1.3, 1])
                with c[0]:
                    img(95, 1)
                with c[1]:
                    st.metric("Con covarianzas, PC1", "62.4 %", help="Domina la variable de mayor escala.")
                    st.metric("Con correlaciones, PC1", "26.1 %")
                    st.metric("Correlación PC1 – log(precio)", "0.915")
            with t[1]:
                c = st.columns([1, 1.4])
                with c[0]:
                    img(97, 0)
                with c[1]:
                    img(97, 1)
            with t[2]:
                c = st.columns([1.4, 1])
                with c[0]:
                    img(99, 0)
                with c[1]:
                    st.metric("RMSE de prueba · PCR (M = 157)", "0.1296")
                    st.metric("RMSE de prueba · MCO (157 columnas)", "0.1296")
    with R:
        historia("Resumimos las variables en componentes principales y las usamos para predecir (PCR).",
                 "PC1 explica **26 %** de la varianza y resume «tamaño y calidad» (correlación **0.915** con log(precio)). La validación cruzada pide las **157** componentes: PCR = MCO.",
                 "PCA sirve para entender la estructura de los datos, pero en este problema comprimirlos no mejora la predicción.",
                 "PCA para explicar; para predecir, Lasso.")


def pag_bootstrap():
    cabecera("Bootstrap: incertidumbre y estabilidad", "Extensión del curso")
    kpis([("2,000", "remuestreos de las 1,458 casas"), ("1.5×", "error estándar bootstrap vs. clásico (OpenPorchSF)"), ("35 de 157", "variables estables en ≥ 90 % de remuestreos")])
    L, R = cuerpo()
    with L:
        with card("Bootstrap en vivo", tag="Interactivo"):
            w_bootstrap()
        with card("¿Qué tan estable es lo que elige Lasso?"):
            img(105, 1)
            m = st.columns(3)
            m[0].metric("≥ 90 %", 35); m[1].metric("≥ 50 %", 60); m[2].metric("< 50 %", 97)
    with R:
        historia("Remuestreamos 2,000 veces las 1,458 casas para medir la incertidumbre de los coeficientes y la estabilidad de lo que elige Lasso.",
                 "El IC bootstrap coincide con el clásico salvo en **2** coeficientes. Solo **35 de 157** variables aparecen en ≥ 90 % de los remuestreos.",
                 "Lasso elige un conjunto un poco distinto en cada muestra: la lista de variables elegidas es una foto, no la verdad. Las estables son la lista confiable.",
                 "No interpretar «las variables que Lasso eligió» como únicas; confiar en las estables.")


def pag_final():
    cabecera("Resultado final y conclusiones", "Comparación en la partición de prueba")
    kpis([("12.6 %", "error típico · Lasso (mínimo)"), ("13.8 %", "MCO con 157 variables"), ("32 %", "regresión simple"), ("48 %", "solo el promedio")])
    L, R = cuerpo()
    with L:
        with card("Error de prueba con intervalo bootstrap 95 %", tag="Interactivo"):
            t = tabla(110, 1).reset_index().rename(columns={"index": "modelo"})
            t.columns = ["modelo", "RMSE", "inf", "sup", "delta", "dinf", "dsup", "distinto"]
            todos = st.toggle("Incluir referencias (regresión simple y solo el promedio)", value=False, key="cmp_refs")
            claves = ["Lasso (mínimo)", "Lasso adaptativo", "Ridge", "MCO completo (157)", "MCO curado (18)", "Mejor subconjunto (BIC)"]
            if todos:
                claves += ["Regresión simple (GrLivArea)", "Solo intercepto (referencia)"]
            t = t[t.modelo.isin(claves)].copy()
            for col in ("RMSE", "inf", "sup"):
                t[col] = (np.exp(t[col]) - 1) * 100
            t["estado"] = np.where(t.distinto.str.contains("mejor"), "El mejor", np.where(t.distinto == "no", "No distinguible del mejor", "Peor que el mejor"))
            base = alt.Chart(t).encode(y=alt.Y("modelo:N", sort=None, title=None))
            rango = base.mark_rule(strokeWidth=3).encode(x=alt.X("inf:Q", title="Error típico (% del precio)", scale=alt.Scale(zero=False)), x2="sup:Q")
            punto = base.mark_point(filled=True, size=130, opacity=1).encode(
                x="RMSE:Q", color=alt.Color("estado:N", title=None, scale=alt.Scale(domain=["El mejor", "No distinguible del mejor", "Peor que el mejor"], range=[CORAL, PINK, INK])),
                tooltip=["modelo", alt.Tooltip("RMSE:Q", title="error %", format=".1f")])
            st.altair_chart((rango + punto).properties(height=260), width="stretch")
        with card("Conclusiones por hipótesis"):
            for k, t_, cls, c_ in HIP:
                st.markdown(f'<div class="hrow"><span class="chip">{k}</span><div class="hrow-t">{t_}<small>{c_}</small></div>'
                            f'<span class="pill {cls}">{"Se cumple" if cls == "ok" else "Parcial"}</span></div>', unsafe_allow_html=True)
        with card("¿Quién gana en 10 particiones?"):
            v = tabla(113, 2)["veces mejor (de 10)"]
            v = v[v > 0][::-1]
            fig, ax = plt.subplots(figsize=(7.5, 2.6))
            ax.barh(v.index, v.values, color=[CORAL if i == "Lasso (mínimo)" else GRIS for i in v.index]); ax.set(xlabel="Veces mejor (de 10)")
            plt.tight_layout(); mostrar_fig(fig)
    with R:
        historia("Comparamos los modelos en la partición de prueba, con intervalos bootstrap del error y repitiendo con 10 particiones distintas.",
                 "Lasso (mínimo) tiene el menor error, **12.6 %**, y gana **6 de 10** particiones. El Lasso adaptativo no se distingue de él.",
                 "Un error típico de 12.6 % quiere decir que una predicción suele desviarse ≈ 13 % del precio real. Predecir e interpretar piden modelos distintos.",
                 "**Predecir:** Lasso (mínimo), 12.6 %.<br>**Interpretar:** bloque curado o subconjunto por BIC, ≈ 14.4 %.")


PAGINAS = {
    "Resumen": pag_resumen,
    "1 · Problema y datos": pag_problema,
    "2 · Regresión": pag_regresion,
    "3 · Más allá de la recta": pag_forma,
    "4 · Validación y selección": pag_validacion,
    "5 · Ridge y Lasso": pag_regularizacion,
    "6 · PCA y PCR": pag_pca,
    "7 · Bootstrap": pag_bootstrap,
    "8 · Resultado final": pag_final,
}
NOMBRES = list(PAGINAS)

with st.sidebar:
    st.markdown(f'<div class="brand"><div class="brand-i">{CASA}</div><div><div class="brand-t">Ames, Iowa</div>'
                '<div class="brand-s">Proyecto final<br>Estadística Avanzada</div></div></div>', unsafe_allow_html=True)
    st.radio("Sección", NOMBRES, label_visibility="collapsed", key="pagina", format_func=lambda n: f":material/{ICONO[n]}: {n}")

PAGINAS[st.session_state.pagina]()
