"""
Presentación (≈ 8 min) · Proyecto final de Estadística Avanzada · Ames, Iowa

Dashboard condensado: 8 secciones, una por minuto. Los resultados provienen del notebook
(`extraer_resultados.py` → carpeta `resultados/`) y los widgets usan `datos/`.

    streamlit run app.py
"""
import itertools
import json
from contextlib import contextmanager
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st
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

# paleta de la plantilla
CYAN, MAGENTA, AZUL, SLATE, CARD = "#12b5d6", "#c35fc9", "#6aa3d9", "#3b5563", "#f7f9fb"

plt.rcParams.update({"axes.grid": True, "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD,
                     "text.color": "#2f4858", "axes.labelcolor": "#2f4858", "xtick.color": "#2f4858", "ytick.color": "#2f4858",
                     "axes.edgecolor": "#9fb0bb", "font.size": 9})

# ============================================================================ estilo
st.markdown(f"""
<style>
.stApp {{ background: {SLATE}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1450px; }}
#MainMenu, footer {{ visibility: hidden; }}

/* barra lateral con degradado y menú */
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #00c8e6 0%, {AZUL} 45%, #cc66cc 100%); }}
section[data-testid="stSidebar"] * {{ color: #fff !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 0; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
    display: flex !important; width: 100% !important; margin: 0 !important; padding: .8rem .6rem !important;
    border-bottom: 1px solid rgba(255,255,255,.35); text-transform: uppercase; font-weight: 600; font-size: .78rem;
    letter-spacing: .03em; cursor: pointer; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display: none !important; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{ background: rgba(0,60,100,.45); }}
.side-t {{ font-weight: 800; font-size: 1.15rem; letter-spacing: .06em; margin: .2rem 0 .1rem 0; }}
.side-s {{ font-size: .72rem; opacity: .9; margin-bottom: .9rem; }}

/* barra superior */
.topbar {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid rgba(255,255,255,.25);
    padding: 0 .2rem .6rem .2rem; margin-bottom: 1rem; }}
.tb-t {{ color: #fff; font-weight: 700; font-size: 1.35rem; letter-spacing: .02em; }}
.tb-s {{ color: #cfe3ea; font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; }}

/* tarjetas KPI */
.kpi {{ background: {CARD}; box-shadow: 0 3px 8px rgba(0,0,0,.35); text-align: center; margin-bottom: 1rem; }}
.kpi-v {{ color: {SLATE}; font-size: 2.1rem; font-weight: 600; padding: .6rem .3rem .45rem .3rem; line-height: 1.1; }}
.kpi-l {{ color: #fff; font-size: .82rem; font-weight: 600; padding: .45rem .4rem; }}
.g0 {{ background: linear-gradient(90deg, #cc66cc, #00c8e6); }}
.g1 {{ background: linear-gradient(90deg, #00c8e6, #cc66cc); }}
.g2 {{ background: linear-gradient(90deg, #6aa3d9, #cc66cc); }}

/* tarjetas de contenido */
[class*="st-key-card_"] {{ background: {CARD}; box-shadow: 0 3px 8px rgba(0,0,0,.35); padding: 0 1rem 1rem 1rem; margin-bottom: 1rem; gap: .6rem; }}
.card-h {{ margin: 0 -1rem .3rem -1rem; padding: .55rem 1rem; color: #fff; font-weight: 600; font-size: .8rem;
    text-transform: uppercase; letter-spacing: .06em; background: linear-gradient(90deg, #c070d0, #12b5d6); }}

/* franja «vimos → decidimos» */
.dec {{ display: flex; gap: 1rem; align-items: center; background: {CARD}; box-shadow: 0 3px 8px rgba(0,0,0,.35);
    border-left: 8px solid; border-image: linear-gradient(180deg, #cc66cc, #00c8e6) 1; padding: .8rem 1.1rem; color: #2f4858; font-size: .95rem; }}
.dec > div {{ flex: 1; }}
.dec span {{ display: block; font-size: .68rem; font-weight: 800; letter-spacing: .1em; color: {MAGENTA}; }}
.dec .arr {{ flex: 0 0 auto; font-size: 1.6rem; color: {CYAN}; }}

/* pastillas y ruta */
.chip {{ display: inline-block; background: linear-gradient(90deg, #c070d0, #12b5d6); color: #fff; font-weight: 700; font-size: .75rem;
    padding: .1rem .55rem; margin-right: .5rem; }}
.hyp {{ color: #2f4858; margin: .35rem 0; font-size: .95rem; }}
.ruta {{ display: flex; flex-wrap: wrap; align-items: center; gap: .4rem; }}
.paso {{ background: #e3eaef; color: #2f4858; font-weight: 600; font-size: .8rem; padding: .4rem .7rem; }}
.paso b {{ color: {MAGENTA}; margin-right: .35rem; }}
.sep {{ color: {CYAN}; font-weight: 800; }}
.concl {{ display: flex; gap: .8rem; align-items: baseline; margin: .45rem 0; color: #2f4858; font-size: .93rem; }}
.ok, .med {{ flex: 0 0 auto; color: #fff; font-weight: 800; font-size: .78rem; padding: .1rem .5rem; }}
.ok {{ background: {CYAN}; }} .med {{ background: {MAGENTA}; }}
</style>
""", unsafe_allow_html=True)

CNT = itertools.count()


# ============================================================================ componentes
@contextmanager
def card(titulo):
    with st.container(key=f"card_{next(CNT)}"):
        st.markdown(f'<div class="card-h">{titulo}</div>', unsafe_allow_html=True)
        yield


def barra(titulo, sub):
    st.markdown(f'<div class="topbar"><div class="tb-t">{titulo}</div><div class="tb-s">{sub}</div></div>', unsafe_allow_html=True)


def kpis(items):
    for i, (c, (v, l)) in enumerate(zip(st.columns(len(items)), items)):
        c.markdown(f'<div class="kpi"><div class="kpi-v">{v}</div><div class="kpi-l g{i % 3}">{l}</div></div>', unsafe_allow_html=True)


def decision(vimos, decidimos):
    st.markdown(f'<div class="dec"><div><span>VIMOS</span>{vimos}</div><div class="arr">➜</div>'
                f'<div><span>DECIDIMOS</span>{decidimos}</div></div>', unsafe_allow_html=True)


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
    ax.fill_between(g.GLA100 * 100, np.exp(sf.obs_ci_lower) / 1000, np.exp(sf.obs_ci_upper) / 1000, alpha=.18, color=MAGENTA, label="IP 95 % (una casa)")
    ax.fill_between(g.GLA100 * 100, np.exp(sf.mean_ci_lower) / 1000, np.exp(sf.mean_ci_upper) / 1000, alpha=.7, color=CYAN, label="IC 95 % (precio típico)")
    ax.plot(g.GLA100 * 100, np.exp(sf["mean"]) / 1000, color=SLATE, lw=2)
    ax.axvline(area, color="k", ls="--", lw=1)
    ax.set(xlabel="Superficie habitable (pies²)", ylabel="Precio (miles de USD)"); ax.legend(fontsize=8)
    mostrar_fig(fig)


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
    ax.plot(u * 10, curva(1), color="#9fb0bb", lw=1.5, ls="--", label="recta")
    ax.plot(u * 10, curva(g), color=MAGENTA, lw=2.8, label=f"grado {g}")
    ax.set(xlabel="Antigüedad (años)", ylabel="log(precio)", ylim=(10.3, 13.4)); ax.legend(fontsize=8)
    with c[0]:
        mostrar_fig(fig)
    c[1].metric("R²", f"{1 - cv.loc[g, 'train'] / np.var(y):.3f}")
    c[1].caption("El salto está entre grado 1 y 2; después la curva casi no cambia.")


def w_cv():
    cv = curva_cv_polinomio()
    g = st.slider("Grado del polinomio", 1, 8, 2, key="cv_g")
    fig, ax = plt.subplots(figsize=(6, 3.3))
    ax.plot(cv.index, cv["train"], "o-", color=MAGENTA, label="error de entrenamiento")
    ax.plot(cv.index, cv["cv"], "o-", color=CYAN, label="error de validación cruzada")
    ax.axvline(g, color=SLATE, ls="--", lw=1)
    ax.set(xlabel="Grado", ylabel="MSE"); ax.legend(fontsize=8)
    mostrar_fig(fig)
    c = st.columns(2)
    c[0].metric("MSE entrenamiento", f"{cv.loc[g, 'train']:.4f}")
    c[1].metric("MSE validación cruzada", f"{cv.loc[g, 'cv']:.4f}")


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
    ax[0].axvline(la, color=MAGENTA, ls="--"); ax[0].axhline(0, c="k", lw=.6)
    ax[0].set(xlabel="log10(α)", ylabel="Coeficiente estandarizado", title="Trayectoria de los coeficientes"); ax[0].legend(fontsize=6.5, ncol=2)
    t = coef.reindex(coef.abs().nlargest(10).index)[::-1]
    ax[1].barh(t.index, t.values, color=np.where(t.values > 0, CYAN, MAGENTA))
    ax[1].set(xlabel="Coeficiente", title="10 más grandes con este α"); ax[1].tick_params(axis="y", labelsize=7.5)
    plt.tight_layout(); mostrar_fig(fig)
    st.caption("En el notebook α se elige con CV dentro del entrenamiento; aquí el RMSE de prueba solo ilustra el efecto.")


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
    ax.hist(out[:, j], bins=40, color=AZUL, alpha=.85, edgecolor="white")
    ax.axvline(pcl[j], color="k", lw=1.4, label="estimación MCO")
    for v_, col, lab in [(ic_b, MAGENTA, "IC bootstrap"), (icl[j], CYAN, "IC clásico")]:
        ax.axvline(v_[0], color=col, ls="--", lw=2, label=lab); ax.axvline(v_[1], color=col, ls="--", lw=2)
    ax.set(xlabel=f"Coeficiente de {var} (por desviación estándar)", ylabel="Frecuencia"); ax.legend(fontsize=8)
    mostrar_fig(fig)
    m = st.columns(3)
    m[0].metric("EE clásico", f"{secl[j]:.4f}")
    m[1].metric("EE bootstrap", f"{out[:, j].std(ddof=1):.4f}", f"{out[:, j].std(ddof=1) / secl[j]:.2f}× el clásico", delta_color="off")
    r = np.random.default_rng(st.session_state.boot_seed).integers(0, len(d), len(d))
    m[2].metric("Casas distintas en 1 remuestreo", f"{len(np.unique(r)) / len(d):.0%}", help="Con reemplazo entra en promedio ≈ 63.2 % de las casas.")


# ============================================================================ páginas
def pag_problema():
    barra("¿Qué determina el precio de una vivienda?", "Ames, Iowa · 2006–2010")
    kpis([("1,458", "casas analizadas"), ("157", "variables explicativas"), ("$163,000", "precio mediano")])
    c = st.columns(2)
    with c[0]:
        with card("Planteamiento"):
            st.markdown("**¿Qué características determinan el precio de venta y qué tan bien puede predecirse?**")
            st.markdown("Comparamos modelos de la materia para **explicar y predecir** `log(precio)` y medir la incertidumbre de cada resultado.")
            st.markdown('<span class="chip">Entrenamiento 50 %</span><span class="chip">Prueba 50 %</span><span class="chip">CV de 10 pliegues</span>', unsafe_allow_html=True)
    with c[1]:
        with card("Hipótesis"):
            for k, t in [("H1", "Superficie y calidad dominan el precio"), ("H2", "Hay efectos no lineales (antigüedad)"),
                         ("H3", "Interacción: antigüedad × aire central"), ("H4", "La colinealidad favorece a Ridge, Lasso y PCR"),
                         ("H5", "Solo parte de lo que elige Lasso es estable")]:
                st.markdown(f'<div class="hyp"><span class="chip">{k}</span>{t}</div>', unsafe_allow_html=True)
    d = datos()
    c = st.columns(3)
    with c[0]:
        with card("El precio es asimétrico → log"):
            fig, ax = plt.subplots(1, 2, figsize=(6, 3.3))
            ax[0].hist(d.SalePrice / 1000, bins=35, color=MAGENTA, edgecolor="white"); ax[0].set(title=f"Precio (asimetría {d.SalePrice.skew():.2f})", xlabel="miles de USD")
            ax[1].hist(d.LogPrice, bins=35, color=CYAN, edgecolor="white"); ax[1].set(title=f"log(precio) ({d.LogPrice.skew():.2f})", xlabel="log(USD)")
            ax[0].set_yticks([]); ax[1].set_yticks([]); plt.tight_layout(); mostrar_fig(fig)
    with c[1]:
        with card("Lo que más se asocia con el precio"):
            r = d[CURATED].corrwith(d.LogPrice)
            r = r.reindex(r.abs().nlargest(8).index)[::-1]
            fig, ax = plt.subplots(figsize=(6, 3.3))
            ax.barh(r.index, r.values, color=np.where(r.values > 0, CYAN, MAGENTA)); ax.set(xlabel="Correlación con log(precio)")
            plt.tight_layout(); mostrar_fig(fig)
    with c[2]:
        with card("Limpieza: 2 casas atípicas fuera"):
            img(11, 0)
    with card("Cómo lo resolvimos"):
        pasos = ["Regresión simple y múltiple", "No linealidad, splines, interacción", "Validación cruzada y selección", "Ridge y Lasso", "PCA y PCR", "Bootstrap", "Comparación final"]
        st.markdown('<div class="ruta">' + '<span class="sep">➜</span>'.join(f'<span class="paso"><b>{i + 1}</b>{p}</span>' for i, p in enumerate(pasos)) + '</div>', unsafe_allow_html=True)
    decision("Precio muy asimétrico, 79 variables y muchas se parecen entre sí.", "Modelar log(precio), quitar 2 atípicas y comparar modelos con un protocolo común.")


def pag_regresion():
    barra("Regresión simple y múltiple", "Punto de partida y primeras señales")
    kpis([("0.526", "R² · solo superficie"), ("0.764", "R² · + calidad general"), ("0.900", "R² · 18 variables")])
    c = st.columns([1.25, 1])
    with c[0]:
        with card("Predice el precio"):
            t = st.tabs(["Simple: IC vs. IP", "Múltiple: calculadora"])
            with t[0]:
                w_simple()
            with t[1]:
                w_calculadora()
    with c[1]:
        with card("¿Qué pesa más? (+1 desviación estándar)"):
            ce = coef_estandarizados().sort_values("coef")
            sig = ce.p < .05
            fig, ax = plt.subplots(figsize=(5.2, 5))
            ax.errorbar(ce.coef, range(len(ce)), xerr=[ce.coef - ce.lo, ce.hi - ce.coef], fmt="none", ecolor="#9fb0bb", capsize=2)
            ax.scatter(ce.coef, range(len(ce)), c=np.where(sig, CYAN, MAGENTA), s=40, zorder=3)
            ax.axvline(0, color="k", lw=.8); ax.set_yticks(range(len(ce))); ax.set_yticklabels(ce.index, fontsize=8)
            ax.set(xlabel="Efecto sobre log(precio), IC 95 %"); plt.tight_layout(); mostrar_fig(fig)
            st.caption("Magenta = no significativa al 5 %: FullBath, TotRmsAbvGrd, OpenPorchSF.")
    c = st.columns([1, 1])
    with c[0]:
        with card("Colinealidad: factor de inflación de la varianza"):
            v = vifs()
            fig, ax = plt.subplots(figsize=(6, 3.2))
            ax.barh(v.index, v.values, color=np.where(v.values > 5, MAGENTA, CYAN)); ax.axvline(5, color=SLATE, ls="--", lw=1)
            ax.set(xlabel="VIF (regla práctica: > 5 preocupa)"); ax.tick_params(axis="y", labelsize=7.5); plt.tight_layout(); mostrar_fig(fig)
    with c[1]:
        with card("Los modelos, lado a lado"):
            t = tabla(27, 1)[["k (predictores)", "R²", "R² ajust.", "RSE"]]
            st.dataframe(t.style.format({"k (predictores)": "{:.0f}", "R²": "{:.3f}", "R² ajust.": "{:.3f}", "RSE": "{:.3f}"}), width="stretch")
            st.caption("RSE en escala log: 0.127 ≈ 13 % de error típico dentro de la muestra.")
    decision("R² de 0.53 a 0.90, pero 3 variables sin aporte y VIF > 5 en cochera y superficie.", "No basta agregar variables: hay que elegir cuántas y cómo → selección y regularización.")


def pag_forma():
    barra("Más allá de la recta", "No linealidad, splines, interacción y barrio")
    kpis([("0.345 → 0.406", "R² de la antigüedad con grado 2"), ("+0.016", "R² que gana la interacción"), ("0.53 → 0.75", "R² al añadir el barrio")])
    with card("Cuatro preguntas, cuatro respuestas"):
        t = st.tabs(["¿La antigüedad es curva?", "¿Más flexibilidad (splines)?", "¿Interacción con el aire?", "¿Importa el barrio?"])
        with t[0]:
            w_curva()
        with t[1]:
            c = st.columns([1.3, 1])
            with c[0]:
                img(55, 1)
            with c[1]:
                r = tabla(64, 0)["RMSE CV (media)"].sort_values(ascending=False)
                fig, ax = plt.subplots(figsize=(5, 3.4))
                ax.scatter(r.values, range(len(r)), color=CYAN, s=70, zorder=3); ax.set_yticks(range(len(r))); ax.set_yticklabels(r.index, fontsize=8)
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
            c = st.columns([1, 1.2])
            with c[0]:
                w_barrio()
            with c[1]:
                img(43, 1)
    decision("Solo la antigüedad es curva (grado 2); los splines no mejoran; la interacción es significativa pero casi irrelevante; el barrio sí aporta mucho.",
             "Conservar el término cuadrático en la antigüedad y tratar la interacción como un caso de significancia ≠ relevancia práctica.")


def pag_validacion():
    barra("Validación cruzada y selección de variables", "Cómo elegir sin engañarnos")
    kpis([("729 / 729", "entrenamiento / prueba"), ("262,143", "modelos evaluados en 0.5 s"), ("11 · 8", "variables: BIC · CV con 1-SE")])
    c = st.columns(2)
    with c[0]:
        with card("Entrenamiento vs. validación cruzada"):
            w_cv()
    with c[1]:
        with card("Mejor modelo de cada tamaño"):
            w_subconjunto()
    c = st.columns([1.5, 1])
    with c[0]:
        with card("Cuatro criterios para elegir el tamaño"):
            img(69, 1)
    with c[1]:
        with card("¿Qué tamaño elige cada criterio?"):
            st.table(pd.DataFrame({"Criterio": ["R² ajustado", "Cp de Mallows", "BIC", "CV (mínimo)", "CV (1-SE)"], "Variables": [15, 13, 11, 15, 8]}).set_index("Criterio"))
            st.caption("Forward queda hasta +10.6 % en RSS sobre el óptimo; backward, +4.7 %.")
    decision("El error de entrenamiento siempre baja; la validación cruzada se aplana. Cada criterio elige un tamaño distinto (8 a 15).",
             "Usar validación cruzada para decidir y la regla 1-SE o el BIC cuando importa la sencillez.")


def pag_regularizacion():
    barra("Regularización: Ridge y Lasso", "157 variables, muchas colineales")
    kpis([("0.130 → 0.119", "RMSE de prueba · MCO → Lasso"), ("93 de 157", "coeficientes que Lasso lleva a cero"), ("64 · 44", "variables con λ mínimo · regla 1-SE")])
    c = st.columns([1.6, 1])
    with c[0]:
        with card("Mueve la penalización"):
            w_regularizacion()
    with c[1]:
        with card("Error de prueba por método"):
            r = tabla(86, 0)["RMSE prueba"].drop("Solo intercepto (referencia)").sort_values(ascending=False)
            fig, ax = plt.subplots(figsize=(5, 3.8))
            ax.scatter(r.values, range(len(r)), color=np.where(r.index == "Lasso (min)", CYAN, AZUL), s=80, zorder=3)
            ax.set_yticks(range(len(r))); ax.set_yticklabels(r.index, fontsize=8.5); ax.set(xlabel="RMSE de prueba (log)", xlim=(.115, .135))
            plt.tight_layout(); mostrar_fig(fig)
            st.caption("MCO sin penalizar 0.130 · Ridge 0.125 · Lasso 0.119.")
    decision("Con 157 columnas muy relacionadas, penalizar reduce el error; Lasso además elimina variables.",
             "Elegir α por validación cruzada y quedarnos con Lasso (λ mínimo) para predecir.")


def pag_pca():
    barra("Componentes principales y PCR", "¿Resumir las variables ayuda a predecir?")
    kpis([("26 %", "de la varianza en PC1"), ("10 · 15", "componentes: Kaiser · 80 % de varianza"), ("M = 157", "PCR elige todas = MCO")])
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
    decision("PC1 resume «tamaño y calidad» y se ve el gradiente de precio, pero la CV pide las 157 componentes.",
             "PCA sirve para entender la estructura; para predecir, PCR no mejora a MCO → Lasso.")


def pag_bootstrap():
    barra("Bootstrap: incertidumbre y estabilidad", "Extensión del curso")
    kpis([("2,000", "remuestreos de las 1,458 casas"), ("1.5×", "error estándar bootstrap vs. clásico (OpenPorchSF)"), ("35 de 157", "variables estables en ≥ 90 % de remuestreos")])
    c = st.columns([1.25, 1])
    with c[0]:
        with card("Bootstrap en vivo"):
            w_bootstrap()
    with c[1]:
        with card("¿Qué tan estable es lo que elige Lasso?"):
            img(105, 1)
            m = st.columns(3)
            m[0].metric("≥ 90 %", 35); m[1].metric("≥ 50 %", 60); m[2].metric("< 50 %", 97)
    decision("En casi todos los coeficientes el IC bootstrap coincide con el clásico, salvo en 2; y solo 35 variables aparecen siempre en Lasso.",
             "No interpretar «las variables que Lasso eligió» como únicas: las estables son la lista confiable.")


def pag_final():
    barra("Resultado final y conclusiones", "Comparación en la partición de prueba")
    kpis([("12.6 %", "error típico · Lasso (mínimo)"), ("13.8 %", "MCO con 157 variables"), ("32 %", "regresión simple"), ("48 %", "solo el promedio")])
    c = st.columns([1.5, 1])
    with c[0]:
        with card("Error de prueba con intervalo bootstrap 95 %"):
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
                x="RMSE:Q", color=alt.Color("estado:N", title=None, scale=alt.Scale(domain=["El mejor", "No distinguible del mejor", "Peor que el mejor"], range=[CYAN, MAGENTA, SLATE])),
                tooltip=["modelo", alt.Tooltip("RMSE:Q", title="error %", format=".1f")])
            st.altair_chart((rango + punto).properties(height=260), width="stretch")
    with c[1]:
        with card("¿Quién gana en 10 particiones?"):
            v = tabla(113, 2)["veces mejor (de 10)"]
            v = v[v > 0][::-1]
            fig, ax = plt.subplots(figsize=(4.6, 2.9))
            ax.barh(v.index, v.values, color=[CYAN if i == "Lasso (mínimo)" else AZUL for i in v.index]); ax.set(xlabel="Veces mejor (de 10)")
            plt.tight_layout(); mostrar_fig(fig)
    c = st.columns([1.5, 1])
    with c[0]:
        with card("Conclusiones por hipótesis"):
            for cls, k, t in [("ok", "H1", "Superficie y calidad lideran; añadir el barrio sube el R² de 0.53 a 0.75."),
                              ("ok", "H2", "Solo la antigüedad es claramente no lineal (grado 2)."),
                              ("med", "H3", "Interacción significativa pero casi irrelevante (+0.016 de R²)."),
                              ("med", "H4", "Ridge y Lasso mejoran a MCO; PCR no."),
                              ("ok", "H5", "Solo 35 de 157 variables de Lasso son estables.")]:
                st.markdown(f'<div class="concl"><span class="{cls}">{k}</span>{t}</div>', unsafe_allow_html=True)
    with c[1]:
        with card("Recomendación"):
            st.markdown("**Predecir:** Lasso (mínimo) · error típico 12.6 %.")
            st.markdown("**Interpretar:** bloque curado o subconjunto por BIC · ≈ 14.4 %.")
            st.caption("Limitaciones: asociaciones, no causas · una sola ciudad · valores p tras seleccionar son optimistas.")
    decision("Lasso tiene el menor error y gana 6 de 10 particiones; el adaptativo no se distingue de él.", "Quedarnos con Lasso para predecir y con el modelo curado para explicar.")


PAGINAS = {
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


def mover(delta):
    i = NOMBRES.index(st.session_state.pagina) + delta
    st.session_state.pagina = NOMBRES[max(0, min(len(NOMBRES) - 1, i))]


with st.sidebar:
    st.markdown('<div class="side-t">🏠 AMES, IOWA</div><div class="side-s">Proyecto final · Estadística Avanzada</div>', unsafe_allow_html=True)
    st.radio("Sección", NOMBRES, label_visibility="collapsed", key="pagina")

PAGINAS[st.session_state.pagina]()

nav = st.columns([1, 1, 6])
nav[0].button("← Anterior", on_click=mover, args=(-1,), disabled=st.session_state.pagina == NOMBRES[0], key="nav_prev")
nav[1].button("Siguiente →", on_click=mover, args=(1,), disabled=st.session_state.pagina == NOMBRES[-1], key="nav_next")
