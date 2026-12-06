"""
Presentación interactiva · Proyecto final de Estadística Avanzada (Ames, Iowa)

Muestra los RESULTADOS del notebook `Proyecto_Final_Ames.ipynb` (figuras, tablas y textos
extraídos con `extraer_resultados.py`) y añade widgets en vivo para explicarlos.

    streamlit run app.py
"""
import json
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

RAIZ = Path(__file__).parent
RES = RAIZ / "resultados"
DATOS = RAIZ / "datos"

st.set_page_config(page_title="Ames · Proyecto final", page_icon="🏠", layout="wide")

CURATED = ["OverallQual", "OverallCond", "GrLivArea", "TotalBsmtSF", "GarageCars", "GarageArea", "LogLotArea",
           "HouseAge", "RemodAge", "FullBath", "TotRmsAbvGrd", "Fireplaces", "KitchenQual", "ExterQual", "BsmtQual",
           "WoodDeckSF", "OpenPorchSF", "CentralAir"]

plt.rcParams.update({"axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False})


# ============================================================================ utilidades
@st.cache_data
def manifiesto():
    return json.loads((RES / "manifest.json").read_text(encoding="utf-8"))


@st.cache_data
def leer_md(n):
    return (RES / f"md_{n:03d}.md").read_text(encoding="utf-8")


@st.cache_data
def leer_tabla(archivo):
    return pd.read_csv(RES / archivo, index_col=0)


@st.cache_data
def datos():
    return pd.read_csv(DATOS / "ames_limpio.csv", index_col="Id")


def _fmt(v):
    if pd.isna(v):
        return "—"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def tabla(archivo, estatica=False):
    df = leer_tabla(archivo)
    if estatica:
        st.table(df)
        return
    num = df.select_dtypes("number").columns
    st.dataframe(df.style.format(_fmt, subset=list(num)), width="stretch")


def mostrar(celda, tipos=None, idx=None, expander_texto=True, titulo_texto="Ver salida completa", estatica=False):
    """Muestra las salidas guardadas de una celda del notebook (imagen / tabla / texto)."""
    idx = [idx] if isinstance(idx, int) else idx
    for k, it in enumerate(manifiesto().get(str(celda), [])):
        if (tipos and it["tipo"] not in tipos) or (idx is not None and k not in idx):
            continue
        ruta = RES / it["archivo"]
        if it["tipo"] == "imagen":
            st.image(str(ruta), width="stretch")
        elif it["tipo"] == "tabla":
            tabla(it["archivo"], estatica=estatica)
        else:
            txt = ruta.read_text(encoding="utf-8")
            if expander_texto:
                with st.expander(titulo_texto):
                    st.code(txt, language=None)
            else:
                st.code(txt, language=None)


def nota(*celdas, titulo="📓 Explicación del notebook"):
    with st.expander(titulo):
        for n in celdas:
            st.markdown(leer_md(n))


def puntos(lista, titulo="🎤 Para explicar"):
    with st.expander(titulo, expanded=False):
        for p in lista:
            st.markdown(f"- {p}")


def encabezado(titulo, objetivo):
    st.title(titulo)
    st.caption(objetivo)


def metricas(items):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        c.metric(*it, delta_color="off")


def usd(v):
    return f"${v:,.0f}"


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
        filas.append({"grado": g, "MSE entrenamiento": np.mean((y - A @ b) ** 2), "MSE validación cruzada (10-fold)": np.mean(err)})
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
def w_regresion_simple():
    d, m = datos(), m_slr()
    st.subheader("🔧 Prueba tú: ¿cuánto cuesta una casa de X pies²?")
    area = st.slider("Superficie habitable (pies²)", int(d.GrLivArea.min()), int(d.GrLivArea.max()), 1500, step=50, key="slr_area")
    pr = m.get_prediction(pd.DataFrame({"GLA100": [area / 100]})).summary_frame(alpha=.05).iloc[0]
    c = st.columns(3)
    c[0].metric("Precio típico (mediana)", usd(np.exp(pr["mean"])))
    c[1].metric("IC 95 % del precio típico", f"{usd(np.exp(pr.mean_ci_lower))} – {usd(np.exp(pr.mean_ci_upper))}")
    c[2].metric("IP 95 % de UNA casa", f"{usd(np.exp(pr.obs_ci_lower))} – {usd(np.exp(pr.obs_ci_upper))}")
    g = pd.DataFrame({"GLA100": np.linspace(d.GLA100.min(), d.GLA100.max(), 100)})
    sf = m.get_prediction(g).summary_frame()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.scatter(d.GrLivArea, d.SalePrice / 1000, s=8, alpha=.3, color="gray")
    ax.fill_between(g.GLA100 * 100, np.exp(sf.obs_ci_lower) / 1000, np.exp(sf.obs_ci_upper) / 1000, alpha=.12, color="r", label="IP 95 %")
    ax.fill_between(g.GLA100 * 100, np.exp(sf.mean_ci_lower) / 1000, np.exp(sf.mean_ci_upper) / 1000, alpha=.5, color="r", label="IC 95 % de la media")
    ax.plot(g.GLA100 * 100, np.exp(sf["mean"]) / 1000, "r", lw=2)
    ax.axvline(area, color="k", ls="--", lw=1)
    ax.set(xlabel="GrLivArea (pies²)", ylabel="Precio (miles de USD)"); ax.legend()
    st.pyplot(fig); plt.close(fig)
    st.caption("La banda estrecha acota el precio *típico*; la ancha, el de *una* casa individual (incluye el ruido σ²).")


def w_calculadora():
    d, m = datos(), m_multi()
    med = d[CURATED].median()
    st.subheader("🔧 Calculadora de precio (modelo de 18 variables)")
    st.caption("Mueve las variables principales; el resto está en la mediana de Ames (ábrelas abajo si quieres cambiarlas).")
    c = st.columns(3)
    v = {}
    v["OverallQual"] = c[0].slider("Calidad general (1–10)", 1, 10, int(med.OverallQual), key="k_oq")
    v["GrLivArea"] = c[1].slider("Superficie habitable (pies²)", 400, 4000, int(med.GrLivArea), step=50, key="k_gla")
    v["TotalBsmtSF"] = c[2].slider("Sótano (pies²)", 0, 3000, int(med.TotalBsmtSF), step=50, key="k_bs")
    c = st.columns(3)
    v["GarageCars"] = c[0].slider("Cochera (autos)", 0, 4, int(med.GarageCars), key="k_gc")
    v["HouseAge"] = c[1].slider("Antigüedad (años)", 0, 140, int(med.HouseAge), key="k_ha")
    v["CentralAir"] = int(c[2].toggle("Aire acondicionado central", value=True, key="k_ca"))
    with st.expander("Más variables"):
        c = st.columns(3)
        v["OverallCond"] = c[0].slider("Estado general (1–10)", 1, 10, int(med.OverallCond), key="k_oc")
        v["GarageArea"] = c[1].slider("Superficie cochera (pies²)", 0, 1400, int(med.GarageArea), step=20, key="k_ga")
        v["LogLotArea"] = float(np.log(c[2].slider("Terreno (pies²)", 1500, 40000, int(np.exp(med.LogLotArea)), step=250, key="k_lot")))
        v["RemodAge"] = c[0].slider("Años desde remodelación", 0, 60, int(med.RemodAge), key="k_ra")
        v["FullBath"] = c[1].slider("Baños completos", 0, 4, int(med.FullBath), key="k_fb")
        v["TotRmsAbvGrd"] = c[2].slider("Habitaciones sobre el suelo", 2, 14, int(med.TotRmsAbvGrd), key="k_tr")
        v["Fireplaces"] = c[0].slider("Chimeneas", 0, 3, int(med.Fireplaces), key="k_fp")
        v["KitchenQual"] = c[1].slider("Calidad de cocina (1–5)", 1, 5, int(med.KitchenQual), key="k_kq")
        v["ExterQual"] = c[2].slider("Calidad exterior (1–5)", 1, 5, int(med.ExterQual), key="k_eq")
        v["BsmtQual"] = c[0].slider("Calidad de sótano (0–5)", 0, 5, int(med.BsmtQual), key="k_bq")
        v["WoodDeckSF"] = c[1].slider("Terraza de madera (pies²)", 0, 600, int(med.WoodDeckSF), step=10, key="k_wd")
        v["OpenPorchSF"] = c[2].slider("Porche abierto (pies²)", 0, 400, int(med.OpenPorchSF), step=10, key="k_op")
    pr = m.get_prediction(pd.DataFrame([v])[CURATED]).summary_frame(alpha=.05).iloc[0]
    c = st.columns(2)
    c[0].metric("Precio estimado (mediana)", usd(np.exp(pr["mean"])))
    c[1].metric("Intervalo de predicción 95 % (una casa)", f"{usd(np.exp(pr.obs_ci_lower))} – {usd(np.exp(pr.obs_ci_upper))}")
    st.caption("Modelo MCO de la sección 4 ajustado con las 1,458 casas. Al deshacer el logaritmo, el resultado es una mediana, no una media.")


def w_barrio():
    d, m = datos(), m_barrio()
    barrios = sorted(d.Neighborhood.unique())
    st.subheader("🔧 Compara dos barrios a igual superficie")
    c = st.columns(3)
    a = c[0].selectbox("Barrio A", barrios, index=barrios.index("NAmes"), key="nb_a")
    b = c[1].selectbox("Barrio B", barrios, index=barrios.index("NridgHt") if "NridgHt" in barrios else 0, key="nb_b")
    area = c[2].slider("Superficie (pies²)", 600, 3500, 1500, step=50, key="nb_area")
    p = lambda n: float(np.exp(m.predict(pd.DataFrame({"GLA100": [area / 100], "Neighborhood": [n]}))[0]))
    pa, pb = p(a), p(b)
    c = st.columns(3)
    c[0].metric(f"Precio típico en {a}", usd(pa))
    c[1].metric(f"Precio típico en {b}", usd(pb))
    c[2].metric("B frente a A", f"{(pb / pa - 1) * 100:+.1f} %")
    st.caption("Modelo `LogPrice ~ GLA100 + Barrio` (sección 5.2). Los barrios con menos de 20 casas están agrupados en «Otros».")


def w_polinomio():
    d, cv = datos(), curva_cv_polinomio()
    st.subheader("🔧 ¿Qué grado de polinomio necesita la antigüedad?")
    g = st.slider("Grado del polinomio", 1, 8, 2, key="pol_g")
    x, y = d.Age10.to_numpy(), d.LogPrice.to_numpy()
    lo, hi = x.min(), x.max()
    base = lambda x_, gr: cheb.chebvander(2 * (x_ - lo) / (hi - lo) - 1, gr)
    u = np.linspace(lo, hi, 300)
    curva = lambda gr: base(u, gr) @ np.linalg.lstsq(base(x, gr), y, rcond=None)[0]
    r2 = 1 - cv.loc[g, "MSE entrenamiento"] / np.var(y)
    c = st.columns(3)
    c[0].metric("R² (con todos los datos)", f"{r2:.3f}")
    c[1].metric("MSE de entrenamiento", f"{cv.loc[g, 'MSE entrenamiento']:.4f}")
    c[2].metric("MSE de validación cruzada", f"{cv.loc[g, 'MSE validación cruzada (10-fold)']:.4f}")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].scatter(d.HouseAge, d.LogPrice, s=8, alpha=.25, color="gray")
    if g != 2:
        ax[0].plot(u * 10, curva(2), "b--", lw=1.5, label="grado 2 (referencia)")
    ax[0].plot(u * 10, curva(g), "r", lw=2.5, label=f"grado {g}")
    ax[0].set(xlabel="Antigüedad (años)", ylabel="log(precio)", ylim=(10.3, 13.4)); ax[0].legend()
    ax[1].plot(cv.index, cv["MSE entrenamiento"], "o-", label="entrenamiento (siempre baja)")
    ax[1].plot(cv.index, cv["MSE validación cruzada (10-fold)"], "o-", label="validación cruzada")
    ax[1].axvline(g, color="r", ls="--", lw=1)
    ax[1].set(xlabel="Grado", ylabel="MSE"); ax[1].legend()
    st.pyplot(fig); plt.close(fig)
    st.caption("El error de entrenamiento nunca sube al añadir complejidad; el de validación cruzada deja de mejorar después del grado 2.")


def w_subconjunto():
    sel = leer_tabla("c070_0.csv")
    st.subheader("🔧 Mejor modelo de cada tamaño (de 262,143 posibles)")
    n = st.slider("Número de variables en el modelo", 1, 18, 11, key="sub_n")
    ahora = set(sel.columns[sel.loc[n].eq("*")])
    antes = set(sel.columns[sel.loc[n - 1].eq("*")]) if n > 1 else set()
    c = st.columns(3)
    c[0].metric("Variables", n)
    c[1].metric("Entran respecto a n−1", ", ".join(sorted(ahora - antes)) or "—")
    c[2].metric("Salen respecto a n−1", ", ".join(sorted(antes - ahora)) or "—")
    st.write("**Variables incluidas:** " + ", ".join(v for v in sel.columns if v in ahora))
    crit = {15: "R² ajustado y CV (mínimo)", 13: "Cp", 11: "BIC", 8: "CV con regla 1-SE"}
    if n in crit:
        st.success(f"Tamaño elegido por: **{crit[n]}**")


def w_regularizacion():
    p = particion()
    nombres = p["nombres"]
    al_l, co_l, al_r, co_r = trayectorias()
    st.subheader("🔧 Ridge y Lasso: mueve la penalización α")
    met = st.radio("Método", ["Lasso", "Ridge"], horizontal=True, key="reg_met")
    cfg = {"Lasso": dict(rango=(-4.0, 0.0), cv=np.log10(0.00391), uno=np.log10(0.00903)),
           "Ridge": dict(rango=(-2.0, 5.0), cv=np.log10(52.7), uno=None)}[met]
    k = f"reg_{met}"
    st.session_state.setdefault(k, float(cfg["cv"]))
    c = st.columns([1, 1, 3])
    c[0].button("α elegido por CV (mínimo)", on_click=lambda: st.session_state.update({k: float(cfg["cv"])}), key=f"b1_{met}")
    if cfg["uno"] is not None:
        c[1].button("α regla 1-SE", on_click=lambda: st.session_state.update({k: float(cfg["uno"])}), key=f"b2_{met}")
    la = c[2].slider("log10(α)", cfg["rango"][0], cfg["rango"][1], step=0.01, key=k)
    a = 10 ** la
    mod = (Lasso(alpha=a, max_iter=50000) if met == "Lasso" else Ridge(alpha=a)).fit(p["Z_tr"], p["y_tr"])
    rm = lambda Z, y: float(np.sqrt(np.mean((y - mod.predict(Z)) ** 2)))
    coef = pd.Series(mod.coef_, index=nombres)
    nz = int((coef.abs() > 1e-10).sum())
    c = st.columns(4)
    c[0].metric("α", f"{a:.4g}")
    c[1].metric("Variables ≠ 0 (de 157)", nz)
    c[2].metric("RMSE entrenamiento", f"{rm(p['Z_tr'], p['y_tr']):.4f}")
    c[3].metric("RMSE prueba", f"{rm(p['Z_te'], p['y_te']):.4f}")
    al, co = (al_l, co_l) if met == "Lasso" else (al_r, co_r)
    top = pd.Series(np.abs(co_l if met == "Lasso" else co_r)[:, np.argmin(np.abs(np.log10(al) - cfg["cv"]))], index=nombres).nlargest(6).index
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
    for j, v in enumerate(nombres):
        dest = v in top
        ax[0].plot(np.log10(al), co[j], lw=1.8 if dest else .5, alpha=1 if dest else .45, color=None if dest else "gray", label=v if dest else None)
    ax[0].axvline(la, color="r", ls="--"); ax[0].axhline(0, c="k", lw=.6)
    ax[0].set(xlabel="log10(α)", ylabel="Coeficiente estandarizado", title=f"Trayectoria — {met}"); ax[0].legend(fontsize=7, ncol=2)
    t = coef.reindex(coef.abs().nlargest(15).index)[::-1]
    ax[1].barh(t.index, t.values, color=np.where(t.values > 0, "#4C72B0", "#C44E52"))
    ax[1].set(xlabel="Coeficiente estandarizado", title="15 coeficientes más grandes con este α"); ax[1].tick_params(axis="y", labelsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption("El RMSE de prueba se muestra solo para ilustrar: en el notebook α se elige con validación cruzada dentro del entrenamiento, nunca con la prueba. "
               "Valores del notebook: Lasso α = 0.00391 (mín.) y 0.00903 (1-SE); Ridge α = 52.7.")


def w_bootstrap():
    d = datos()
    st.subheader("🔧 Bootstrap en vivo: ¿cuánto variaría este coeficiente con otra muestra?")
    st.session_state.setdefault("boot_seed", 1)
    c = st.columns([2, 2, 1])
    var = c[0].selectbox("Coeficiente (variables estandarizadas, modelo curado)", CURATED, index=CURATED.index("OpenPorchSF"), key="boot_var")
    B = c[1].select_slider("Número de remuestreos B", [50, 100, 200, 500, 1000, 2000, 3000], value=2000, key="boot_B")
    c[2].write(""); c[2].write("")
    c[2].button("🎲 Remuestrear", on_click=lambda: st.session_state.update(boot_seed=st.session_state.boot_seed + 1))
    out, pcl, secl, icl = bootstrap_coef(B, st.session_state.boot_seed)
    j = CURATED.index(var) + 1
    ic_b = np.percentile(out[:, j], [2.5, 97.5])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.hist(out[:, j], bins=40, color="#4C72B0", alpha=.75, edgecolor="white")
    ax.axvline(pcl[j], color="k", lw=1.5, label="estimación MCO")
    for v_, col, lab in [(ic_b, "r", "IC bootstrap (percentiles)"), (icl[j], "g", "IC clásico")]:
        ax.axvline(v_[0], color=col, ls="--", label=lab); ax.axvline(v_[1], color=col, ls="--")
    ax.set(xlabel=f"Coeficiente de {var} (efecto de +1 desv. est. sobre log(precio))", ylabel="Frecuencia"); ax.legend(fontsize=8)
    st.pyplot(fig); plt.close(fig)
    c = st.columns(4)
    c[0].metric("EE clásico", f"{secl[j]:.4f}")
    c[1].metric("EE bootstrap", f"{out[:, j].std(ddof=1):.4f}")
    c[2].metric("Cociente boot / clásico", f"{out[:, j].std(ddof=1) / secl[j]:.2f}")
    r = np.random.default_rng(st.session_state.boot_seed).integers(0, len(d), len(d))
    c[3].metric("Casas distintas en 1 remuestreo", f"{len(np.unique(r)) / len(d):.1%}", help="Con reemplazo, una muestra bootstrap contiene en promedio ≈ 63.2 % de las casas originales (1 − 1/e).")
    st.caption("Idea: remuestrear las 1,458 casas **con reemplazo**, reajustar el modelo y repetir B veces. La dispersión de los coeficientes obtenidos aproxima la incertidumbre sin suponer normalidad ni varianza constante.")


def w_comparacion():
    t = leer_tabla("c110_1.csv").reset_index().rename(columns={"index": "modelo"})
    t.columns = ["modelo", "RMSE", "inf", "sup", "delta", "dinf", "dsup", "distinto"]
    st.subheader("🔧 Error de prueba con intervalo bootstrap")
    refs = st.toggle("Incluir referencias (regresión simple e intercepto)", value=False, key="cmp_refs")
    if not refs:
        t = t[~t.modelo.str.contains("Solo intercepto|Regresión simple")]
    elegidos = st.multiselect("Modelos", list(t.modelo), default=list(t.modelo), key="cmp_mod")
    t = t[t.modelo.isin(elegidos)]
    t["color"] = np.where(t.distinto.str.contains("mejor"), "Mejor modelo", np.where(t.distinto == "no", "No distinguible del mejor", "Peor que el mejor"))
    base = alt.Chart(t).encode(y=alt.Y("modelo:N", sort=None, title=None))
    rango = base.mark_rule(strokeWidth=2).encode(x=alt.X("inf:Q", title="RMSE de prueba (log)  ·  IC 95 % bootstrap", scale=alt.Scale(zero=False)), x2="sup:Q")
    punto = base.mark_point(filled=True, size=90).encode(
        x="RMSE:Q", color=alt.Color("color:N", title=None, scale=alt.Scale(domain=["Mejor modelo", "No distinguible del mejor", "Peor que el mejor"],
                                                                         range=["#2E8B57", "#E6A817", "#C44E52"])),
        tooltip=["modelo", alt.Tooltip("RMSE:Q", format=".4f"), alt.Tooltip("delta:Q", title="Δ vs mejor", format=".4f"), "distinto"])
    st.altair_chart(rango + punto, width="stretch")
    st.caption("Verde: el mejor. Amarillo: el IC de la diferencia pareada incluye 0 (no hay evidencia de que sea peor). Rojo: sí es peor.")


# ============================================================================ páginas
def pag_inicio():
    st.title("🏠 ¿Qué determina el precio de una vivienda?")
    st.markdown("##### Modelos lineales, no lineales, selección de variables, regularización, PCA y *bootstrap* · Ames, Iowa (2006–2010)")
    st.caption("Proyecto final · Estadística Avanzada · Presentación interactiva de los resultados del notebook")
    metricas([("Casas analizadas", "1,458", "−2 atípicas"), ("Variables", "18 curadas · 157 completas"),
              ("Mejor modelo", "Lasso (mínimo)"), ("Error típico de prueba", "12.6 % del precio"), ("R² de prueba", "0.908")])
    st.divider()
    c = st.columns([3, 2])
    with c[0]:
        st.subheader("Resultado central: error de predicción de cada modelo")
        t = leer_tabla("c108_1.csv")["error aprox. (%)"].rename("error (%)").reset_index().rename(columns={"index": "modelo"})
        graf = alt.Chart(t).mark_bar().encode(
            y=alt.Y("modelo:N", sort=None, title=None), x=alt.X("error (%):Q", title="Error típico de predicción (% del precio, partición de prueba)"),
            color=alt.condition(alt.datum.modelo == "Lasso (mínimo)", alt.value("#2E8B57"), alt.value("#4C72B0")),
            tooltip=["modelo", alt.Tooltip("error (%):Q", format=".1f")])
        st.altair_chart(graf, width="stretch")
    with c[1]:
        st.subheader("Hipótesis")
        st.markdown("- **H1** Superficie y calidad dominan el precio\n- **H2** Hay efectos **no lineales** (antigüedad)\n"
                    "- **H3** Hay **interacciones** (antigüedad × aire central)\n- **H4** La colinealidad perjudica a MCO y favorece a la regularización\n"
                    "- **H5** Solo parte de lo que elige Lasso es **estable**")
        st.info("Usa el menú de la izquierda para recorrer las secciones del notebook. Las secciones con 🔧 tienen widgets en vivo.")


def pag_planteamiento():
    encabezado("0 · Planteamiento del proyecto", "Pregunta, objetivo, hipótesis y protocolo de validación")
    st.info("**Pregunta:** ¿Qué características de una vivienda determinan su **precio de venta** en Ames (Iowa) y qué tan bien puede *predecirse* con los modelos estadísticos de la materia?")
    c = st.columns(2)
    c[0].markdown("**Objetivo general**\n\nConstruir, comparar y validar modelos para **explicar y predecir** `log(SalePrice)`, aplicando de forma integrada las técnicas de la materia y **cuantificando la incertidumbre**.")
    c[1].markdown("**Protocolo común**\n\n- Respuesta: `log(precio)` → error 0.10 ≈ 10 % del precio\n- Inferencia (secc. 3–7): toda la muestra depurada\n- Predicción (secc. 8–13): partición fija **50 % / 50 %**; hiperparámetros solo con CV de 10 pliegues en el entrenamiento")
    st.subheader("Hipótesis de trabajo")
    h = st.columns(5)
    for col, (k, txt) in zip(h, [("H1", "Superficie y calidad dominan el precio"), ("H2", "Efectos no lineales (p. ej. antigüedad)"),
                                 ("H3", "Interacción: antigüedad × aire central"), ("H4", "Colinealidad → Ridge, Lasso y PCR ayudan"),
                                 ("H5", "Solo parte de las variables de Lasso es estable")]):
        with col.container(border=True):
            st.markdown(f"**{k}**\n\n{txt}")
    with st.expander("Objetivos específicos y mapa de secciones"):
        st.markdown("### 0.4" + leer_md(1).split("### 0.4")[1].split("### 0.5")[0])
    nota(1, titulo="📓 Planteamiento completo (texto del notebook)")


def pag_datos():
    encabezado("2 · Datos, limpieza y análisis exploratorio", "De 1,460 filas a 1,458 casas depuradas, dos bloques de variables y primeras pistas")
    metricas([("Filas originales", "1,460"), ("Casas depuradas", "1,458"), ("Explicativas depuradas", "62"), ("Bloque curado", "18"), ("Bloque completo", "157 columnas")])
    t = st.tabs(["Fuente y faltantes", "Limpieza", "Exploratorio", "Colinealidad"])
    with t[0]:
        st.markdown(leer_md(4))
        mostrar(5, expander_texto=False)
    with t[1]:
        st.markdown(leer_md(6)); mostrar(7, expander_texto=False); st.markdown(leer_md(8)); mostrar(9, expander_texto=False)
    with t[2]:
        c = st.columns(2)
        with c[0]:
            st.markdown("**Atípicos: casas > 4,000 pies²**"); mostrar(11)
        with c[1]:
            st.markdown("**El logaritmo corrige la asimetría**"); mostrar(12, expander_texto=False)
        st.markdown("**Precio por barrio**"); mostrar(13)
    with t[3]:
        mostrar(14, expander_texto=False)
        st.markdown("**Pares con |r| > 0.7**"); mostrar(15)
    puntos(["Se eliminan las casas **Id 524 y 1299**: más de 4,000 pies² vendidas en ≈ 160–185 mil USD (ventas «Partial»). Se conservan 692 y 1183, coherentes con su precio.",
            "El precio tiene asimetría **1.88**; con logaritmo baja a **0.12** → se modela `LogPrice`.",
            "Mayor correlación con log(precio): `OverallQual` **0.82** y `GrLivArea` **0.73** → primer indicio de H1.",
            "Hay 6 pares de variables con |r| > 0.7 (cochera, superficies, calificaciones): anticipa la colinealidad de H4."])


def pag_simple():
    encabezado("3 · Regresión lineal simple", "log(precio) = β₀ + β₁·GLA100 + ε  ·  GLA100 = superficie habitable en cientos de pies²")
    metricas([("β̂₁", "0.0571"), ("Efecto de +100 pies²", "+5.9 % en el precio"), ("R²", "0.526"), ("r de Pearson", "0.725")])
    t = st.tabs(["Ajuste e intervalos", "Recta y bandas", "Diagnóstico", "Salida completa"])
    with t[0]:
        mostrar(19, expander_texto=False)
        w_regresion_simple()
    with t[1]:
        mostrar(21)
    with t[2]:
        mostrar(23)
    with t[3]:
        mostrar(18, expander_texto=False)
    puntos(["Con un solo predictor **R² = r²**: 0.7252² = 0.5259.",
            "+100 pies² de superficie se asocia con **+5.9 %** en el precio (e^0.0571 − 1).",
            "El **intervalo de predicción** es mucho más ancho que el de confianza porque incluye el ruido de una casa individual.",
            "Al deshacer el logaritmo, lo que se predice es una **mediana**, no una media."])
    nota(17, 20, 22)


def pag_multiple():
    encabezado("4 · Regresión lineal múltiple", "18 variables curadas · coeficientes leídos como cambios porcentuales")
    metricas([("R² simple", "0.526"), ("R² + OverallQual", "0.764"), ("R² con 18 variables", "0.900"), ("RSE", "0.127"), ("Significativas al 5 %", "15 de 18")])
    t = st.tabs(["Comparación", "Efectos (%)", "Calculadora 🔧", "Matricial", "Simulación", "VIF", "Diagnóstico", "Coeficientes"])
    with t[0]:
        mostrar(27, tipos=["tabla"])
    with t[1]:
        st.markdown("Efecto porcentual sobre el precio de **+1 unidad** de cada variable, manteniendo las demás constantes.")
        mostrar(28, tipos=["tabla"])
    with t[2]:
        w_calculadora()
    with t[3]:
        st.markdown(leer_md(29)); mostrar(30, expander_texto=False)
    with t[4]:
        st.markdown(leer_md(31)); mostrar(32)
    with t[5]:
        st.markdown(leer_md(33)); mostrar(34)
    with t[6]:
        mostrar(35)
    with t[7]:
        mostrar(26)
    puntos(["No significativas al 5 %: `FullBath` (p = 0.401), `TotRmsAbvGrd` (0.144) y `OpenPorchSF` (0.446).",
            "+1 punto de `OverallQual` ≈ **+6.5 %**; +1 año de antigüedad ≈ **−0.29 %**; aire central ≈ **+7.2 %**.",
            "VIF > 5 en `GarageCars` (5.5), `GrLivArea` (5.3) y `GarageArea` (5.2): colinealidad que infla errores estándar.",
            "Los coeficientes y errores estándar calculados «a mano» con (XᵀX)⁻¹ coinciden exactamente con `statsmodels`."])
    nota(25)


def pag_cualitativas():
    encabezado("5 · Variables cualitativas e interacciones", "Aire central, barrio y el caso antigüedad × aire acondicionado (H3)")
    metricas([("Interacción HouseAge × CentralAir", "p < 0.001"), ("R² sin → con interacción", "0.364 → 0.380"), ("R² sin barrio → con barrio", "0.526 → 0.750")])
    t = st.tabs(["¿Qué interacciones hay?", "Antigüedad × aire", "Barrio", "Compara barrios 🔧"])
    with t[0]:
        mostrar(38)
    with t[1]:
        c = st.columns(2)
        with c[0]:
            st.markdown("**Prueba F de modelos anidados**"); mostrar(40, tipos=["tabla"])
        with c[1]:
            mostrar(40, tipos=["texto"])
        mostrar(41)
    with t[2]:
        mostrar(43, tipos=["texto"], expander_texto=False); mostrar(43, tipos=["imagen"])
    with t[3]:
        w_barrio()
    puntos(["La interacción antigüedad × aire central es **muy significativa** (F = 36.5), pero el R² sube solo de 0.364 a 0.380: **significancia ≠ relevancia práctica**.",
            "Sin aire central la pendiente de la antigüedad no es distinta de 0 (+0.0021, p = 0.171); con aire central es ≈ −0.0074 log-puntos por año.",
            "Solo hay **95** casas sin aire central frente a 1,363 con aire: conviene recordarlo al interpretar.",
            "Añadir el barrio sube el R² de **0.526 a 0.750** (F = 68.0 con 19 gl): la ubicación importa mucho a igual superficie."])
    nota(37, 42)


def pag_nolineal():
    encabezado("6 · No linealidad: transformaciones y polinomios", "¿Qué variables muestran curvatura? Se desarrolla la antigüedad (H2)")
    metricas([("R² lineal", "0.345"), ("R² grado 2", "0.406"), ("p del término cúbico", "0.67"), ("Grado elegido por F", "2")])
    t = st.tabs(["Curvatura por variable", "Grados 1 a 5", "Ajustes", "Diagnóstico grado 2", "Grado en vivo 🔧"])
    with t[0]:
        mostrar(46)
    with t[1]:
        mostrar(48, tipos=["tabla"]); mostrar(48, tipos=["texto"], titulo_texto="Ver R², AIC, BIC y nº de condición")
    with t[2]:
        mostrar(49)
    with t[3]:
        mostrar(50)
    with t[4]:
        w_polinomio()
    puntos(["Para la antigüedad, el polinomio de **grado 2** mejora el R² de 0.345 a 0.406 (p < 0.0001); el cúbico ya no aporta (p = 0.67). AIC y BIC también se minimizan en el grado 2.",
            "Otras variables tienen p pequeño pero **ganan casi nada**: `GrLivArea` pasa de R² 0.526 a 0.540. De nuevo, significancia vs. relevancia.",
            "Con potencias crudas el número de condición explota (7.7 → 300,088 en grado 5): por eso en validación cruzada se usa una base ortogonal (Chebyshev)."])
    nota(45, 47)


def pag_splines():
    encabezado("7 · Splines", "Flexibilidad controlada: nodos, splines de regresión y spline de suavizado")
    t = st.tabs(["Ilustración con K nodos", "Splines sobre la antigüedad", "Spline de suavizado"])
    with t[0]:
        mostrar(53)
    with t[1]:
        mostrar(55, tipos=["imagen"]); mostrar(55, tipos=["texto"], titulo_texto="Ver R², AIC y BIC")
    with t[2]:
        mostrar(57)
    puntos(["Más nodos → curva más flexible (sobreajuste); pocos nodos → subajuste.",
            "B-spline (df = 6): R² 0.414; spline natural (df = 5): 0.407; polinomio grado 2: 0.406. **Casi no hay ganancia** sobre el cuadrático.",
            "El spline natural impone linealidad fuera de los nodos extremos: más estable en las edades extremas (pocas casas muy antiguas).",
            "En el spline de suavizado, λ controla la rugosidad; aquí se compara el elegido por GCV con λ = 0.001 y λ = 0.1."])
    nota(52, 54, 56)


def pag_cv():
    encabezado("8 · Validación cruzada", "El error de entrenamiento siempre mejora; la CV estima el error sobre datos no vistos")
    metricas([("LOOCV = fuerza bruta", "0.095324", "grado 2"), ("MSE CV grado 1", "0.105"), ("MSE CV grado 2", "0.095"), ("Partición", "729 / 729")])
    t = st.tabs(["LOOCV vs 10-fold", "Familias de modelos", "Fórmula cerrada", "Protocolo 9–13"])
    with t[0]:
        mostrar(62)
    with t[1]:
        st.markdown("**RMSE de validación cruzada repetida (10 pliegues × 5 repeticiones)**"); mostrar(64)
    with t[2]:
        mostrar(60, expander_texto=False); st.latex(r"\mathrm{CV}_{(n)}=\frac1n\sum_i\left(\frac{y_i-\hat y_i}{1-h_{ii}}\right)^2")
    with t[3]:
        st.markdown(leer_md(65)); mostrar(66, expander_texto=False)
    puntos(["LOOCV y 10-fold **coinciden**: el mínimo está en el grado 2 (≈ 0.095); el grado 1 queda en 0.105.",
            "La fórmula cerrada con la diagonal del *hat* da exactamente lo mismo que reajustar 1,458 veces.",
            "Con una sola variable, spline y polinomio grado 2 predicen igual (RMSE CV ≈ 0.308–0.309) y mejor que el lineal (0.324).",
            "Desde aquí todo se evalúa con una partición fija 50/50: la prueba solo se toca en la comparación final."])
    nota(59, 61, 63)


def pag_subconjuntos():
    encabezado("9 · Selección de subconjuntos de variables", "Búsqueda exhaustiva sobre las 18 curadas (2¹⁸ − 1 = 262,143 modelos), forward, backward y CV")
    metricas([("Modelos evaluados", "262,143", "en 0.53 s"), ("Óptimo R² aj.", "15"), ("Óptimo Cp", "13"), ("Óptimo BIC", "11"), ("CV mín. / 1-SE", "15 / 8")])
    t = st.tabs(["Explorador 🔧", "Criterios", "Forward y backward", "Validación cruzada", "Modelo final (BIC)"])
    with t[0]:
        w_subconjunto()
    with t[1]:
        mostrar(69); mostrar(70)
    with t[2]:
        mostrar(72, expander_texto=False)
    with t[3]:
        mostrar(74)
    with t[4]:
        mostrar(75, expander_texto=False)
    puntos(["Los criterios no coinciden: **R² ajustado 15, Cp 13, BIC 11**. El BIC penaliza más la complejidad → modelo más parsimonioso.",
            "Con CV, el mínimo está en 15 variables y la regla **1-SE** elige solo **8**.",
            "Forward queda hasta **10.6 %** por encima del RSS óptimo; backward hasta **4.7 %**.",
            "Advertencia: los valores p del modelo final **no** consideran que las variables se eligieron con los mismos datos (inferencia post-selección)."])
    nota(68, 71, 73)


def pag_regularizacion():
    encabezado("10 · Regularización: Ridge, Lasso, Lasso adaptativo y Garrote no negativo", "157 columnas, estandarizadas · α elegido por CV de 10 pliegues en el entrenamiento")
    metricas([("RMSE MCO", "0.130"), ("RMSE Ridge", "0.125"), ("RMSE Lasso (mín.)", "0.119"), ("Variables Lasso (mín. / 1-SE)", "64 / 44")])
    t = st.tabs(["Ridge y Lasso en vivo 🔧", "Soft-thresholding", "Trayectorias", "Elección de α", "Comparación", "Coeficientes", "Simulación"])
    with t[0]:
        w_regularizacion()
    with t[1]:
        mostrar(78, expander_texto=False); st.markdown(leer_md(83)); mostrar(84, expander_texto=False)
    with t[2]:
        mostrar(80)
    with t[3]:
        mostrar(82, expander_texto=False)
    with t[4]:
        mostrar(86)
    with t[5]:
        mostrar(87, expander_texto=False)
    with t[6]:
        st.markdown(leer_md(88)); mostrar(89, expander_texto=False); mostrar(90, expander_texto=False)
    puntos(["Con 157 columnas muy relacionadas, **la regularización ayuda**: RMSE de prueba MCO 0.130 → Ridge 0.125 → Lasso 0.119.",
            "Lasso anula **93** de 157 coeficientes con la regla del mínimo y **113** con la regla 1-SE; el adaptativo, 102; el garrote, 94.",
            "Ridge **encoge** sin anular; Lasso encoge y **selecciona**.",
            "En la simulación (n = 500, p = 100, 20 % activas) el error relativo medio es: MCO 1.271, Ridge 1.165, Lasso 1.111, garrote 1.117, adaptativo 1.116.",
            "El Lasso «a mano» (descenso por coordenadas) coincide con `scikit-learn`."])
    nota(77, 79, 81, 85)


def pag_pca():
    encabezado("11 · Componentes principales (PCA) y regresión por componentes", "Covarianza vs. correlación, cuántas componentes retener y PCR")
    metricas([("PC1 con covarianza", "62.4 %"), ("PC1 con correlación", "26.1 %"), ("Kaiser (λ > 1)", "10 comp."), ("80 % de varianza", "15 comp."), ("Corr. PC1 – LogPrice", "0.915")])
    t = st.tabs(["Covarianza vs correlación", "¿Cuántas componentes?", "Interpretación", "PCR"])
    with t[0]:
        mostrar(93, expander_texto=False)
    with t[1]:
        mostrar(95, expander_texto=False)
    with t[2]:
        mostrar(97)
    with t[3]:
        mostrar(99, expander_texto=False)
    puntos(["Con covarianzas domina la variable de mayor escala (PC1 = 62.4 %); con correlaciones todas pesan igual (PC1 = 26.1 %): conviene **estandarizar**.",
            "Regla de Kaiser: **10** componentes; para llegar al 80 % de la varianza hacen falta **15**.",
            "PC1 se relaciona fuertemente con el precio (r = 0.915).",
            "La CV de la regresión por componentes elige **M = 157**, es decir, equivale a MCO (RMSE 0.1296): PCR **no mejora** aquí."])
    nota(92, 94, 96, 98)


def pag_bootstrap():
    encabezado("12 · Bootstrap: incertidumbre y estabilidad", "Extensión del curso: remuestreo con reemplazo")
    metricas([("Remuestreos (coeficientes)", "2,000"), ("EE boot/clásico máx.", "1.52", "OpenPorchSF"), ("Estables (≥ 90 %)", "35 de 157"), ("Inestables (< 50 %)", "97 de 157")])
    t = st.tabs(["Bootstrap en vivo 🔧", "IC de coeficientes", "Estabilidad de Lasso"])
    with t[0]:
        w_bootstrap()
    with t[1]:
        mostrar(102, tipos=["tabla"]); mostrar(103)
    with t[2]:
        mostrar(105, tipos=["texto"], expander_texto=False)
        c = st.columns([3, 2])
        with c[0]:
            mostrar(105, tipos=["imagen"])
        with c[1]:
            st.markdown("**Variables más estables**"); mostrar(105, tipos=["tabla"])
    puntos(["**Idea:** remuestrear las casas con reemplazo, reajustar y repetir; la dispersión de los resultados mide la incertidumbre sin suponer normalidad.",
            "Los errores estándar bootstrap llegan a **1.5×** los clásicos en `OpenPorchSF` y **1.4×** en `CentralAir`: ahí los supuestos clásicos no se sostienen del todo.",
            "En la mayoría de coeficientes ambos intervalos casi coinciden.",
            "Estabilidad de Lasso (200 remuestreos): **35** variables aparecen en ≥ 90 % de los remuestreos, **60** en ≥ 50 % y **97** en menos de la mitad → «las variables que Lasso eligió» dependen en parte de la muestra."])
    nota(101, 104)


def pag_comparacion():
    encabezado("13 · Comparación final de modelos", "Mismo protocolo para todos: ajuste en el 50 % de entrenamiento, evaluación en el 50 % de prueba")
    metricas([("Mejor", "Lasso (mínimo)"), ("Error típico", "12.6 %"), ("MCO 157 cols.", "13.8 %"), ("Regresión simple", "32.0 %"), ("Solo promedio", "47.8 %")])
    t = st.tabs(["Ranking", "Incertidumbre 🔧", "10 particiones"])
    with t[0]:
        mostrar(108, tipos=["tabla"], idx=None)
        st.caption("*Error aprox. (%) = (e^RMSE − 1) × 100*: error típico expresado como porcentaje del precio.")
    with t[1]:
        w_comparacion(); mostrar(110, tipos=["tabla"])
    with t[2]:
        mostrar(113, tipos=["texto"], expander_texto=False)
        c = st.columns([3, 2])
        with c[0]:
            mostrar(113, tipos=["imagen"])
        with c[1]:
            mostrar(113, tipos=["tabla"])
    puntos(["**Lasso (mínimo)** tiene el menor error de prueba: **12.6 %** del precio. Lasso adaptativo, 12.8 % (el bootstrap pareado no los distingue).",
            "MCO con 157 columnas: **13.8 %**; regresión simple: **32.0 %**; solo el promedio: **47.8 %**.",
            "Con **10 particiones aleatorias** Lasso (mín.) gana **6** veces, el adaptativo 3 y el garrote 1.",
            "Interpretar → bloque curado / subconjunto BIC (14.4 %) o Lasso; predecir → Lasso. El aditivo con splines (14.1 %) aporta poco sobre el lineal curado (14.3 %)."])
    nota(107, 109, 112)


def pag_conclusiones():
    encabezado("14 · Conclusiones, limitaciones y trabajo futuro", "Evidencia por hipótesis (borrador para ajustar con tu redacción)")
    filas = [
        ("H1 · Superficie y calidad dominan el precio", "Sí, con matices",
         "Mayor correlación con log(precio): `OverallQual` 0.82 y `GrLivArea` 0.73. En Lasso (mín.) los mayores coeficientes estandarizados son `GrLivArea` (0.121) y `OverallQual` (0.089); antigüedad y terreno también pesan. El barrio sube el R² de 0.53 a 0.75."),
        ("H2 · No linealidad", "Sí, en la antigüedad",
         "Grado 2: R² 0.345 → 0.406 (cúbico p = 0.67); LOOCV y 10-fold minimizan en grado 2. Splines casi no añaden. En otras variables la curvatura gana poco."),
        ("H3 · Interacción antigüedad × aire", "Significativa, poco relevante",
         "F = 36.5 (p < 0.001) pero R² 0.364 → 0.380. Solo 95 casas sin aire central."),
        ("H4 · Colinealidad y regularización", "Parcialmente",
         "Ridge (0.125) y Lasso (0.119) mejoran a MCO (0.130) con 157 columnas. PCR elige M = 157: equivale a MCO."),
        ("H5 · Estabilidad de Lasso", "Sí",
         "35 variables en ≥ 90 % de remuestreos; 97 en menos de la mitad."),
    ]
    st.dataframe(pd.DataFrame(filas, columns=["Hipótesis", "Veredicto (borrador)", "Evidencia"]).set_index("Hipótesis"), width="stretch")
    st.success("**Mejor modelo:** Lasso (mínimo), error típico de prueba ≈ **12.6 %** del precio. Para interpretar, el bloque curado o el subconjunto por BIC (≈ 14.4 %).")
    txt = leer_md(115)
    c = st.columns(2)
    with c[0]:
        st.markdown("### 14.2 Limitaciones\n" + txt.split("### 14.2 Limitaciones")[1].split("### 14.3")[0])
    with c[1]:
        st.markdown("### 14.3 Trabajo futuro\n" + txt.split("### 14.3 Trabajo futuro")[1])
    st.markdown("---")
    st.markdown(leer_md(116))


PAGINAS = {
    "🏠 Inicio": pag_inicio,
    "0 · Planteamiento": pag_planteamiento,
    "2 · Datos y exploración": pag_datos,
    "3 · Regresión simple 🔧": pag_simple,
    "4 · Regresión múltiple 🔧": pag_multiple,
    "5 · Cualitativas e interacciones 🔧": pag_cualitativas,
    "6 · No linealidad 🔧": pag_nolineal,
    "7 · Splines": pag_splines,
    "8 · Validación cruzada": pag_cv,
    "9 · Selección de variables 🔧": pag_subconjuntos,
    "10 · Ridge y Lasso 🔧": pag_regularizacion,
    "11 · PCA y PCR": pag_pca,
    "12 · Bootstrap 🔧": pag_bootstrap,
    "13 · Comparación final 🔧": pag_comparacion,
    "14 · Conclusiones": pag_conclusiones,
}

with st.sidebar:
    st.markdown("### 🏠 Ames, Iowa")
    st.caption("Proyecto final · Estadística Avanzada")
    pagina = st.radio("Sección", list(PAGINAS), label_visibility="collapsed", key="pagina")
    st.divider()
    st.caption("🔧 = incluye widgets en vivo\n\nLos resultados provienen del notebook `Proyecto_Final_Ames.ipynb`.")

PAGINAS[pagina]()
