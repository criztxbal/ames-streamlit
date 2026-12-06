"""
Extrae los RESULTADOS ya calculados del notebook (figuras, tablas y textos) y
genera unos pocos archivos de datos pequeños para los widgets interactivos.

Se ejecuta UNA vez (o cada vez que cambies el notebook):

    python extraer_resultados.py

Salida:
    resultados/            figuras .png, tablas .csv, textos .txt, markdown y manifest.json
    datos/ames_limpio.csv  datos depurados (para los widgets en vivo)
    datos/particion.npz    partición 50/50 estandarizada (para Ridge/Lasso en vivo)
"""
import base64, io, json, os, re, shutil, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).parent
NB = RAIZ / "Proyecto_Final_Ames.ipynb"
OUT = RAIZ / "resultados"
DATOS = RAIZ / "datos"

nb = json.loads(NB.read_text(encoding="utf-8"))
cells = nb["cells"]

# ------------------------------------------------------------------ 1) salidas
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()
DATOS.mkdir(exist_ok=True)

manifest = {}
for i, c in enumerate(cells):
    if c["cell_type"] == "markdown":
        (OUT / f"md_{i:03d}.md").write_text("".join(c["source"]), encoding="utf-8")
        continue
    if c["cell_type"] != "code":
        continue
    items = []
    for j, o in enumerate(c.get("outputs", [])):
        tipo = o.get("output_type")
        if tipo == "stream":
            txt = "".join(o["text"]).strip("\n")
            if txt.strip():
                f = f"c{i:03d}_{j}.txt"
                (OUT / f).write_text(txt, encoding="utf-8")
                items.append({"tipo": "texto", "archivo": f})
        elif tipo in ("display_data", "execute_result"):
            data = o.get("data", {})
            if "image/png" in data:
                f = f"c{i:03d}_{j}.png"
                (OUT / f).write_bytes(base64.b64decode(data["image/png"]))
                items.append({"tipo": "imagen", "archivo": f})
            elif "text/html" in data:
                html = "".join(data["text/html"])
                try:
                    t = pd.read_html(io.StringIO(html), index_col=0)[0]
                except Exception:
                    continue
                if isinstance(t.columns, pd.MultiIndex):        # índice con nombre -> 2 filas de encabezado
                    t.columns = [a for a, _ in t.columns]
                f = f"c{i:03d}_{j}.csv"
                t.to_csv(OUT / f, encoding="utf-8")
                items.append({"tipo": "tabla", "archivo": f})
    if items:
        manifest[str(i)] = items
(OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"[1/2] {sum(len(v) for v in manifest.values())} salidas extraídas de {len(manifest)} celdas -> {OUT}/")

# ------------------------------------------------- 2) datos para widgets en vivo
# Se reutiliza EXACTAMENTE el código del notebook (configuración, limpieza, partición).
if not (RAIZ / "train.csv").exists():
    raise SystemExit("Falta train.csv junto al notebook (descárgalo de Kaggle).")
os.chdir(RAIZ)
import contextlib
ns = {}
with contextlib.redirect_stdout(io.StringIO()):
    for k in (3, 5, 7, 9, 66, 78):             # setup, lectura, limpieza, bloques, partición, estandarización
        exec("".join(cells[k]["source"]), ns)

df = ns["df"]
cols = ["LogPrice", "GLA100", "Age10"] + ns["CURATED"] + ["Neighborhood"]
out = df[cols].copy()
out.insert(0, "SalePrice", np.exp(df["LogPrice"]).round(0))
out.to_csv(DATOS / "ames_limpio.csv", index_label="Id", encoding="utf-8")

Z_tr, Z_te, y_tr, y_te = ns["Z_tr"], ns["Z_te"], ns["y_tr"], ns["y_te"]
np.savez_compressed(DATOS / "particion.npz", Z_tr=Z_tr, Z_te=Z_te, y_tr=y_tr, y_te=y_te,
                    nombres=np.array(ns["FULL"]))
print(f"[2/2] datos/ames_limpio.csv ({out.shape[0]} casas) y datos/particion.npz ({Z_tr.shape[0]}+{Z_te.shape[0]} casas × {Z_tr.shape[1]} columnas)")
