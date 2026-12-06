# 🏠 ¿Qué determina el precio de una vivienda? — Presentación interactiva (Ames, Iowa)

Presentación en **Streamlit** de los resultados del proyecto final de Estadística Avanzada
(`Proyecto_Final_Ames.ipynb`): regresión simple y múltiple, interacciones, no linealidad, splines,
validación cruzada, selección de variables, Ridge/Lasso, PCA/PCR, *bootstrap* y comparación final.

## Qué hay en el repositorio

| Archivo / carpeta | Para qué sirve |
|---|---|
| `app.py` | La app de Streamlit. |
| `resultados/` | Figuras, tablas, textos y markdown **extraídos del notebook** (lo que muestra la app). |
| `datos/` | Datos depurados y partición 50/50 estandarizada, para los widgets en vivo. |
| `extraer_resultados.py` | Regenera `resultados/` y `datos/` a partir del notebook. |
| `Proyecto_Final_Ames.ipynb` | El notebook completo. |
| `requirements.txt` | Dependencias. |

La app **no necesita `train.csv`** ni vuelve a ejecutar el notebook: arranca en segundos.

## Correr en tu computadora

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Si cambias el notebook

1. Vuelve a ejecutarlo completo (así se guardan las salidas nuevas).
2. Pon `train.csv` junto al notebook y corre `python extraer_resultados.py`.
3. Haz commit de `resultados/` y `datos/`.

## Subir a GitHub

```bash
cd ames-streamlit
git init
git add .
git commit -m "Presentación interactiva del proyecto Ames"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/ames-streamlit.git
git push -u origin main
```
(Antes crea en github.com un repositorio **vacío** llamado `ames-streamlit`, sin README ni `.gitignore`.)

## Publicar en Streamlit Community Cloud (gratis)

1. Entra a <https://share.streamlit.io> con tu cuenta de GitHub.
2. **Create app** → repositorio `TU_USUARIO/ames-streamlit`, rama `main`, archivo principal `app.py`.
3. **Deploy**. En 1–3 minutos tendrás un enlace público para compartir.
