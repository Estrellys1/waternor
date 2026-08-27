import io
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from ml_utils import prepare_supervised_data, eligibility, chronological_split, build_model, evaluate_model, bootstrap_ci

st.set_page_config(page_title="BioPath-Sentinel Water", page_icon="💧", layout="wide")
st.title("💧 BioPath-Sentinel Water")
st.caption("Vigilancia computacional de norovirus y calidad operativa en agua potable")

REQUIRED = ["timestamp", "sample_point"]
OPTIONAL_NUM = ["ph", "turbidity_ntu", "temperature_c", "flow_m3h", "residual_chlorine_mg_l", "norovirus_gc_l"]
OPTIONAL_CAT = ["norovirus_detected", "lab_method", "sample_id"]

with st.sidebar:
    st.header("Configuración de control")
    ph_min = st.number_input("pH mínimo", value=6.5, step=0.1)
    ph_max = st.number_input("pH máximo", value=9.5, step=0.1)
    turbidity_max = st.number_input("Turbidez máxima (NTU)", value=1.0, min_value=0.0, step=0.1)
    chlorine_min = st.number_input("Desinfectante residual mínimo (mg/L)", value=0.2, min_value=0.0, step=0.1)
    mad_cutoff = st.number_input("Umbral de anomalía robusta (MAD)", value=3.5, min_value=1.0, step=0.5)
    st.info("Los límites son configurables. Deben ser revisados por el responsable técnico según normativa y proceso aplicables.")

st.subheader("1. Cargar datos reales")
st.write("La aplicación no incluye datos simulados. Descargue la plantilla, complétela con datos reales y súbala en CSV.")
template = pd.DataFrame(columns=REQUIRED + OPTIONAL_NUM + OPTIONAL_CAT)
st.download_button("Descargar plantilla CSV", template.to_csv(index=False).encode("utf-8"), "plantilla_agua_potable.csv", "text/csv")
file = st.file_uploader("Archivo CSV", type=["csv"])

if file is None:
    st.info("Esperando un archivo. Campos obligatorios: timestamp y sample_point. Norovirus debe proceder de un resultado de laboratorio.")
    st.stop()

try:
    df = pd.read_csv(file)
except Exception as exc:
    st.error(f"No se pudo leer el CSV: {exc}")
    st.stop()

missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    st.error("Faltan columnas obligatorias: " + ", ".join(missing))
    st.stop()

# Quality control
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
for c in OPTIONAL_NUM:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
if "norovirus_detected" in df.columns:
    norm = df["norovirus_detected"].astype(str).str.strip().str.lower()
    mapping = {"true": True, "1": True, "yes": True, "si": True, "sí": True, "detected": True,
               "false": False, "0": False, "no": False, "not detected": False, "no detectado": False}
    df["norovirus_detected_clean"] = norm.map(mapping)

quality = {
    "Filas": len(df),
    "Fechas inválidas": int(df["timestamp"].isna().sum()),
    "Puntos vacíos": int(df["sample_point"].isna().sum()),
    "Duplicados completos": int(df.duplicated().sum()),
}
st.subheader("2. Control de calidad")
cols = st.columns(len(quality))
for col, (k, v) in zip(cols, quality.items()):
    col.metric(k, v)

valid = df.dropna(subset=["timestamp", "sample_point"]).copy()
valid = valid.drop_duplicates()
if valid.empty:
    st.error("No quedan registros válidos después del control de calidad.")
    st.stop()

# Deterministic operational rules
flags = pd.DataFrame(index=valid.index)
if "ph" in valid:
    flags["flag_ph"] = (valid["ph"] < ph_min) | (valid["ph"] > ph_max)
if "turbidity_ntu" in valid:
    flags["flag_turbidity"] = valid["turbidity_ntu"] > turbidity_max
if "residual_chlorine_mg_l" in valid:
    flags["flag_chlorine"] = valid["residual_chlorine_mg_l"] < chlorine_min
if "norovirus_detected_clean" in valid:
    flags["flag_norovirus"] = valid["norovirus_detected_clean"].fillna(False)

# Robust anomaly detection by sample point. Requires >=5 non-missing values in a group.
def robust_flag(s, cutoff):
    med = s.median()
    mad = (s - med).abs().median()
    if s.notna().sum() < 5 or pd.isna(mad) or mad == 0:
        return pd.Series(False, index=s.index)
    robust_z = 0.6745 * (s - med).abs() / mad
    return robust_z > cutoff

for c in [x for x in OPTIONAL_NUM if x in valid.columns]:
    flags[f"anomaly_{c}"] = valid.groupby("sample_point", group_keys=False)[c].apply(lambda s: robust_flag(s, mad_cutoff))

flag_cols = list(flags.columns)
valid = valid.join(flags)
valid["alert"] = valid[flag_cols].fillna(False).any(axis=1) if flag_cols else False
valid["alert_reasons"] = flags.fillna(False).apply(lambda r: ", ".join([c for c, val in r.items() if val]), axis=1) if flag_cols else ""

st.subheader("3. Vigilancia y alertas")
a, b, c = st.columns(3)
a.metric("Registros válidos", len(valid))
b.metric("Registros con alerta", int(valid["alert"].sum()))
c.metric("Puntos monitorizados", int(valid["sample_point"].nunique()))

if "norovirus_detected_clean" in valid:
    positives = int(valid["norovirus_detected_clean"].fillna(False).sum())
    st.metric("Resultados de laboratorio: norovirus detectado", positives)

points = ["Todos"] + sorted(valid["sample_point"].astype(str).unique().tolist())
selected = st.selectbox("Punto de muestreo", points)
view = valid if selected == "Todos" else valid[valid["sample_point"].astype(str) == selected]

plot_vars = [x for x in OPTIONAL_NUM if x in view.columns and view[x].notna().any()]
if plot_vars:
    variable = st.selectbox("Variable para tendencia", plot_vars)
    chart = view.sort_values("timestamp").set_index("timestamp")[[variable]]
    st.line_chart(chart)
else:
    st.warning("No hay variables numéricas disponibles para representar tendencias.")

st.dataframe(view.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)

alerts = valid[valid["alert"]].sort_values("timestamp", ascending=False)
st.download_button("Descargar alertas CSV", alerts.to_csv(index=False).encode("utf-8"), "alertas_agua_potable.csv", "text/csv")


st.subheader("4. Aprendizaje automático supervisado")
st.write("El modelo aprende únicamente de registros reales que tengan resultado de laboratorio en `norovirus_detected`. La concentración viral no se usa como predictor porque sería información del propio resultado analítico.")

labeled, ml_features = prepare_supervised_data(valid)
ok_ml, reason_ml = eligibility(labeled, ml_features, min_rows=60, min_class=10)

m1, m2, m3 = st.columns(3)
m1.metric("Registros etiquetados", len(labeled))
m2.metric("Variables predictoras", len(ml_features))
minority = int(labeled["norovirus_detected_clean"].value_counts().min()) if not labeled.empty and labeled["norovirus_detected_clean"].nunique() == 2 else 0
m3.metric("Clase minoritaria", minority)

if not ok_ml:
    st.warning("Modelo no entrenado: " + reason_ml)
    st.caption("Requisito de seguridad metodológica: ≥60 registros etiquetados, ≥10 por clase, dos clases y al menos una variable operativa. No se generan predicciones artificiales.")
else:
    threshold = st.slider("Umbral de clasificación", 0.10, 0.90, 0.50, 0.05)
    try:
        train, test = chronological_split(labeled, test_fraction=0.25)
        model = build_model()
        model.fit(train[ml_features], train["norovirus_detected_clean"].astype(bool))
        metrics, test_prob, test_pred = evaluate_model(
            model, test[ml_features], test["norovirus_detected_clean"].astype(bool), threshold
        )
        st.success(f"Validación temporal completada: {len(train)} registros para entrenamiento y {len(test)} posteriores para prueba.")

        metric_names = {
            "roc_auc": "Área ROC",
            "balanced_accuracy": "Exactitud balanceada",
            "sensitivity": "Sensibilidad",
            "specificity": "Especificidad",
        }
        metric_cols = st.columns(4)
        for col, key in zip(metric_cols, metric_names):
            lo, hi = bootstrap_ci(test["norovirus_detected_clean"], test_prob, key, threshold=threshold)
            value = metrics[key]
            delta = f"IC95% {lo:.2f}–{hi:.2f}" if np.isfinite(lo) else "IC no estimable"
            col.metric(metric_names[key], f"{value:.2f}", delta)

        st.write("Matriz de confusión del conjunto de prueba")
        cm = pd.DataFrame(
            [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
            index=["Real: no detectado", "Real: detectado"],
            columns=["Predicho: no detectado", "Predicho: detectado"],
        )
        st.dataframe(cm, use_container_width=True)
        st.caption(f"Brier score: {metrics['brier_score']:.3f}. Valores menores indican probabilidades mejor calibradas; debe interpretarse junto con discriminación y tamaño muestral.")

        # Refit on all labeled data only after an honest out-of-time evaluation.
        final_model = build_model()
        final_model.fit(labeled[ml_features], labeled["norovirus_detected_clean"].astype(bool))
        valid["ml_risk_probability"] = final_model.predict_proba(valid[ml_features])[:, 1]
        valid["ml_risk_flag"] = valid["ml_risk_probability"] >= threshold

        scored = valid[["timestamp", "sample_point"] + ml_features + ["ml_risk_probability", "ml_risk_flag"]].copy()
        st.dataframe(scored.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
        st.download_button("Descargar puntuaciones ML", scored.to_csv(index=False).encode("utf-8"), "puntuaciones_ml_agua.csv", "text/csv")

        import io
        model_buffer = io.BytesIO()
        joblib.dump({"model": final_model, "features": ml_features, "threshold": threshold}, model_buffer)
        st.download_button("Descargar modelo entrenado", model_buffer.getvalue(), "modelo_norovirus.joblib", "application/octet-stream")
    except ValueError as exc:
        st.warning("No se pudo validar el modelo: " + str(exc))


st.subheader("5. Alcance y trazabilidad")
st.warning("Esta herramienta apoya la vigilancia. No determina por sí sola la potabilidad ni detecta norovirus sin un resultado analítico de laboratorio validado.")
st.caption("El indicador estructural de 96,47 % de residuos en regiones favorecidas valida la geometría del modelo molecular informado por BioPath-Sentinel; no mide sensibilidad, especificidad ni concentración viral en agua.")
