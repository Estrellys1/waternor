# BioPath-Sentinel Water ML

Aplicación Streamlit para vigilancia de agua potable con aprendizaje automático supervisado, alineada con BIND Grupo 8, ID28.

## Archivos
- `app.py`: interfaz, control de calidad, reglas, anomalías y panel ML.
- `ml_utils.py`: preparación, elegibilidad, regresión logística, validación temporal, métricas e intervalos bootstrap.
- `plantilla_agua_potable.csv`: esquema de entrada, sin datos inventados.
- `METODOLOGIA_ML.md`: metodología y limitaciones.
- `requirements.txt`: dependencias.

## Ejecutar
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Integrar en la app existente
Copie `app.py`, `ml_utils.py` y `requirements.txt` al repositorio. Si la app es multipágina, coloque `app.py` en `pages/` y mantenga `ml_utils.py` en la raíz o ajuste la importación.

## Condición para entrenar
El sistema no entrena si faltan datos reales: exige al menos 60 registros etiquetados, 10 por clase, dos clases y una variable operativa utilizable. Estos mínimos son una barrera técnica preliminar, no garantía de validez clínica u operativa.
