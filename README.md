# Regresión Logística · Rendimiento Estudiantil

Aplicación web interactiva construida con **Streamlit** que predice si un alumno aprueba o reprueba (`pass_fail_enc`) usando un modelo de regresión logística entrenado con datos reales de 500 estudiantes almacenados en Supabase.

## Características

- **Evaluación del modelo** — Accuracy, Precision, Recall, F1-Score y ROC-AUC con indicadores de nivel (Excelente / Bueno / Aceptable / Débil)
- **Análisis de coeficientes** — Coeficientes β estandarizados, valores p (Wald test) y significancia estadística
- **Predicción manual** — Ingresa el perfil de un alumno y obtén la probabilidad de aprobar en tiempo real
- Tema visual oscuro con paleta consistente

## Tecnologías

- Python 3.10+
- Streamlit
- scikit-learn
- pandas / numpy
- matplotlib / seaborn
- scipy
- Supabase (base de datos)

## Variables del modelo

| Variable | Tipo | Descripción |
|---|---|---|
| `study_hours_per_week` | Numérico | Horas de estudio por semana |
| `attendance_rate` | Numérico | Tasa de asistencia (%) |
| `past_exam_scores` | Numérico | Puntaje en exámenes anteriores |
| `parental_enc` | Ordinal | Nivel educativo de los padres (1–4) |
| `internet_enc` | Binario | Acceso a internet (0/1) |
| `extracurricular_enc` | Binario | Actividades extracurriculares (0/1) |
| `gender_enc` | Binario | Género (0=Male, 1=Female) |
| `pass_fail_enc` | **Target** | Aprueba (1) / Reprueba (0) |

## Instalación local

```bash
git clone https://github.com/StephanoEscobarLoayza/Rendimiento-Estudiantil-Rlog
cd Rendimiento-Estudiantil-Rlog
pip install -r requirements.txt
```

Crea el archivo `.streamlit/secrets.toml` con tus credenciales:

```toml
SUPABASE_URL = "tu_url_de_supabase"
SUPABASE_KEY = "tu_anon_key"
```

Luego ejecuta:

```bash
streamlit run rlogistica.py
```

## Deploy

La aplicación está desplegada en **Streamlit Cloud**.
