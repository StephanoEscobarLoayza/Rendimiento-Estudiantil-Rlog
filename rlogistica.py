import streamlit as st
import pandas as pd
import numpy as np
from supabase import create_client
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import scipy.stats as stats
import warnings

warnings.filterwarnings("ignore")

# ── Configuración de página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Regresión Logística · Rendimiento Estudiantil",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paleta de colores ──────────────────────────────────────────────────────────
DARK        = "#0e1117"
CARD        = "#161b27"
CARD2       = "#1c2235"
BORDER      = "#252d42"
PURPLE      = "#7c5cbf"
PURPLE_L    = "#c09af0"
PURPLE_D    = "#4a3575"
GREEN       = "#4caf7d"
GREEN_D     = "#2d6b4a"
BLUE        = "#3fa7d6"
RED         = "#e0645a"
RED_D       = "#8c3030"
ORANGE      = "#f0a500"
TEXT        = "#f0f2f8"
MUTED       = "#7a84a0"
MUTED2      = "#4a5168"

plt.rcParams.update({
    "figure.facecolor":  DARK,
    "axes.facecolor":    CARD,
    "axes.edgecolor":    BORDER,
    "axes.labelcolor":   MUTED,
    "xtick.color":       MUTED,
    "ytick.color":       MUTED,
    "text.color":        TEXT,
    "grid.color":        BORDER,
    "grid.alpha":        0.6,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ── CSS global ─────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
  /* ── Ocultar barra blanca superior de Streamlit ── */
  [data-testid="stHeader"]                   {{ background: transparent; border: none; }}
  [data-testid="stToolbar"]                  {{ display: none; }}
  #MainMenu                                  {{ visibility: hidden; }}
  header[data-testid="stHeader"]             {{ background: {DARK} !important; box-shadow: none; }}
  .stDeployButton                            {{ display: none; }}

  /* ── Fondo general ── */
  html, body, [data-testid="stAppViewContainer"],
  [data-testid="stApp"]                      {{ background: {DARK} !important; }}
  [data-testid="stSidebar"]                  {{ background: {CARD} !important; border-right: 1px solid {BORDER}; }}
  [data-testid="stSidebar"] > div            {{ background: {CARD} !important; }}
  [data-testid="stSidebarContent"]           {{ background: {CARD} !important; }}
  .block-container                           {{ padding: 1.8rem 2rem 3rem; max-width: 1300px; }}

  /* ── Tipografía ── */
  h1, h2, h3, h4 {{ color: {TEXT}; font-weight: 800; }}
  p, span, label  {{ color: {TEXT}; }}

  /* ── Tabs ── */
  .stTabs [data-baseweb="tab-list"]  {{ gap: 6px; background: {CARD}; padding: 6px 8px;
                                         border-radius: 10px; border: 1px solid {BORDER}; }}
  .stTabs [data-baseweb="tab"]       {{ background: transparent; color: {MUTED}; border-radius: 7px;
                                         padding: 8px 20px; font-size: 0.85rem; font-weight: 600;
                                         border: none; }}
  .stTabs [aria-selected="true"]     {{ background: {PURPLE_D}; color: {PURPLE_L} !important; }}
  .stTabs [data-baseweb="tab-panel"] {{ padding-top: 1.2rem; }}

  /* ── Botón primario ── */
  .stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, {PURPLE}, {PURPLE_D}) !important;
    color: #fff !important; border: none !important; border-radius: 8px;
    font-weight: 700; font-size: 0.9rem; padding: 10px 0;
    transition: opacity .2s;
  }}
  .stButton > button[kind="primary"]:hover {{ opacity: .85; }}

  /* ── Sliders ── */
  .stSlider [data-baseweb="slider"] {{ accent-color: {PURPLE}; }}
  [data-testid="stSlider"] label    {{ color: {TEXT} !important; font-size: 0.83rem; }}
  [data-testid="stSlider"] p        {{ color: {MUTED} !important; font-size: 0.78rem; }}

  /* ── Selectbox (Educación parental) ── */
  [data-testid="stSelectbox"] label              {{ color: {TEXT} !important; font-size: 0.83rem; font-weight: 600; }}
  [data-testid="stSelectbox"] > div > div        {{ background: {CARD2} !important; border: 1px solid {BORDER} !important;
                                                     border-radius: 8px !important; color: {TEXT} !important; }}
  [data-testid="stSelectbox"] [data-baseweb="select"] > div
                                                 {{ background: {CARD2} !important; border: 1px solid {BORDER} !important;
                                                     border-radius: 8px !important; }}
  [data-testid="stSelectbox"] span               {{ color: {TEXT} !important; }}
  [data-testid="stSelectbox"] svg                {{ fill: {MUTED} !important; }}
  /* Dropdown list */
  [data-baseweb="popover"] ul                    {{ background: {CARD2} !important; border: 1px solid {BORDER}; border-radius: 8px; }}
  [data-baseweb="popover"] li                    {{ background: {CARD2} !important; color: {TEXT} !important; }}
  [data-baseweb="popover"] li:hover              {{ background: {PURPLE_D} !important; }}

  /* ── Toggles ── */
  [data-testid="stToggle"] label  {{ color: {TEXT} !important; font-size: 0.82rem; }}
  [data-testid="stToggle"] p      {{ color: {TEXT} !important; }}
  [data-baseweb="toggle"]         {{ background: {MUTED2} !important; }}
  input:checked + div[data-baseweb="toggle"]
                                  {{ background: {PURPLE} !important; }}


  /* ── Métricas nativas ── */
  div[data-testid="metric-container"] label {{ color: {MUTED} !important; }}
  div[data-testid="metric-container"] div   {{ color: {TEXT}  !important; }}

  /* Tarjetas de métricas */
  .kpi-row {{ display: flex; gap: 12px; margin-bottom: 1.4rem; }}
  .kpi-card {{
    flex: 1; background: {CARD}; border: 1px solid {BORDER};
    border-radius: 12px; padding: 18px 16px; text-align: center;
    position: relative; overflow: hidden;
  }}
  .kpi-card::before {{
    content: ''; position: absolute; top: 0; left: 0; right: 0;
    height: 3px; border-radius: 12px 12px 0 0;
  }}
  .kpi-card.purple::before {{ background: {PURPLE}; }}
  .kpi-card.green::before  {{ background: {GREEN}; }}
  .kpi-card.blue::before   {{ background: {BLUE}; }}
  .kpi-card.orange::before {{ background: {ORANGE}; }}
  .kpi-val {{
    font-size: 2.1rem; font-weight: 900; line-height: 1.1; margin-bottom: 4px;
  }}
  .kpi-val.purple {{ color: {PURPLE_L}; }}
  .kpi-val.green  {{ color: {GREEN}; }}
  .kpi-val.blue   {{ color: {BLUE}; }}
  .kpi-val.orange {{ color: {ORANGE}; }}
  .kpi-lbl {{ font-size: 0.72rem; color: {MUTED}; letter-spacing: .04em; text-transform: uppercase; }}

  /* Tarjetas de sección */
  .section-card {{
    background: {CARD}; border: 1px solid {BORDER};
    border-radius: 12px; padding: 20px 22px; margin-bottom: 1.2rem;
  }}
  .section-card h4 {{ margin-bottom: 14px; font-size: 0.95rem; color: {PURPLE_L}; }}

  /* Etiqueta de sección */
  .section-label {{
    font-size: 0.7rem; font-weight: 700; letter-spacing: .1em;
    text-transform: uppercase; color: {MUTED}; margin-bottom: 6px;
  }}

  /* Ecuación */
  .eq-box {{
    background: {CARD2}; border: 1px solid {BORDER}; border-left: 4px solid {PURPLE};
    border-radius: 8px; padding: 16px 20px; font-family: 'Courier New', monospace;
    color: {PURPLE_L}; font-size: 0.82rem; line-height: 2; margin-top: 8px;
  }}

  /* Resultado predicción */
  .pred-result {{
    border-radius: 12px; padding: 22px; text-align: center;
    border: 2px solid; margin-bottom: 0;
  }}
  .pred-result.pass {{ border-color: {GREEN}; background: {GREEN_D}22; }}
  .pred-result.fail {{ border-color: {RED};   background: {RED_D}22; }}
  .pred-icon  {{ font-size: 2.8rem; line-height: 1; margin-bottom: 6px; }}
  .pred-label {{ font-size: 1.6rem; font-weight: 900; margin-bottom: 4px; }}
  .pred-label.pass {{ color: {GREEN}; }}
  .pred-label.fail {{ color: {RED}; }}
  .pred-sub   {{ font-size: 0.8rem; color: {MUTED}; }}

  /* Tabla de coeficientes */
  .coef-table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  .coef-table th {{
    text-align: left; padding: 8px 10px; color: {MUTED};
    font-size: 0.7rem; letter-spacing: .05em; text-transform: uppercase;
    border-bottom: 1px solid {BORDER};
  }}
  .coef-table td {{ padding: 7px 10px; border-bottom: 1px solid {BORDER}22; }}
  .coef-table tr:last-child td {{ border-bottom: none; }}
  .coef-table tr.sig td {{ color: {TEXT}; }}
  .coef-table tr.ns  td {{ color: {MUTED}; }}
  .badge-sig {{ background: {GREEN}22; color: {GREEN}; border-radius: 4px;
                padding: 1px 6px; font-size: 0.7rem; font-weight: 700; }}
  .badge-ns  {{ background: {MUTED2}44; color: {MUTED}; border-radius: 4px;
                padding: 1px 6px; font-size: 0.7rem; }}

  /* Barra de probabilidad */
  .prob-bar-wrap {{ margin: 8px 0; }}
  .prob-bar-label {{ display: flex; justify-content: space-between;
                     font-size: 0.8rem; margin-bottom: 4px; }}
  .prob-bar-track {{ background: {CARD2}; border-radius: 6px; height: 10px; overflow: hidden; }}
  .prob-bar-fill  {{ height: 100%; border-radius: 6px; transition: width .4s; }}

  /* Header hero */
  .hero {{
    background: linear-gradient(135deg, {CARD} 0%, {CARD2} 100%);
    border: 1px solid {BORDER}; border-radius: 14px;
    padding: 22px 28px; margin-bottom: 1.4rem;
    display: flex; align-items: center; justify-content: space-between;
  }}
  .hero-left h1 {{ font-size: 1.6rem; margin-bottom: 4px; }}
  .hero-left p  {{ color: {MUTED}; font-size: 0.83rem; margin: 0; }}
  .hero-right   {{ display: flex; gap: 20px; }}
  .hero-stat    {{ text-align: center; }}
  .hero-stat-n  {{ font-size: 1.4rem; font-weight: 900; color: {PURPLE_L}; }}
  .hero-stat-l  {{ font-size: 0.68rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .05em; }}

  /* Sidebar header */
  .sb-header {{
    background: linear-gradient(135deg, {PURPLE_D}, {CARD2});
    border: 1px solid {BORDER}; border-radius: 10px;
    padding: 14px 16px; margin-bottom: 16px;
  }}
  .sb-title {{ font-size: 1rem; font-weight: 800; color: {PURPLE_L}; margin-bottom: 2px; }}
  .sb-sub   {{ font-size: 0.72rem; color: {MUTED}; }}

  /* Expander */
  details summary {{ color: {MUTED} !important; font-size: 0.85rem; }}
</style>
""", unsafe_allow_html=True)

# ── Conexión Supabase ──────────────────────────────────────────────────────────
SUPABASE_URL = st.secrets["SUPABASE_URL"]
SUPABASE_KEY = st.secrets["SUPABASE_KEY"]

FEATURES = [
    "study_hours_per_week",
    "attendance_rate",
    "past_exam_scores",
    "parental_enc",
    "internet_enc",
    "extracurricular_enc",
    "gender_enc",
]
TARGET = "pass_fail_enc"

FEATURE_LABELS = {
    "study_hours_per_week": "Horas de estudio / semana",
    "attendance_rate":      "Tasa de asistencia (%)",
    "past_exam_scores":     "Puntaje exámenes pasados",
    "parental_enc":         "Educación parental",
    "internet_enc":         "Acceso a internet",
    "extracurricular_enc":  "Extracurriculares",
    "gender_enc":           "Género (Female = 1)",
}

SHORT_LABELS = {
    "study_hours_per_week": "Horas estudio",
    "attendance_rate":      "Asistencia",
    "past_exam_scores":     "Puntaje pasado",
    "parental_enc":         "Educ. parental",
    "internet_enc":         "Internet",
    "extracurricular_enc":  "Extracurric.",
    "gender_enc":           "Género",
}


# ── Carga de datos ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def load_data():
    client = create_client(SUPABASE_URL, SUPABASE_KEY)
    resp = client.table("student_performance").select(
        ", ".join(FEATURES + [TARGET])
    ).execute()
    df = pd.DataFrame(resp.data)
    df = df.dropna()
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna()


# ── Entrenamiento ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def train_model(df: pd.DataFrame):
    X = df[FEATURES].values
    y = df[TARGET].values.astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s  = scaler.transform(X_te)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_tr_s, y_tr)

    y_pred = model.predict(X_te_s)
    y_prob = model.predict_proba(X_te_s)[:, 1]

    metrics = {
        "accuracy":  accuracy_score(y_te, y_pred),
        "precision": precision_score(y_te, y_pred, zero_division=0),
        "recall":    recall_score(y_te, y_pred, zero_division=0),
        "f1":        f1_score(y_te, y_pred, zero_division=0),
        "auc":       roc_auc_score(y_te, y_prob),
    }

    cm = confusion_matrix(y_te, y_pred)
    fpr, tpr, _ = roc_curve(y_te, y_prob)

    # Wald test para valores p
    coefs = model.coef_[0]
    intercept = model.intercept_[0]
    X_all_s = scaler.transform(X)
    n = len(X_all_s)
    p_hat = model.predict_proba(X_all_s)[:, 1]
    W = np.diag(p_hat * (1 - p_hat))
    X_aug = np.hstack([np.ones((n, 1)), X_all_s])
    try:
        cov = np.linalg.inv(X_aug.T @ W @ X_aug)
        se  = np.sqrt(np.diag(cov))
        z   = np.concatenate([[intercept], coefs]) / (se + 1e-10)
        pvals = 2 * (1 - stats.norm.cdf(np.abs(z)))
        pvals_f = pvals[1:]
    except Exception:
        pvals_f = np.full(len(coefs), np.nan)

    coef_df = pd.DataFrame({
        "Feature":  FEATURES,
        "Variable": [FEATURE_LABELS[f] for f in FEATURES],
        "Short":    [SHORT_LABELS[f]    for f in FEATURES],
        "β":        coefs,
        "p":        pvals_f,
    })

    return model, scaler, metrics, cm, fpr, tpr, coef_df, X_te_s, y_te, y_pred, y_prob


# ══════════════════════════════════════════════════════════════════════════════
#  GRÁFICOS
# ══════════════════════════════════════════════════════════════════════════════

def _base_fig(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(CARD)
    return fig, ax


def fig_confusion(cm):
    fig, ax = _base_fig(4, 3.6)
    data = np.array([[cm[0,0], cm[0,1]], [cm[1,0], cm[1,1]]])
    bg   = np.array([[GREEN, RED], [RED, GREEN]])
    tags = [["TN", "FP"], ["FN", "TP"]]

    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1,
                color=bg[i][j], alpha=.18, lw=0))
            ax.text(j, i+.12, str(data[i][j]),
                    ha="center", va="center", fontsize=22,
                    fontweight="900", color=bg[i][j])
            ax.text(j, i-.18, tags[i][j],
                    ha="center", va="center", fontsize=9,
                    color=bg[i][j], alpha=.8)

    ax.set_xlim(-.5, 1.5); ax.set_ylim(-.5, 1.5)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Reprueba", "Pred: Aprueba"], fontsize=8.5)
    ax.set_yticklabels(["Real: Reprueba", "Real: Aprueba"], fontsize=8.5)
    ax.set_title("Matriz de Confusión", fontsize=11, pad=12, color=TEXT, fontweight="700")
    ax.tick_params(length=0)
    for spine in ax.spines.values(): spine.set_visible(False)
    fig.tight_layout()
    return fig


def fig_roc(fpr, tpr, auc):
    fig, ax = _base_fig(4, 3.6)
    ax.fill_between(fpr, tpr, alpha=.12, color=PURPLE)
    ax.plot(fpr, tpr, color=PURPLE, lw=2.5, label=f"AUC = {auc:.3f}")
    ax.plot([0,1],[0,1], "--", color=MUTED2, lw=1.3)
    ax.set_xlabel("Tasa Falsos Positivos", fontsize=8.5)
    ax.set_ylabel("Tasa Verdaderos Positivos", fontsize=8.5)
    ax.set_title("Curva ROC", fontsize=11, pad=12, color=TEXT, fontweight="700")
    ax.legend(fontsize=9, framealpha=.2, loc="lower right")
    ax.grid(True, alpha=.3)
    fig.tight_layout()
    return fig


def fig_prob_dist(y_test, y_prob):
    fig, ax = _base_fig(4, 3.6)
    ax.hist(y_prob[y_test==0], bins=18, alpha=.65, color=RED,
            label="Reprueba (real)", density=True)
    ax.hist(y_prob[y_test==1], bins=18, alpha=.65, color=GREEN,
            label="Aprueba (real)",  density=True)
    ax.axvline(.5, color="white", lw=1.6, linestyle="--", label="Umbral 0.5")
    ax.set_xlabel("P(Aprueba)", fontsize=8.5)
    ax.set_ylabel("Densidad",   fontsize=8.5)
    ax.set_title("Distribución de Probabilidades", fontsize=11, pad=12, color=TEXT, fontweight="700")
    ax.legend(fontsize=8, framealpha=.2)
    ax.grid(True, alpha=.3)
    fig.tight_layout()
    return fig


def fig_coefs(coef_df):
    df = coef_df.sort_values("β")
    fig, ax = _base_fig(6, 4)
    colors = [GREEN if v > 0 else RED for v in df["β"]]
    bars = ax.barh(df["Short"], df["β"], color=colors, alpha=.85,
                   height=.52, edgecolor="none")
    ax.axvline(0, color=MUTED2, lw=1.2)
    ax.set_xlabel("Coeficiente β (estandarizado)", fontsize=8.5)
    ax.set_title("Coeficientes del Modelo", fontsize=11, pad=12, color=TEXT, fontweight="700")

    # Eliminar marcas de eje y padding
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3)
    ax.yaxis.set_tick_params(which="both", left=False)

    for bar, (_, row) in zip(bars, df.iterrows()):
        w = bar.get_width()
        sig = "  ✱" if row["p"] < 0.05 else ""
        offset = max(abs(df["β"].max()), abs(df["β"].min())) * 0.03
        xpos = w + offset if w >= 0 else w - offset
        ha   = "left"     if w >= 0 else "right"
        ax.text(xpos, bar.get_y() + bar.get_height() / 2,
                f"{w:+.3f}{sig}", va="center", ha=ha,
                fontsize=8.5, color=GREEN if row["p"] < .05 else MUTED,
                fontweight="600")

    # Margen derecho para que los valores no queden cortados
    xmax = df["β"].max()
    xmin = df["β"].min()
    ax.set_xlim(xmin - abs(xmin) * .35, xmax + abs(xmax) * .22)

    ax.grid(axis="x", alpha=.3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(BORDER)

    fig.tight_layout()
    return fig


def fig_corr(df):
    cols   = FEATURES + [TARGET]
    labels = [SHORT_LABELS.get(c, c) for c in FEATURES] + ["Pass/Fail"]
    corr   = df[cols].corr()
    fig, ax = _base_fig(4, 3.4)
    cmap = sns.diverging_palette(10, 280, as_cmap=True)
    sns.heatmap(corr, ax=ax, cmap=cmap, annot=True, fmt=".2f",
                xticklabels=labels, yticklabels=labels,
                linewidths=.4, linecolor=DARK,
                cbar_kws={"shrink": .7},
                annot_kws={"size": 6.5})
    ax.set_title("Mapa de Correlaciones", fontsize=10, pad=10, color=TEXT, fontweight="700")
    ax.tick_params(axis="x", rotation=45, labelsize=6.5)
    ax.tick_params(axis="y", rotation=0,  labelsize=6.5)
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        f'<div class="sb-header">'
        f'<div class="sb-title">🎓 Predictor Manual</div>'
        f'<div class="sb-sub">Ingresa el perfil del alumno y presiona predecir</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    sb_study   = st.slider("Horas de estudio / semana", 0.0, 40.0, 15.0, 0.5)
    sb_attend  = st.slider("Tasa de asistencia (%)", 0.0, 100.0, 75.0, 1.0)
    sb_past    = st.slider("Puntaje exámenes pasados", 0.0, 100.0, 65.0, 1.0)

    st.divider()

    sb_parent = st.selectbox(
        "Educación parental",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "🎓 High School", 2: "📘 Bachelors",
            3: "📗 Masters",     4: "🔬 PhD"
        }[x],
        index=1,
    )
    sb_internet = st.toggle("Acceso a internet", value=True)
    sb_extra    = st.toggle("Extracurriculares", value=False)
    sb_gender_f = st.toggle("Género femenino (Female)", value=False)
    sb_gender   = 1 if sb_gender_f else 0

    st.divider()
    predict_btn = st.button("🔍 Predecir resultado", use_container_width=True, type="primary")


# ══════════════════════════════════════════════════════════════════════════════
#  CARGA Y ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════════════════════
with st.spinner("Conectando con Supabase y entrenando modelo..."):
    try:
        df = load_data()
    except Exception as e:
        st.error(f"Error al conectar con Supabase: {e}")
        st.stop()

    model, scaler, metrics, cm, fpr, tpr, coef_df, X_te_s, y_te, y_pred, y_prob = train_model(df)

n_total = len(df)
n_pass  = int(df[TARGET].sum())
n_fail  = n_total - n_pass

# ══════════════════════════════════════════════════════════════════════════════
#  HERO HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    f'<div class="hero">'
    f'<div class="hero-left">'
    f'<h1>Regresión Logística</h1>'
    f'<p>Predicción de aprobación estudiantil · Variable objetivo: <b style="color:{PURPLE_L}">pass_fail_enc</b> · Fuente: Supabase</p>'
    f'</div>'
    f'<div class="hero-right">'
    f'<div class="hero-stat"><div class="hero-stat-n">{n_total}</div><div class="hero-stat-l">Registros</div></div>'
    f'<div class="hero-stat"><div class="hero-stat-n" style="color:{GREEN}">{n_pass}</div><div class="hero-stat-l">Aprueban</div></div>'
    f'<div class="hero-stat"><div class="hero-stat-n" style="color:{RED}">{n_fail}</div><div class="hero-stat-l">Reprueban</div></div>'
    f'<div class="hero-stat"><div class="hero-stat-n">80/20</div><div class="hero-stat-l">Train/Test</div></div>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
#  TABS PRINCIPALES
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs([
    "📊  Evaluación del Modelo",
    "🔬  Análisis de Coeficientes",
    "🔍  Predicción Manual",
])


# ─────────────────────────────────────────────────────────────────────────────
#  HELPER — nivel de métrica
# ─────────────────────────────────────────────────────────────────────────────
def metric_level(value, is_auc=False):
    """Devuelve (etiqueta, color, ícono, descripción) según el valor."""
    v = value  # ya es 0-1
    if v >= 0.90:
        return ("Excelente", GREEN,  "●", "El modelo rinde de forma óptima en esta métrica.")
    elif v >= 0.80:
        return ("Bueno",     BLUE,   "●", "Rendimiento sólido y confiable.")
    elif v >= 0.70:
        return ("Aceptable", ORANGE, "●", "Funciona, pero hay margen de mejora.")
    elif v >= 0.60:
        return ("Débil",     RED,    "●", "Resultado bajo — revisar el modelo.")
    else:
        return ("Muy bajo",  RED,    "●", "El modelo no discrimina correctamente.")


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 1 — EVALUACIÓN
# ─────────────────────────────────────────────────────────────────────────────
with tab1:

    # ── KPI cards con nivel ───────────────────────────────────────────────────
    metric_items = [
        ("Accuracy",  metrics["accuracy"],  "Exactitud general"),
        ("Precision", metrics["precision"], "Predicciones positivas correctas"),
        ("Recall",    metrics["recall"],    "Casos positivos detectados"),
        ("F1-Score",  metrics["f1"],        "Balance Precision / Recall"),
        ("ROC-AUC",   metrics["auc"],       "Capacidad discriminante"),
    ]

    cols = st.columns(5)
    for col, (lbl, val, desc) in zip(cols, metric_items):
        nivel_lbl, nivel_col, dot, _ = metric_level(val)
        display = f"{val:.1%}" if val < 1 or lbl != "ROC-AUC" else f"{val:.3f}"
        display = f"{val:.3f}" if lbl == "ROC-AUC" else f"{val:.1%}"
        with col:
            st.markdown(
                f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:12px;'
                f'padding:16px 14px;text-align:center;border-top:3px solid {nivel_col}">'
                f'<div style="font-size:1.9rem;font-weight:900;color:{nivel_col};line-height:1.1">{display}</div>'
                f'<div style="font-size:0.72rem;color:{MUTED};text-transform:uppercase;'
                f'letter-spacing:.05em;margin:4px 0 6px">{lbl}</div>'
                f'<div style="display:inline-flex;align-items:center;gap:4px;background:{nivel_col}22;'
                f'border-radius:20px;padding:2px 10px">'
                f'<span style="color:{nivel_col};font-size:0.65rem">⬤</span>'
                f'<span style="color:{nivel_col};font-size:0.72rem;font-weight:700">{nivel_lbl}</span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabla de niveles de referencia ────────────────────────────────────────
    st.markdown(
        f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:12px;padding:18px 22px;margin-bottom:1.4rem">'
        f'<div style="font-size:0.95rem;font-weight:800;color:{PURPLE_L};margin-bottom:14px">📏 Escala de referencia — ¿qué tan bien está el modelo?</div>'
        f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px">'

        f'<div style="background:{GREEN}15;border:1px solid {GREEN}44;border-radius:8px;padding:10px 14px;text-align:center">'
        f'<div style="color:{GREEN};font-size:1.1rem;font-weight:900">≥ 90%</div>'
        f'<div style="color:{GREEN};font-size:0.78rem;font-weight:700;margin:3px 0">Excelente</div>'
        f'<div style="color:{MUTED};font-size:0.72rem">El modelo funciona de forma óptima</div></div>'

        f'<div style="background:{BLUE}15;border:1px solid {BLUE}44;border-radius:8px;padding:10px 14px;text-align:center">'
        f'<div style="color:{BLUE};font-size:1.1rem;font-weight:900">80 – 89%</div>'
        f'<div style="color:{BLUE};font-size:0.78rem;font-weight:700;margin:3px 0">Bueno</div>'
        f'<div style="color:{MUTED};font-size:0.72rem">Resultado sólido y confiable</div></div>'

        f'<div style="background:{ORANGE}15;border:1px solid {ORANGE}44;border-radius:8px;padding:10px 14px;text-align:center">'
        f'<div style="color:{ORANGE};font-size:1.1rem;font-weight:900">70 – 79%</div>'
        f'<div style="color:{ORANGE};font-size:0.78rem;font-weight:700;margin:3px 0">Aceptable</div>'
        f'<div style="color:{MUTED};font-size:0.72rem">Funciona, pero hay margen de mejora</div></div>'

        f'<div style="background:{RED}15;border:1px solid {RED}44;border-radius:8px;padding:10px 14px;text-align:center">'
        f'<div style="color:{RED};font-size:1.1rem;font-weight:900">< 70%</div>'
        f'<div style="color:{RED};font-size:0.78rem;font-weight:700;margin:3px 0">Débil / Muy bajo</div>'
        f'<div style="color:{MUTED};font-size:0.72rem">El modelo no discrimina correctamente</div></div>'

        f'</div></div>',
        unsafe_allow_html=True,
    )

    # ── Gráficos: confusión | ROC | prob dist ────────────────────────────────
    c1, c2, c3 = st.columns(3)

    with c1:
        fig_cm = fig_confusion(cm)
        st.pyplot(fig_cm, use_container_width=True)
        plt.close(fig_cm)

    with c2:
        fig_r = fig_roc(fpr, tpr, metrics["auc"])
        st.pyplot(fig_r, use_container_width=True)
        plt.close(fig_r)

    with c3:
        fig_pd = fig_prob_dist(y_te, y_prob)
        st.pyplot(fig_pd, use_container_width=True)
        plt.close(fig_pd)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Detalle por métrica con nivel ─────────────────────────────────────────
    st.markdown(
        f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:12px;padding:18px 22px;margin-bottom:1.4rem">'
        f'<div style="font-size:0.95rem;font-weight:800;color:{PURPLE_L};margin-bottom:16px">📊 Análisis detallado de cada métrica</div>',
        unsafe_allow_html=True,
    )

    detalle = [
        ("Accuracy",  metrics["accuracy"],
         "Del total de predicciones realizadas, este porcentaje fue correcto.",
         "⚠️ Puede ser engañosa si hay muchos más alumnos que aprueban que reprueban."),
        ("Precision", metrics["precision"],
         "Cuando el modelo predice que un alumno aprueba, acierta en este porcentaje.",
         "Un valor bajo indica muchos falsos positivos — predice 'aprueba' cuando no lo hace."),
        ("Recall",    metrics["recall"],
         "De todos los alumnos que realmente aprueban, el modelo detecta este porcentaje.",
         "⭐ Métrica más crítica aquí — un Recall bajo significa alumnos en riesgo sin detectar."),
        ("F1-Score",  metrics["f1"],
         "Balance entre Precision y Recall en un solo número.",
         "Úsalo como métrica principal cuando ambas clases importan por igual."),
        ("ROC-AUC",   metrics["auc"],
         "Probabilidad de que el modelo ordene correctamente un alumno que aprueba sobre uno que reprueba.",
         "No depende del umbral de decisión — es la métrica más robusta para comparar modelos."),
    ]

    for nombre, valor, que_mide, nota in detalle:
        nivel_lbl, nivel_col, _, _ = metric_level(valor)
        display = f"{valor:.3f}" if nombre == "ROC-AUC" else f"{valor:.1%}"
        bar_w   = int(valor * 100)
        st.markdown(
            f'<div style="display:flex;align-items:flex-start;gap:16px;padding:12px 0;'
            f'border-bottom:1px solid {BORDER}22">'

            # Valor + nombre
            f'<div style="min-width:110px;text-align:center">'
            f'<div style="font-size:1.5rem;font-weight:900;color:{nivel_col}">{display}</div>'
            f'<div style="font-size:0.7rem;color:{MUTED};text-transform:uppercase;letter-spacing:.05em">{nombre}</div>'
            f'<div style="margin-top:5px;background:{nivel_col}22;border-radius:20px;'
            f'padding:2px 8px;font-size:0.68rem;color:{nivel_col};font-weight:700">{nivel_lbl}</div>'
            f'</div>'

            # Barra + textos
            f'<div style="flex:1">'
            f'<div style="background:{CARD2};border-radius:6px;height:7px;margin-bottom:8px;overflow:hidden">'
            f'<div style="width:{bar_w}%;height:100%;background:{nivel_col};border-radius:6px"></div>'
            f'</div>'
            f'<div style="font-size:0.82rem;color:{TEXT};margin-bottom:4px">{que_mide}</div>'
            f'<div style="font-size:0.75rem;color:{MUTED}">{nota}</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Métricas más importantes ──────────────────────────────────────────────
    st.markdown(
        f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:12px;padding:18px 22px;margin-bottom:1.4rem">'
        f'<div style="font-size:0.95rem;font-weight:800;color:{PURPLE_L};margin-bottom:14px">⭐ ¿Cuáles son las métricas más importantes?</div>'
        f'<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px">'

        f'<div style="background:{GREEN}12;border:1px solid {GREEN}33;border-radius:10px;padding:14px">'
        f'<div style="color:{GREEN};font-weight:800;font-size:0.88rem;margin-bottom:6px">🥇 Recall — La más crítica</div>'
        f'<div style="color:{MUTED};font-size:0.78rem;line-height:1.5">'
        f'En contexto educativo, el error más grave es <b style="color:{TEXT}">no detectar a un alumno que reprueba</b>. '
        f'Un Recall alto significa que el modelo no deja pasar casos en riesgo.</div>'
        f'<div style="margin-top:8px;font-size:0.75rem;color:{GREEN}">Tu modelo: {metrics["recall"]:.1%} ✓</div>'
        f'</div>'

        f'<div style="background:{ORANGE}12;border:1px solid {ORANGE}33;border-radius:10px;padding:14px">'
        f'<div style="color:{ORANGE};font-weight:800;font-size:0.88rem;margin-bottom:6px">🥈 F1-Score — El más balanceado</div>'
        f'<div style="color:{MUTED};font-size:0.78rem;line-height:1.5">'
        f'Resume en un solo número si el modelo <b style="color:{TEXT}">equilibra bien Precision y Recall</b>. '
        f'Es la métrica principal cuando las dos clases importan por igual.</div>'
        f'<div style="margin-top:8px;font-size:0.75rem;color:{ORANGE}">Tu modelo: {metrics["f1"]:.1%} ✓</div>'
        f'</div>'

        f'<div style="background:{PURPLE}12;border:1px solid {PURPLE}33;border-radius:10px;padding:14px">'
        f'<div style="color:{PURPLE_L};font-weight:800;font-size:0.88rem;margin-bottom:6px">🥉 ROC-AUC — El más robusto</div>'
        f'<div style="color:{MUTED};font-size:0.78rem;line-height:1.5">'
        f'No depende del umbral ni del desbalance de clases. Mide <b style="color:{TEXT}">qué tan bien separa el modelo '
        f'las dos clases</b> en todas las condiciones posibles.</div>'
        f'<div style="margin-top:8px;font-size:0.75rem;color:{PURPLE_L}">Tu modelo: {metrics["auc"]:.3f} ✓</div>'
        f'</div>'

        f'</div></div>',
        unsafe_allow_html=True,
    )

    # ── Correlaciones (expandible) ────────────────────────────────────────────
    with st.expander("Ver mapa de correlaciones entre variables"):
        _, col_corr, _ = st.columns([1, 2, 1])
        with col_corr:
            fig_cr = fig_corr(df)
            st.pyplot(fig_cr, use_container_width=True)
            plt.close(fig_cr)



# ─────────────────────────────────────────────────────────────────────────────
#  TAB 2 — COEFICIENTES
# ─────────────────────────────────────────────────────────────────────────────
with tab2:

    col_left, col_right = st.columns([1.3, 1], gap="large")

    with col_left:
        fig_c = fig_coefs(coef_df)
        st.pyplot(fig_c, use_container_width=True)
        plt.close(fig_c)

        # Ecuación
        coefs_raw = model.coef_[0]
        intercept = model.intercept_[0]
        terms = "<br>".join(
            f"&nbsp;&nbsp;&nbsp;{'+' if coefs_raw[i] >= 0 else ''}  {coefs_raw[i]:.4f} · {FEATURES[i]}"
            for i in range(len(FEATURES))
        )
        st.markdown(
            f'<div class="eq-box">'
            f'<b>P(Aprueba) = σ(z)</b><br>'
            f'z = {intercept:.4f}<br>{terms}<br><br>'
            f'σ(z) = 1 / (1 + e<sup>−z</sup>)'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            f'<div class="section-card" style="height:100%">'
            f'<h4>Variables y su influencia</h4>'
            f'<p style="font-size:0.73rem;color:{MUTED};margin-bottom:12px">'
            f'✱ = significativo (p &lt; 0.05) &nbsp;|&nbsp; β estandarizado</p>',
            unsafe_allow_html=True,
        )

        # Tabla de coeficientes ordenada por |β|
        sorted_df = coef_df.reindex(coef_df["β"].abs().sort_values(ascending=False).index)

        rows_html = ""
        for _, row in sorted_df.iterrows():
            sig   = row["p"] < 0.05
            cls   = "sig" if sig else "ns"
            badge = (f'<span class="badge-sig">✱ Significativo</span>'
                     if sig else
                     f'<span class="badge-ns">No signif.</span>')
            sign_color = GREEN if row["β"] > 0 else RED
            sign_lbl   = "Positiva" if row["β"] > 0 else "Negativa"
            rows_html += (
                f'<tr class="{cls}">'
                f'<td>{row["Variable"]}</td>'
                f'<td style="color:{sign_color};font-weight:700">{row["β"]:+.4f}</td>'
                f'<td>{row["p"]:.4f}</td>'
                f'<td>{badge}</td>'
                f'<td style="color:{sign_color};font-size:0.75rem">{sign_lbl}</td>'
                f'</tr>'
            )

        st.markdown(
            f'<table class="coef-table">'
            f'<thead><tr>'
            f'<th>Variable</th><th>β</th><th>Valor p</th><th>Significancia</th><th>Influencia</th>'
            f'</tr></thead>'
            f'<tbody>{rows_html}</tbody>'
            f'</table>',
            unsafe_allow_html=True,
        )

        sig_count = int((coef_df["p"] < 0.05).sum())
        st.markdown(
            f'<p style="font-size:0.78rem;color:{GREEN};margin-top:12px">'
            f'<b>{sig_count}</b> de 7 variables son estadísticamente significativas (p &lt; 0.05)</p>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 3 — PREDICCIÓN MANUAL
# ─────────────────────────────────────────────────────────────────────────────
with tab3:

    if not predict_btn:
        st.markdown(
            f'<div style="text-align:center;padding:48px 0;color:{MUTED}">'
            f'<div style="font-size:3rem;margin-bottom:12px">👈</div>'
            f'<div style="font-size:1rem;font-weight:700;color:{TEXT}">Ajusta el perfil del alumno</div>'
            f'<div style="font-size:0.85rem;margin-top:6px">Usa los controles del panel lateral y presiona <b>Predecir resultado</b></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        input_arr = np.array([[
            sb_study, sb_attend, sb_past,
            float(sb_parent), float(sb_internet),
            float(sb_extra),  float(sb_gender),
        ]])
        input_s    = scaler.transform(input_arr)
        pred_label = model.predict(input_s)[0]
        pred_prob  = model.predict_proba(input_s)[0]
        p_pass, p_fail = pred_prob[1], pred_prob[0]
        z_val = model.intercept_[0] + float(np.dot(model.coef_[0], input_arr[0]))

        col_res, col_detail = st.columns([1, 1.6], gap="large")

        with col_res:
            if pred_label == 1:
                st.markdown(
                    f'<div class="pred-result pass">'
                    f'<div class="pred-icon">✅</div>'
                    f'<div class="pred-label pass">APRUEBA</div>'
                    f'<div class="pred-sub">Probabilidad de aprobar</div>'
                    f'<div style="font-size:2rem;font-weight:900;color:{GREEN};margin-top:6px">{p_pass:.1%}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="pred-result fail">'
                    f'<div class="pred-icon">❌</div>'
                    f'<div class="pred-label fail">REPRUEBA</div>'
                    f'<div class="pred-sub">Probabilidad de aprobar</div>'
                    f'<div style="font-size:2rem;font-weight:900;color:{RED};margin-top:6px">{p_pass:.1%}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown(
                f'<p style="font-size:0.78rem;color:{MUTED};margin-top:10px;text-align:center">'
                f'Logit z = <b style="color:{PURPLE_L}">{z_val:.4f}</b></p>',
                unsafe_allow_html=True,
            )

        with col_detail:
            st.markdown(
                f'<div class="section-card">'
                f'<h4>Probabilidades predichas</h4>',
                unsafe_allow_html=True,
            )

            # Barra aprueba
            st.markdown(
                f'<div class="prob-bar-wrap">'
                f'<div class="prob-bar-label">'
                f'<span style="color:{GREEN};font-weight:700">Aprueba</span>'
                f'<span style="color:{GREEN};font-weight:900">{p_pass:.1%}</span>'
                f'</div>'
                f'<div class="prob-bar-track">'
                f'<div class="prob-bar-fill" style="width:{p_pass*100:.1f}%;background:{GREEN}"></div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Barra reprueba
            st.markdown(
                f'<div class="prob-bar-wrap" style="margin-top:12px">'
                f'<div class="prob-bar-label">'
                f'<span style="color:{RED};font-weight:700">Reprueba</span>'
                f'<span style="color:{RED};font-weight:900">{p_fail:.1%}</span>'
                f'</div>'
                f'<div class="prob-bar-track">'
                f'<div class="prob-bar-fill" style="width:{p_fail*100:.1f}%;background:{RED}"></div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Perfil ingresado
            st.markdown(
                f'<div style="margin-top:18px;padding-top:14px;border-top:1px solid {BORDER}">'
                f'<div class="section-label">Perfil ingresado</div>'
                f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:0.8rem;margin-top:8px">',
                unsafe_allow_html=True,
            )

            perfil = [
                ("Horas / semana", f"{sb_study:.1f}"),
                ("Asistencia",     f"{sb_attend:.0f}%"),
                ("Puntaje pasado", f"{sb_past:.0f}"),
                ("Educ. parental", {1:"High School",2:"Bachelors",3:"Masters",4:"PhD"}[sb_parent]),
                ("Internet",       "Sí" if sb_internet else "No"),
                ("Extracurric.",   "Sí" if sb_extra else "No"),
                ("Género",         "Female" if sb_gender == 1 else "Male"),
            ]
            items_html = "".join(
                f'<div><span style="color:{MUTED}">{k}:</span> '
                f'<b style="color:{TEXT}">{v}</b></div>'
                for k, v in perfil
            )
            st.markdown(
                items_html + f'</div></div></div>',
                unsafe_allow_html=True,
            )


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    f'<div style="text-align:center;padding:12px 0;border-top:1px solid {BORDER};'
    f'color:{MUTED2};font-size:0.72rem;">'
    f'Regresión Logística · scikit-learn · 500 registros · Supabase · '
    f'Train/Test 80/20 · StandardScaler · Wald Test (valores p)'
    f'</div>',
    unsafe_allow_html=True,
)
