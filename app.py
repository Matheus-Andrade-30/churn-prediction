"""Simulador de Risco de Churn — Streamlit App."""

import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Simulador de Churn",
    page_icon="📡",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "models"

FEATURE_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "tenure_group", "charges_ratio",
    "services_count",
]

FEATURE_NAMES_PT = [
    "Gênero", "Idoso", "Parceiro(a)", "Dependentes", "Tempo de contrato",
    "Telefone", "Múltiplas linhas", "Internet", "Segurança online",
    "Backup online", "Proteção dispositivo", "Suporte técnico", "Streaming TV",
    "Streaming filmes", "Tipo de contrato", "Faturamento eletrônico", "Pagamento",
    "Cobrança mensal", "Total cobrado", "Grupo de tempo", "Proporção cobranças",
    "Qtd. serviços",
]

# Valores internos usados pelo modelo (inglês, ordem do LabelEncoder)
ENCODE = {
    "gender":           {"Female": 0, "Male": 1},
    "Partner":          {"No": 0, "Yes": 1},
    "Dependents":       {"No": 0, "Yes": 1},
    "PhoneService":     {"No": 0, "Yes": 1},
    "MultipleLines":    {"No": 0, "No phone service": 1, "Yes": 2},
    "InternetService":  {"DSL": 0, "Fiber optic": 1, "No": 2},
    "OnlineSecurity":   {"No": 0, "No internet service": 1, "Yes": 2},
    "OnlineBackup":     {"No": 0, "No internet service": 1, "Yes": 2},
    "DeviceProtection": {"No": 0, "No internet service": 1, "Yes": 2},
    "TechSupport":      {"No": 0, "No internet service": 1, "Yes": 2},
    "StreamingTV":      {"No": 0, "No internet service": 1, "Yes": 2},
    "StreamingMovies":  {"No": 0, "No internet service": 1, "Yes": 2},
    "Contract":         {"Month-to-month": 0, "One year": 1, "Two year": 2},
    "PaperlessBilling": {"No": 0, "Yes": 1},
    "PaymentMethod":    {
        "Bank transfer (automatic)": 0,
        "Credit card (automatic)": 1,
        "Electronic check": 2,
        "Mailed check": 3,
    },
    "tenure_group": {"0-12m": 0, "13-24m": 1, "25-48m": 2, "49-60m": 3, "60m+": 4},
}

# Traduções PT → EN para os campos da UI
TRADUCAO = {
    "gender":         {"Masculino": "Male", "Feminino": "Female"},
    "sim_nao":        {"Sim": "Yes", "Não": "No"},
    "InternetService":{"Fibra óptica": "Fiber optic", "DSL": "DSL", "Sem internet": "No"},
    "Contract":       {"Mensal": "Month-to-month", "1 ano": "One year", "2 anos": "Two year"},
    "PaymentMethod":  {
        "Boleto eletrônico":              "Electronic check",
        "Cheque postal":                  "Mailed check",
        "Transferência bancária (auto)":  "Bank transfer (automatic)",
        "Cartão de crédito (auto)":       "Credit card (automatic)",
    },
}


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH / "best_model.joblib")
    scaler = joblib.load(MODEL_PATH / "scaler.joblib")
    return model, scaler


def tenure_group(tenure: int) -> str:
    if tenure <= 12:
        return "0-12m"
    elif tenure <= 24:
        return "13-24m"
    elif tenure <= 48:
        return "25-48m"
    elif tenure <= 60:
        return "49-60m"
    return "60m+"


def build_feature_vector(inputs_pt: dict) -> np.ndarray:
    """Traduz inputs em português para inglês e constrói o vetor de features."""
    gender   = TRADUCAO["gender"][inputs_pt["gender"]]
    partner  = TRADUCAO["sim_nao"][inputs_pt["Partner"]]
    deps     = TRADUCAO["sim_nao"][inputs_pt["Dependents"]]
    phone    = TRADUCAO["sim_nao"][inputs_pt["PhoneService"]]
    multi    = TRADUCAO["sim_nao"][inputs_pt["MultipleLines"]]
    internet = TRADUCAO["InternetService"][inputs_pt["InternetService"]]
    sec      = TRADUCAO["sim_nao"][inputs_pt["OnlineSecurity"]]
    back     = TRADUCAO["sim_nao"][inputs_pt["OnlineBackup"]]
    dev      = TRADUCAO["sim_nao"][inputs_pt["DeviceProtection"]]
    tech     = TRADUCAO["sim_nao"][inputs_pt["TechSupport"]]
    stv      = TRADUCAO["sim_nao"][inputs_pt["StreamingTV"]]
    smov     = TRADUCAO["sim_nao"][inputs_pt["StreamingMovies"]]
    contract = TRADUCAO["Contract"][inputs_pt["Contract"]]
    paper    = TRADUCAO["sim_nao"][inputs_pt["PaperlessBilling"]]
    payment  = TRADUCAO["PaymentMethod"][inputs_pt["PaymentMethod"]]

    # Ajusta serviços dependentes de telefone/internet
    if phone == "No":
        multi = "No phone service"
    if internet == "No":
        sec = back = dev = tech = stv = smov = "No internet service"

    monthly = inputs_pt["MonthlyCharges"]
    ten     = inputs_pt["tenure"]
    total   = round(monthly * ten, 2)
    charges_ratio = monthly / (total + 1)

    services_count = sum(
        1 for v in [phone, multi, internet, sec, back, dev, tech, stv, smov]
        if v not in ["No", "No internet service", "No phone service"]
    )

    row = {
        "gender": gender, "SeniorCitizen": 1 if inputs_pt["SeniorCitizen"] else 0,
        "Partner": partner, "Dependents": deps, "tenure": ten,
        "PhoneService": phone, "MultipleLines": multi, "InternetService": internet,
        "OnlineSecurity": sec, "OnlineBackup": back, "DeviceProtection": dev,
        "TechSupport": tech, "StreamingTV": stv, "StreamingMovies": smov,
        "Contract": contract, "PaperlessBilling": paper, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
        "tenure_group": tenure_group(ten), "charges_ratio": charges_ratio,
        "services_count": services_count,
    }

    for col, mapping in ENCODE.items():
        row[col] = mapping[row[col]]

    return np.array([[row[c] for c in FEATURE_COLS]], dtype=float)


def shap_waterfall(model, X_scaled: np.ndarray):
    explainer = shap.Explainer(model, X_scaled, feature_names=FEATURE_NAMES_PT)
    shap_vals = explainer(X_scaled)
    shap.plots.waterfall(shap_vals[0], max_display=12, show=False)
    return plt.gcf()


# ── Interface ─────────────────────────────────────────────────────────────────
st.title("📡 Simulador de Risco de Churn")
st.caption("Preencha os dados do cliente e clique em **Prever** para estimar o risco de cancelamento.")

model, scaler = load_artifacts()

col_form, col_result = st.columns([1, 1], gap="large")

with col_form:
    st.subheader("Dados do cliente")

    c1, c2 = st.columns(2)
    gender     = c1.selectbox("Gênero", ["Masculino", "Feminino"])
    senior     = c2.checkbox("Idoso")
    partner    = c1.selectbox("Possui parceiro(a)?", ["Sim", "Não"])
    dependents = c2.selectbox("Possui dependentes?", ["Sim", "Não"])

    st.divider()
    tenure          = st.slider("Tempo de contrato (meses)", 1, 72, 12)
    contract        = st.selectbox("Tipo de contrato", ["Mensal", "1 ano", "2 anos"])
    payment         = st.selectbox("Método de pagamento", [
        "Boleto eletrônico", "Cheque postal",
        "Transferência bancária (auto)", "Cartão de crédito (auto)",
    ])
    paperless       = st.selectbox("Faturamento eletrônico?", ["Sim", "Não"])
    monthly_charges = st.number_input("Cobrança mensal (R$)", 20.0, 120.0, 65.0, step=0.5)

    st.divider()
    phone_service  = st.selectbox("Serviço de telefone?", ["Sim", "Não"])
    multiple_lines = st.selectbox("Múltiplas linhas?", ["Sim", "Não"], disabled=(phone_service == "Não"))
    internet       = st.selectbox("Tipo de internet", ["Fibra óptica", "DSL", "Sem internet"])

    sem_internet = internet == "Sem internet"
    c3, c4 = st.columns(2)
    online_sec  = c3.selectbox("Segurança online",        ["Sim", "Não"], disabled=sem_internet)
    online_back = c4.selectbox("Backup online",           ["Sim", "Não"], disabled=sem_internet)
    device_prot = c3.selectbox("Proteção do dispositivo", ["Sim", "Não"], disabled=sem_internet)
    tech_sup    = c4.selectbox("Suporte técnico",         ["Sim", "Não"], disabled=sem_internet)
    stream_tv   = c3.selectbox("Streaming TV",            ["Sim", "Não"], disabled=sem_internet)
    stream_mov  = c4.selectbox("Streaming de filmes",     ["Sim", "Não"], disabled=sem_internet)

    prever = st.button("Prever risco de churn", type="primary", use_container_width=True)

with col_result:
    st.subheader("Resultado")

    if prever:
        inputs = {
            "gender": gender, "SeniorCitizen": senior,
            "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "Contract": contract,
            "PaymentMethod": payment, "PaperlessBilling": paperless,
            "MonthlyCharges": monthly_charges,
            "PhoneService": phone_service, "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_sec, "OnlineBackup": online_back,
            "DeviceProtection": device_prot, "TechSupport": tech_sup,
            "StreamingTV": stream_tv, "StreamingMovies": stream_mov,
        }

        X_raw    = build_feature_vector(inputs)
        X_scaled = scaler.transform(X_raw)
        proba    = model.predict_proba(X_scaled)[0][1]

        if proba < 0.30:
            emoji, nivel = "🟢", "Baixo"
        elif proba < 0.60:
            emoji, nivel = "🟡", "Médio"
        else:
            emoji, nivel = "🔴", "Alto"

        st.metric(
            label=f"{emoji} Probabilidade de Churn",
            value=f"{proba:.1%}",
            delta=f"Risco {nivel}",
            delta_color="off",
        )
        st.progress(float(proba))

        st.divider()
        st.markdown("**Fatores que mais influenciam essa predição:**")

        try:
            fig = shap_waterfall(model, X_scaled)
            st.pyplot(fig, use_container_width=True)
            plt.close()
        except Exception as e:
            st.info(f"Explicação SHAP indisponível: {e}")

        st.divider()
        total_est = round(monthly_charges * tenure, 2)
        st.markdown(f"""
**Resumo do cliente:**
- Contrato: **{contract}** | Tempo: **{tenure} meses**
- Internet: **{internet}** | Cobrança mensal: **R$ {monthly_charges:.2f}**
- Total estimado pago: **R$ {total_est:,.2f}**
        """)
    else:
        st.info("Preencha os dados à esquerda e clique em **Prever**.")
