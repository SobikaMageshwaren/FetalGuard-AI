import torch
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
import requests
import re
import os

from time_vae_updated import TimeVAE

# ================================
# DEVICE
# ================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ================================
# SAFE PATH
# ================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
def safe_path(file):
    return os.path.join(BASE_DIR, file)

# ================================
# LOAD DATASET
# ================================
def load_medical_knowledge(path):
    df = pd.read_csv(path)
    return " ".join(df["answer"].astype(str).tolist())

medical_knowledge = load_medical_knowledge(
    safe_path("patient_answers.csv")
)

# ================================
# LOAD MODEL
# ================================
def load_timevae(path, input_dim, seq_len):
    model = TimeVAE(input_dim=input_dim, seq_len=seq_len).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model

# ================================
# GLOBAL LOAD
# ================================
embeddings = None
model = None
input_dim = None
seq_len = None

try:
    embeddings = torch.tensor(
        np.load(safe_path("patient_embeddings_seq.npy")),
        dtype=torch.float32
    )
    input_dim = embeddings.shape[2]
    seq_len = embeddings.shape[1]
    model = load_timevae(safe_path("timevae_model.pt"), input_dim, seq_len)
    print("✅ Model Loaded Successfully")
except Exception as e:
    print("❌ Model Load Error:", e)

# ================================
# NORMAL CURVE
# ================================
def get_biological_normal_curve(start_week, end_week, dim):
    weeks = np.arange(start_week, end_week+1)
    HC = 10 * weeks + 50
    AC = 9 * weeks + 40
    FL = 2 * weeks + 5
    base = np.stack([HC, AC, FL], axis=1)
    base = (base - base.min(0)) / (base.max(0) - base.min(0) + 1e-8)
    repeats = dim // 3 + 1
    return np.tile(base, (1, repeats))[:, :dim]

# ================================
# FORECAST
# ================================
def forecast_patient(idx, model, embeddings, s, e):
    if idx < 0 or idx >= len(embeddings):
        raise ValueError(f"Invalid patient ID: {idx}")
    sample = embeddings[idx:idx+1].to(device)
    with torch.no_grad():
        enc = model.encoder(sample)
        z, _, _ = model.latent(enc)
        recon = model.decoder(z).cpu().numpy()[0]
    recon = recon[s-1:e]
    recon = (recon - recon.min(0)) / (recon.max(0) - recon.min(0) + 1e-8)
    return recon

# ================================
# PCA
# ================================
def apply_pca(n, p):
    comb = np.vstack([n, p])
    pca = PCA(3)
    t = pca.fit_transform(comb)
    t = (t - t.min()) / (t.max() - t.min() + 1e-8)
    return t[:len(n)], t[len(n):]

# ================================
# SMOOTH
# ================================
def smooth(x):
    return savgol_filter(x, 5, 2) if len(x) > 5 else x

# ================================
# DIVERGENCE
# ================================
def compute_div(n, p):
    return np.linalg.norm(n - p, axis=1)

# ================================
# FEATURE EXPLANATION
# ================================
def explain_features(n, p):
    diff = p - n
    imp = np.mean(np.abs(diff), axis=0)
    top = np.argsort(imp)[-6:]
    names = ["HC", "AC", "FL"]
    reasons = []
    contrib = {}
    for i in top:
        f = names[i % 3]
        trend = np.mean(diff[:, i])
        contrib[f] = contrib.get(f, 0) + abs(trend)
        if trend < -0.1:
            reasons.append(f"{f} is below normal")
        elif trend > 0.1:
            reasons.append(f"{f} is above normal")
    return list(set(reasons)), contrib

# ================================
# RISK
# ================================
def detect_risk(div, weeks):
    avg = div.mean()
    idx = np.argmax(div > 0.15)
    start = weeks[idx] if div[idx] > 0.15 else None
    if avg < 0.1:
        return "Normal", start
    elif avg < 0.25:
        return "Moderate", start
    return "High", start

# ================================
# EXTRACT MEDICAL REASONS
# ================================
def extract_medical_reasons(text):
    keywords = ["diabetes", "BMI", "obesity", "hypertension", "stress", "hemoglobin", "smoking"]
    found = []
    for k in keywords:
        if re.search(k, text, re.IGNORECASE):
            found.append(k)
    counts = {k: len(re.findall(k, text, re.IGNORECASE)) for k in found}
    return [r[0] for r in sorted(counts.items(), key=lambda x:x[1], reverse=True)]

# ================================
# ACTION SUGGESTIONS
# ================================
def suggest_actions(reasons):
    actions = []
    for r in reasons:
        if r == "diabetes":
            actions.append("Maintain strict blood sugar control")
        elif r in ["BMI", "obesity"]:
            actions.append("Follow a balanced diet and controlled weight gain")
        elif r == "hemoglobin":
            actions.append("Increase iron intake and monitor Hb levels")
        elif r == "stress":
            actions.append("Practice stress management and rest")
        elif r == "hypertension":
            actions.append("Monitor blood pressure regularly")
        elif r == "smoking":
            actions.append("Avoid smoking completely")
    return actions

# ================================
# GENERATE REPORT (fallback)
# ================================
def generate_report(risk, start_week, features, medical_reasons, actions):
    return f"""
Risk Level: {risk}
Deviation starts at week {start_week}
Model Findings: {features}
Possible Medical Causes: {medical_reasons}
Suggested Actions: {actions}
"""

# ================================
# PRIORITIZED REPORT (fallback)
# ================================
def generate_prioritized_report(features, contrib, medical_knowledge, risk, start_week):
    abnormal_features = [f.split()[0] for f in features]
    cause_to_action = {
        "diabetes": "Maintain strict blood sugar control",
        "BMI": "Follow a balanced diet and controlled weight gain",
        "obesity": "Follow a balanced diet and controlled weight gain",
        "hemoglobin": "Increase iron intake and monitor Hb levels",
        "stress": "Practice stress management and rest",
        "hypertension": "Monitor blood pressure regularly",
        "smoking": "Avoid smoking completely"
    }
    feature_to_cause = {
        "HC": ["hypertension","stress","diabetes"],
        "AC": ["BMI","obesity","stress"],
        "FL": ["hemoglobin","obesity","smoking"]
    }
    cause_contrib = {}
    for f in abnormal_features:
        for c in feature_to_cause.get(f, []):
            cause_contrib[c] = cause_contrib.get(c,0)+contrib.get(f,0)
    llm_input = [f"- Cause: {c} (Impact {v:.2f}) -> Action: {cause_to_action.get(c,'')}" 
                 for c,v in sorted(cause_contrib.items(), key=lambda x:x[1], reverse=True)]
    return "Please prioritize the following causes:\n" + "\n".join(llm_input)

# ================================
# FINAL FORECAST API FUNCTION
# ================================
# ================================
# FINAL FORECAST API FUNCTION
# ================================
def get_forecast(patient_id: int, start_week: int, end_week: int):

    try:

        if embeddings is None or model is None:
            return {"error": "Model not loaded"}

        if patient_id < 0 or patient_id >= len(embeddings):
            return {"error": f"Invalid patient ID: {patient_id}"}

        # ✅ USE USER INPUT
        s = int(start_week)
        e = int(end_week)

        if s >= e:
            return {"error": "Start week must be smaller than end week"}

        weeks = np.arange(s, e + 1)

        # ================================
        # NORMAL CURVE
        # ================================
        normal = get_biological_normal_curve(s, e, input_dim)

        # ================================
        # PATIENT FORECAST
        # ================================
        patient = forecast_patient(patient_id, model, embeddings, s, e)

        # ================================
        # INTERPOLATION FIX
        # ================================
        if patient.shape[0] != normal.shape[0]:

            f = interp1d(
                np.arange(patient.shape[0]),
                patient[:, 0],
                fill_value="extrapolate"
            )

            vals = f(
                np.linspace(0, patient.shape[0]-1, normal.shape[0])
            )

            patient = np.tile(
                vals.reshape(-1,1),
                (1, input_dim)
            )

        # ================================
        # PCA
        # ================================
        n_pca, p_pca = apply_pca(normal, patient)

        # ================================
        # DIVERGENCE
        # ================================
        div = compute_div(n_pca, p_pca)

        # ================================
        # FEATURES
        # ================================
        features, contrib = explain_features(normal, patient)

        # ================================
        # RISK DETECTION
        # ================================
        risk, start_week_detected = detect_risk(div, weeks)

        # ================================
        # MEDICAL KNOWLEDGE
        # ================================
        medical_reasons = extract_medical_reasons(medical_knowledge)

        actions = suggest_actions(medical_reasons)

        # ================================
        # REPORTS
        # ================================
        report = generate_report(
            risk,
            start_week_detected,
            features,
            medical_reasons,
            actions
        )

        prioritized_report = generate_prioritized_report(
            features,
            contrib,
            medical_knowledge,
            risk,
            start_week_detected
        )

        # ================================
        # EXPECTED CURVE
        # ================================
        expected_growth = np.linspace(
            p_pca[:,0].min(),
            1.0,
            len(weeks)
        )

        # ================================
        # RESPONSE
        # ================================
        return {

            "risk": risk,

            "start_week": int(start_week_detected)
            if start_week_detected else None,

            "weeks": weeks.tolist(),

            "normal": n_pca[:,0].tolist(),

            "patient": p_pca[:,0].tolist(),

            "expected": expected_growth.tolist(),

            "divergence": div.tolist(),

            "features": features,

            "contribution": {
                k: float(v) for k,v in contrib.items()
            },

            "medical_reasons": medical_reasons,

            "actions": actions,

            "report": report,

            "priority_report": prioritized_report
        }

    except Exception as e:
        return {"error": str(e)}