# ============================================
# 🔥 CRITICAL FIX: LIMIT THREAD USAGE
# ============================================
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# ============================================
# IMPORTS
# ============================================
import pandas as pd

# ============================================
# FILE PATHS
# ============================================
DATA_PATH = "D:/8 SEM LAB/GEN_AI_LAB/project/datasets/FINAL_BALANCED_DATASET.csv"
PRED_PATH = "D:/8 SEM LAB/GEN_AI_LAB/project/datasets/predictions.csv"
SUMMARY_PATH = "D:/8 SEM LAB/GEN_AI_LAB/project/datasets/patient_summaries.csv"
RAG_PATH = "D:/8 SEM LAB/GEN_AI_LAB/project/datasets/patient_answers.csv"

# ============================================
# LOAD DATA (LIGHTWEIGHT)
# ============================================
print("📂 Loading data...")

# Load only necessary columns to reduce memory
df = pd.read_csv(DATA_PATH, usecols=[
    'patient_id','age','bmi','systolic_bp','diastolic_bp',
    'hemoglobin','diabetes','hypertension'
])

pred_df = pd.read_csv(PRED_PATH, usecols=[
    'patient_id','predicted_risk_label'
])

summary_df = pd.read_csv(SUMMARY_PATH)

rag_df = pd.read_csv(RAG_PATH)

# ============================================
# MERGE
# ============================================
merged_df = df.drop_duplicates(subset=['patient_id']) \
    .merge(pred_df, on='patient_id', how='left') \
    .merge(summary_df, on='patient_id', how='left') \
    .merge(rag_df, on='patient_id', how='left')

print("✅ Data Ready!\n")

# ============================================
# DISPLAY FUNCTION
# ============================================
def display_patient_info(patient):

    print("\n===============================")
    print(f"🆔 Patient ID: {patient['patient_id']}")
    print("===============================\n")

    print("📊 BASIC DETAILS")
    print(f"Age: {patient['age']}")
    print(f"BMI: {patient['bmi']}")
    print(f"Blood Pressure: {patient['systolic_bp']}/{patient['diastolic_bp']}")
    print(f"Hemoglobin: {patient['hemoglobin']}")
    print(f"Diabetes: {'Yes' if patient['diabetes'] else 'No'}")
    print(f"Hypertension: {'Yes' if patient['hypertension'] else 'No'}")

    print("\n⚠️ RISK PREDICTION")
    print(f"Predicted Risk Level: {patient['predicted_risk_label']}")

    print("\n🧾 SUMMARY")
    print(patient['summary'])

    print("\n🧠 CLINICAL REASONING (RAG)")
    print(patient['answer'])

    print("\n===============================\n")


# ============================================
# SEARCH FUNCTION (OPTIMIZED)
# ============================================
def search_patient(patient_id):

    result = merged_df.loc[merged_df['patient_id'] == patient_id]

    if result.empty:
        print("❌ Patient not found!")
    else:
        display_patient_info(result.iloc[0])

def get_patient_result(patient_id):

    try:
        patient_id = int(patient_id)   # ✅ FIX HERE
    except:
        return {"error": "Invalid Patient ID"}

    result = merged_df.loc[merged_df['patient_id'] == patient_id]

    if result.empty:
        return {"error": "Patient not found"}

    patient = result.iloc[0]

    return {
        "patient_id": int(patient["patient_id"]),
        "age": float(patient["age"]),
        "bmi": float(patient["bmi"]),
        "blood_pressure": f"{round(patient['systolic_bp'],1)}/{round(patient['diastolic_bp'],1)}",
        "hemoglobin": float(patient["hemoglobin"]),
        "diabetes": bool(patient["diabetes"]),
        "hypertension": bool(patient["hypertension"]),
        "risk_level": patient["predicted_risk_label"],
        "summary": patient["summary"],
        "clinical_reasoning": patient["answer"]
    }
# ============================================
# MAIN
# ============================================
def main():

    print("===================================")
    print("🤖 Clinical AI - Miscarriage Risk System")
    print("===================================\n")

    while True:

        user_input = input("Enter Patient ID (or 'exit'): ")

        if user_input.lower() == "exit":
            print("👋 Exiting...")
            break

        try:
            patient_id = int(user_input)
            search_patient(patient_id)
        except:
            print("❌ Enter a valid numeric Patient ID!")


# ============================================
# RUN
# ============================================
if __name__ == "__main__":
    main()