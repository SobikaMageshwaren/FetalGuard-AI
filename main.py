# ================================
# 🚀 MEDICAL AI BACKEND
# ================================

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

import miscarriage
import fetal_forecasting

# ================================
# INIT APP
# ================================
app = FastAPI(title="Medical AI Backend", version="1.0")

# ================================
# CORS CONFIG
# ================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================================
# REQUEST SCHEMAS
# ================================

# 🔹 For Miscarriage API
class PatientRequest(BaseModel):
    patient_id: int


# 🔹 For Fetal Growth Forecast
class ForecastRequest(BaseModel):
    patient_id: int
    start_week: int
    end_week: int


# ================================
# HEALTH CHECK
# ================================
@app.get("/")
def home():
    return {
        "status": "running",
        "message": "Medical AI Backend Running 🚀"
    }


# ================================
# 🧠 MISCARRIAGE PREDICTION API
# ================================
@app.post("/predict-miscarriage")
def predict_miscarriage(data: PatientRequest):

    print("🧠 Miscarriage API HIT")

    try:

        result = miscarriage.get_patient_result(data.patient_id)

        print("📊 Miscarriage Result:", result)

        if not result:
            return {
                "status": "error",
                "type": "miscarriage_prediction",
                "message": "Empty result returned"
            }

        if "error" in result:
            return {
                "status": "error",
                "type": "miscarriage_prediction",
                "message": result["error"]
            }

        return {
            "status": "success",
            "type": "miscarriage_prediction",
            "data": result
        }

    except Exception as e:

        print("❌ Miscarriage ERROR:", str(e))

        return {
            "status": "error",
            "type": "miscarriage_prediction",
            "message": str(e)
        }


# ================================
# 🤰 FETAL GROWTH FORECAST API
# ================================
@app.post("/forecast-growth")
def forecast_growth(data: ForecastRequest):

    print("🤰 Forecast API HIT")

    try:

        result = fetal_forecasting.get_forecast(
            data.patient_id,
            data.start_week,
            data.end_week
        )

        print("📊 Forecast Result:", result)

        if not result:
            return {
                "status": "error",
                "type": "fetal_growth_forecast",
                "message": "Empty result returned"
            }

        if "error" in result:
            return {
                "status": "error",
                "type": "fetal_growth_forecast",
                "message": result["error"]
            }

        return {
            "status": "success",
            "type": "fetal_growth_forecast",
            "data": result
        }

    except Exception as e:

        print("❌ Forecast ERROR:", str(e))

        return {
            "status": "error",
            "type": "fetal_growth_forecast",
            "message": str(e)
        }


# ================================
# 🧪 DEBUG ROUTE
# ================================
@app.get("/test-forecast/{patient_id}/{start_week}/{end_week}")
def test_forecast(patient_id: int, start_week: int, end_week: int):

    print("🧪 Debug Forecast HIT")

    try:

        result = fetal_forecasting.get_forecast(
            patient_id,
            start_week,
            end_week
        )

        return {
            "status": "success",
            "type": "debug_forecast",
            "data": result
        }

    except Exception as e:

        return {
            "status": "error",
            "type": "debug_forecast",
            "message": str(e)
        }


# ================================
# RUN
# ================================
# uvicorn main:app --reload