import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.config import UPLOAD_DIR, OUTPUT_DIR
from src.inference import run_full_analysis
from src.analytics_store import init_db, add_record, get_analytics_summary, get_all_records
from src.referral_network import (
    get_referral_recommendation, get_network_summary, list_villages,
)

app = FastAPI(title="DR Screening API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

init_db()


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    age: int = Form(...),
    gender: str = Form(...),
    village: str = Form(None),
):
    if not (0 < age < 130):
        raise HTTPException(status_code=422, detail="Age must be between 1 and 129.")

    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        results = run_full_analysis(file_path, age=age, gender=gender)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    
    if results.get("prediction"):
        add_record(
            filename=file.filename,
            age=age,
            gender=gender,
            prediction=results["prediction"],
            confidence=results.get("confidence"),
        )

        if village:
            results["referral"] = get_referral_recommendation(village, results["prediction"])

    return results


@app.get("/analytics")
def analytics():
    return get_analytics_summary()


@app.get("/records")
def records():
    return get_all_records()


@app.get("/network/villages")
def network_villages():
    return {"villages": list_villages()}


@app.get("/network")
def network():
    """Full referral network: graph (for drawing), PHC centrality (bottleneck
    detection), and catchment communities."""
    return get_network_summary()


@app.get("/referral/{village}")
def referral(village: str, severity: str = None):
    result = get_referral_recommendation(village, severity)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "DR Screening API. POST an image to /analyze with age and gender form fields.",
    }
