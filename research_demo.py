"""Lightweight, deterministic inference for fixed synthetic demo cases."""
import json
import math
from pathlib import Path
from functools import lru_cache

MODEL_PATH = Path(__file__).resolve().parent / "models" / "research_demo.json"

@lru_cache(maxsize=1)
def load_model():
    return json.loads(MODEL_PATH.read_text())

def model_status():
    try:
        model = load_model()
        return {"demo_ready": True, "version": model["version"], "examples": len(model["examples"]),
                "metrics": model["metrics"], "image_model_ready": False,
                "patient_predictions_enabled": False,
                "reason": "Synthetic demo only; independent clinical validation and image weights are unavailable."}
    except (OSError, ValueError, KeyError):
        return {"demo_ready": False, "image_model_ready": False, "patient_predictions_enabled": False}

def demo_result(case_id):
    model = load_model()
    case = next((c for c in model["examples"] if c["case_id"] == case_id), None)
    if case is None:
        raise ValueError("Unknown synthetic case")
    x = case["features"]
    logits = [sum(a*b for a,b in zip(w,x)) + b0 for w,b0 in zip(model["coef"],model["intercept"])]
    largest = max(logits)
    exps = [math.exp(v-largest) for v in logits]
    denominator = sum(exps)
    probabilities = [p/denominator for p in exps]
    best = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {"case_id": case_id, "synthetic": True, "expected_class": case["expected_class"],
            "predicted_class": model["classes"][best],
            "scores": {str(c): round(p, 4) for c,p in zip(model["classes"], probabilities)},
            "not_clinical": True, "version": model["version"]}
