import json
import os
import joblib
import numpy as np
import pandas as pd
import shap


def init():
    global model, features, calibrator, explainer
    model_path = os.path.join(
        os.getenv("AZUREML_MODEL_DIR", "."),
        "champion_calibrated_bundle.joblib",
    )
    bundle = joblib.load(model_path)
    model = bundle["model"]
    features = bundle["features"]
    calibrator = bundle["calibrator"]
    explainer = shap.TreeExplainer(model)


def run(raw_data):
    payload = json.loads(raw_data)
    df_in = pd.DataFrame(payload["data"])[features]
    ead = float(payload.get("ead_usd", 5000.0))
    lgd = float(payload.get("lgd", 0.70))

    raw_probs = model.predict_proba(df_in)[:, 1]
    cal_pds = calibrator.transform(raw_probs)
    shap_vals = explainer.shap_values(df_in)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    responses = []
    for i in range(len(df_in)):
        pd_i = float(cal_pds[i])
        el_i = round(pd_i * lgd * ead, 2)
        tier = (
            "AUTO_APPROVE"
            if pd_i < 0.035
            else ("MANUAL_REVIEW" if pd_i <= 0.085 else "AUTO_DECLINE")
        )
        top3 = np.argsort(shap_vals[i])[::-1][:3]
        reasons = [
            {
                "feature": features[j],
                "risk_impact_shap": round(float(shap_vals[i][j]), 3),
            }
            for j in top3
        ]
        responses.append(
            {
                "calibrated_pd": round(pd_i, 4),
                "expected_loss_usd": el_i,
                "decision_tier": tier,
                "top_3_adverse_action_reasons": reasons,
            }
        )
    return {"predictions": responses}
