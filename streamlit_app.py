import json
import sys
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict import Predictor
from prediction_logging import predict_with_logging

st.set_page_config(page_title="Machine Failure Risk",
                   page_icon="⚙️",
                   layout="wide")


@st.cache_resource
def load_predictor():
    return Predictor()


st.title("Machine Failure Risk")
st.write("Explore a machine failure classifier using industrial measurements from the synthetic AI4I dataset.")
st.caption("The model classifies supplied measurements. "
           "It does not predict time remaining until failure.")

try:
    predictor = load_predictor()
except Exception:
    st.error("The model could not be loaded. Check the model files, decision policy, and installed dependency versions.")
    st.stop()

with st.form("prediction_form"):
    left, right = st.columns(2)

    with left:
        product_type = st.selectbox("Product type", ["L", "M", "H"])
        air_temperature = st.number_input("Air temperature (K)",
                                          min_value=0.1,
                                          value=298.1,
                                          step=0.1)
        process_temperature = st.number_input("Process temperature (K)",
                                              min_value=0.1,
                                              value=308.6,
                                              step=0.1)

    with right:
        rotational_speed = st.number_input("Rotational speed (rpm)",
                                           min_value=1,
                                           value=1551,
                                           step=1)
        torque = st.number_input("Torque (Nm)",
                                 min_value=0.1,
                                 value=42.8,
                                 step=0.1)
        tool_wear = st.number_input("Tool wear (min)",
                                    min_value=0,
                                    value=0,
                                    step=1)

    submitted = st.form_submit_button("Run prediction")

if submitted:
    payload = {"product_type": product_type,
        "air_temperature_k": air_temperature,
        "process_temperature_k": process_temperature,
        "rotational_speed_rpm": rotational_speed,
        "torque_nm": torque,
        "tool_wear_min": tool_wear}

    try:
        result = predict_with_logging(predictor, payload, channel="streamlit")
    except ValueError as error:
        st.error(str(error))
    except Exception:
        st.error("Prediction failed. Check the application logs.")
    else:
        st.session_state["last_prediction"] = {"input": payload, "prediction": result}

if "last_prediction" in st.session_state:
    saved = st.session_state["last_prediction"]
    result = saved["prediction"]

    st.subheader("Last submitted prediction")

    score_column, threshold_column = st.columns(2)
    score_column.metric("Model score", f"{result['model_score']:.4f}")
    threshold_column.metric("Fixed alert threshold", f"{result['threshold']:.4f}")

    if result["alert"]:
        st.warning("Alert: the model score meets the alert threshold.")
    else:
        st.info("No alert: the model score is below the alert threshold.")

    st.caption("Scores are uncalibrated model outputs, not verified failure "
               "probabilities. A no-alert result does not establish machine safety.")

    with st.expander("Submitted measurements and prediction details"):
        st.json(saved)

    st.download_button("Download prediction JSON",
                       data=json.dumps(saved, indent=2, allow_nan=False),
                       file_name="machine_failure_prediction.json",
                       mime="application/json")

st.caption(f"Model version: {predictor.model_id}")
