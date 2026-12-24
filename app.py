import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "divorce_prediction_model.pkl"
REFERENCE_PATH = BASE_DIR / "reference.tsv"

st.set_page_config(page_title="Relationship Assessment Demo", page_icon="📊", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_questions():
    # The supplied reference file is pipe-delimited despite its .tsv extension.
    ref = pd.read_csv(REFERENCE_PATH, sep="|")
    ref.columns = [c.strip().lower() for c in ref.columns]
    ref["atribute_id"] = pd.to_numeric(ref["atribute_id"], errors="raise")
    ref = ref.sort_values("atribute_id")
    return ref

st.title("Relationship Assessment — Prediction Demo")
st.caption("Educational machine-learning demonstration using the supplied Random Forest model.")

st.warning(
    "This tool is not a clinical assessment, relationship diagnosis, or a basis for "
    "important personal decisions. It only displays the model's learned class prediction. "
    "The supplied files do not explain which class means which real-world outcome."
)

try:
    model = load_model()
    questions = load_questions()
except Exception as exc:
    st.error(f"Could not load the supplied model or question reference: {exc}")
    st.stop()

if getattr(model, "n_features_in_", None) != len(questions):
    st.error(
        f"Model expects {getattr(model, 'n_features_in_', 'an unknown number of')} inputs, "
        f"but the reference file contains {len(questions)} questions."
    )
    st.stop()

st.write(
    "Answer all 54 statements using the response scale below. "
    "The scale is set to 0–4; please verify this range against the original dataset's "
    "data dictionary before using the app outside a classroom demonstration."
)
st.markdown("**Response scale:** 0 = lowest agreement / frequency · 4 = highest agreement / frequency")

with st.form("assessment_form"):
    answers = []
    for start in range(0, len(questions), 9):
        group = questions.iloc[start:start+9]
        with st.expander(f"Questions {start+1}–{start+len(group)}", expanded=(start == 0)):
            cols = st.columns(2)
            for idx, row in enumerate(group.itertuples(index=False)):
                qid = int(getattr(row, "atribute_id"))
                statement = str(getattr(row, "description"))
                with cols[idx % 2]:
                    value = st.slider(
                        f"Q{qid}. {statement}",
                        min_value=0, max_value=4, value=2, step=1,
                        key=f"q{qid}"
                    )
                answers.append((qid, value))
    submitted = st.form_submit_button("Run prediction", type="primary", use_container_width=True)

if submitted:
    answers.sort(key=lambda item: item[0])
    input_df = pd.DataFrame(
        [[value for _, value in answers]],
        columns=[f"Q{i}" for i in range(1, 55)]
    )
    try:
        prediction = model.predict(input_df)[0]
        st.subheader("Model result")
        st.metric("Predicted class", str(prediction))
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            prob_df = pd.DataFrame({
                "Class": [str(c) for c in model.classes_],
                "Model probability": probabilities
            })
            st.write("Model probability estimates")
            st.dataframe(
                prob_df.style.format({"Model probability": "{:.1%}"}),
                hide_index=True,
                use_container_width=True
            )
        st.caption(
            "Class labels are shown exactly as stored in the model (0/1). "
            "The provided reference file does not define their meaning."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with st.expander("About the supplied files"):
    st.write("- `divorce_prediction_model.pkl`: supplied trained Random Forest classifier.")
    st.write("- `reference.tsv`: 54 statement descriptions used as model input labels.")
    st.write("- No training dataset or class-label dictionary was included in the upload.")
