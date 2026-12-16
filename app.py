import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="FoG Detection | Parkinson's",
    page_icon="🧠",
    layout="wide",
)

DAPHNET_COLUMNS = [
    "Time", "Ankle_X", "Ankle_Y", "Ankle_Z",
    "Thigh_X", "Thigh_Y", "Thigh_Z",
    "Trunk_X", "Trunk_Y", "Trunk_Z", "Label"
]
SENSOR_COLUMNS = DAPHNET_COLUMNS[1:10]
WINDOW_SIZE = 128
STEP_SIZE = 64
MODEL_PATH = Path(__file__).parent / "gait_model_bundle.pkl"


@st.cache_resource
def load_model_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def read_recording(uploaded_file):
    """Read a Daphnet .txt (whitespace) or .csv recording."""
    raw = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()

    if filename.endswith(".txt"):
        df = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None)
    else:
        df = pd.read_csv(io.BytesIO(raw))

    # Raw Daphnet files have 11 columns and no header.
    if list(df.columns) != DAPHNET_COLUMNS:
        if df.shape[1] == 11 and not set(SENSOR_COLUMNS).issubset(df.columns):
            df.columns = DAPHNET_COLUMNS
        else:
            # Normalize header spacing/case for common CSV exports.
            df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in SENSOR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Could not identify the nine sensor columns. "
            "Upload a raw Daphnet .txt file (11 columns) or a CSV with "
            "headers: Time, Ankle_X, Ankle_Y, Ankle_Z, Thigh_X, Thigh_Y, "
            "Thigh_Z, Trunk_X, Trunk_Y, Trunk_Z, Label."
        )

    for col in SENSOR_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=SENSOR_COLUMNS).reset_index(drop=True)
    if len(df) < WINDOW_SIZE:
        raise ValueError(
            f"The recording has {len(df)} valid rows; at least "
            f"{WINDOW_SIZE} rows are needed for one 2-second window."
        )
    return df


def make_features(df, feature_names):
    """Match the notebook's 128-sample / 64-step feature extraction."""
    records = []
    for start in range(0, len(df) - WINDOW_SIZE + 1, STEP_SIZE):
        window = df.iloc[start:start + WINDOW_SIZE]
        features = {}
        for col in SENSOR_COLUMNS:
            values = window[col].to_numpy(dtype=float)
            features[f"{col}_mean"] = float(np.mean(values))
            features[f"{col}_std"] = float(np.std(values, ddof=1))
            features[f"{col}_min"] = float(np.min(values))
            features[f"{col}_max"] = float(np.max(values))
        records.append(features)

    X = pd.DataFrame(records)
    # Ensure exactly the same feature order used when training the model.
    X = X.reindex(columns=feature_names)
    if X.isna().any().any():
        raise ValueError(
            "The model's expected features do not match the extracted "
            "features. Please use the gait_model_bundle.pkl exported by "
            "the supplied notebook."
        )
    return X


st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    .hero {
      padding: 1.35rem 1.5rem; border-radius: 16px;
      background: linear-gradient(110deg, #102a43, #176b87);
      color: white; margin-bottom: 1rem;
    }
    .hero h1 {margin: 0; font-size: 2rem;}
    .hero p {margin: .4rem 0 0 0; opacity: .9;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🧠 Freezing of Gait Detection</h1>
      <p>Experimental machine-learning analysis of wearable accelerometer recordings</p>
    </div>
    """,
    unsafe_allow_html=True,
)

bundle = load_model_bundle()
if bundle is None:
    st.error(
        "Model file not found. Put gait_model_bundle.pkl in the same "
        "GitHub repository folder as app.py, then redeploy."
    )
    st.stop()

model = bundle["model"]
feature_names = bundle["feature_names"]

with st.sidebar:
    st.header("Project information")
    st.write("**Dataset:** Daphnet Freezing of Gait")
    st.write("**Model:** Random Forest")
    st.write("**Window:** 128 samples (2 seconds)")
    st.write("**Step:** 64 samples (1 second)")
    st.divider()
    st.caption(
        "Research demonstration only. This tool is not a medical device "
        "and must not be used for diagnosis or treatment decisions."
    )

tab1, tab2 = st.tabs(["📊 Analyze recording", "ℹ️ About the project"])

with tab1:
    st.subheader("Upload a sensor recording")
    st.write(
        "Upload one Daphnet recording as a whitespace-delimited `.txt` "
        "file or a `.csv` containing the nine sensor channels."
    )
    uploaded = st.file_uploader(
        "Choose a Daphnet recording",
        type=["txt", "csv"],
        help="Use one recording/session at a time.",
    )

    if uploaded is not None:
        try:
            recording = read_recording(uploaded)
            X_features = make_features(recording, feature_names)
            predictions = model.predict(X_features)

            result = pd.DataFrame({
                "Window": np.arange(1, len(predictions) + 1),
                "Prediction": [
                    "Freezing of Gait" if int(p) == 2 else "Normal Movement"
                    for p in predictions
                ],
                "Class": predictions.astype(int),
            })

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(X_features)
                classes = list(model.classes_)
                if 2 in classes:
                    result["FoG model score (%)"] = (
                        probabilities[:, classes.index(2)] * 100
                    ).round(1)

            fog_count = int(np.sum(predictions == 2))
            normal_count = int(np.sum(predictions == 1))
            total = len(predictions)

            st.success(
                f"Analysis complete: {total} windows processed "
                f"({WINDOW_SIZE} samples per window)."
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Windows analyzed", total)
            c2.metric("Normal movement windows", normal_count)
            c3.metric("FoG-classified windows", fog_count)

            st.subheader("Sensor signal")
            signal_col = st.selectbox(
                "Select sensor axis",
                SENSOR_COLUMNS,
                index=0,
            )
            plot_df = recording.reset_index().rename(
                columns={"index": "Sample"}
            )
            fig_signal = px.line(
                plot_df,
                x="Sample",
                y=signal_col,
                title=f"{signal_col} accelerometer signal",
            )
            fig_signal.update_layout(height=330, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_signal, use_container_width=True)

            st.subheader("Window-level model output")
            counts = result["Prediction"].value_counts().rename_axis(
                "Class"
            ).reset_index(name="Windows")
            fig_counts = px.bar(
                counts,
                x="Class",
                y="Windows",
                color="Class",
                title="Predicted windows by class",
            )
            fig_counts.update_layout(height=300, showlegend=False)
            st.plotly_chart(fig_counts, use_container_width=True)

            st.dataframe(result, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download prediction results",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="fog_prediction_results.csv",
                mime="text/csv",
            )
            st.info(
                "A window classified as FoG indicates that its sensor "
                "features resemble the model's FoG training class. It is "
                "not confirmation of a clinical freezing episode."
            )
        except Exception as exc:
            st.error(f"Could not analyze this file: {exc}")

with tab2:
    st.subheader("Project overview")
    st.write(
        "This student research project explores machine-learning "
        "classification of movement patterns associated with Freezing "
        "of Gait (FoG) in Parkinson's disease using the Daphnet dataset."
    )
    st.markdown(
        """
        **Workflow**
        1. Read wearable accelerometer signals from ankle, thigh and trunk.
        2. Divide the recording into 128-sample windows with a 64-sample step.
        3. Extract mean, standard deviation, minimum and maximum for each axis.
        4. Apply the trained Random Forest classifier to each window.
        5. Display the window-level classification results.
        """
    )
    st.warning(
        "This is an educational research prototype, not a clinically "
        "validated diagnostic, monitoring or fall-prevention system."
    )
