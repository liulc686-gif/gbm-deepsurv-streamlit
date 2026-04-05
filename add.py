import streamlit as st
import pandas as pd
import numpy as np
import torch
import joblib
import torchtuples as tt
import plotly.graph_objects as go
from pycox.models import CoxPH

# ==========================================
# 1. Page Configuration & Styling (Combine styles A & B)
# ==========================================
st.set_page_config(page_title="GBM Survival Calculator", layout="wide")

# Custom Title styling inspired by Style B
st.markdown("""
<div style="background-color:#fff;padding:10px;border-radius:10px">
<h1 style="color:#212529;text-align:left;font-weight:bold;">Glioblastoma (GBM) Survival Calculator</h1>
<p style="color:#6c757d;text-align:left;font-size:16px;">Predicting Post-Operative Survival Probability</p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# Instructions inspired by Style B
st.write(
    "Please provide the patient's clinical and demographic characteristics. All required preprocessing will be handled automatically.")


# ==========================================
# 2. Resource Loading with Caching
# ==========================================
@st.cache_resource
def load_assets():
    with st.spinner('Loading prediction model...'):
        # NOTE: Ensure 'in_features = 34' matches your preprocessor dimensions
        in_features = 34
        net = tt.practical.MLPVanilla(in_features, [512, 256, 128, 64, 32], 1, True, 0.2)
        model = CoxPH(net)
        model.load_net('deepsurv_net.pt', weights_only=False)  # Important for compatibility

        preprocessor = joblib.load('preprocessor.joblib')
        model.baseline_hazards_ = joblib.load('baseline_hazards.joblib')
        income_quantiles = joblib.load('income_quantiles.joblib')

    return model, preprocessor, income_quantiles


model, preprocessor, income_quantiles = load_assets()

# ==========================================
# 3. Sidebar Input with Clean English Labels
# ==========================================
st.sidebar.header("Patient Input Variables")

# --- Numeric Inputs ---
age = st.sidebar.number_input("Age (years)", min_value=1, max_value=120, value=60, step=1)
income = st.sidebar.number_input("Family Income ($)", min_value=0, value=100000)

# --- Categorical Inputs with clean English labels (mapped to data subset strings in backend) ---
sex = st.sidebar.selectbox("Sex", ["Female", "Male"])
race = st.sidebar.selectbox("Race", ["White", "Black", "Asian or P"])
laterality = st.sidebar.selectbox("Laterality", ["Midline", "Left", "Right"])
# Use clean labels in UI for professional look
eor = st.sidebar.selectbox("Extent of Resection (EOR)", ["GTR", "STR", "Biopsy", "No Surgery", "Unknown"])
radio = st.sidebar.selectbox("Radiotherapy", ["Yes", "No"])
chemo = st.sidebar.selectbox("Chemotherapy", ["Yes", "No"])
marital = st.sidebar.selectbox("Marital Status", ["Married", "Single"])
extension = st.sidebar.selectbox("Tumor Extension",
                                 ["Confined", "Midline Crossing", "Ventricles", "Extra-cerebral", "Unknown"])

# Mappings to match data subset strings used in preprocessing joblib
# This ensures a clean UI while maintaining backend compatibility
eor_ui_map = {"GTR": "GTR", "STR": "STR", "Biopsy": "Biopsy", "No Surgery": "No Surger", "Unknown": "Unknown"}
radio_ui_map = {"Yes": "Yes", "No": "No/Unknc"}
chemo_ui_map = {"Yes": "Yes", "No": "No/Unknc"}
marital_ui_map = {"Married": "Married", "Single": "Unmarriec"}
extension_ui_map = {"Confined": "Confined t", "Midline Crossing": "Midline Cr", "Ventricles": "Ventricles",
                    "Extra-cerebral": "Extra-cere", "Unknown": "Unknown"}

# ==========================================
# 4. Preprocessing & Prediction Logic
# ==========================================
# Prediction results container
results_container = st.container()

with results_container:
    if st.sidebar.button("Predict Survival Probability"):
        with st.spinner('Calculating probabilities...'):
            # 1. Create raw DataFrame
            raw_input = pd.DataFrame([{
                "Age": age, "Income": income, "Sex": sex, "Race": race,
                "Laterality": laterality, "EOR": eor, "Radiotherapy": radio,
                "Marital": marital, "Chemotherapy": chemo, "Extension": extension
            }])

            # 2. Derive backend features
            raw_input["Age2"] = raw_input["Age"] ** 2
            raw_input["Income_group"] = pd.cut(raw_input["Income"], bins=income_quantiles, labels=False,
                                               include_lowest=True).fillna(0).astype(int)

            # 3. Apply mappings to data strings used by preprocessor
            # (Map clean UI to internal data strings: e.g. "No Surgery" -> "No Surger")
            raw_input["EOR"] = raw_input["EOR"].map(eor_ui_map)
            raw_input["Radiotherapy"] = raw_input["Radiotherapy"].map(radio_ui_map)
            raw_input["Chemotherapy"] = raw_input["Chemotherapy"].map(chemo_ui_map)
            raw_input["Marital"] = raw_input["Marital"].map(marital_ui_map)
            raw_input["Extension"] = raw_input["Extension"].map(extension_ui_map)

            # 4. Transform: StandardScaler + OneHot
            try:
                x_preprocessed = preprocessor.transform(raw_input).astype("float32")
                # Predict curve
                surv_df = model.predict_surv_df(x_preprocessed)

                # Get specific points (assume time is in months)
                node_times = [12, 36, 60]  # 1, 3, 5 years
                node_probs = []
                for t in node_times:
                    # Find closest time point and get prob. Convert index and t to numpy for robust comparison.
                    time_idx = (np.abs(np.array(surv_df.index) - t)).argmin()
                    node_probs.append(surv_df.iloc[time_idx, 0])

                # Layout results
                st.subheader("Survival Predictions")
                c1, c2, c3 = st.columns(3)
                c1.metric("1-Year Survival", f"{node_probs[0]:.1%}")
                c2.metric("3-Year Survival", f"{node_probs[1]:.1%}")
                c3.metric("5-Year Survival", f"{node_probs[2]:.1%}")

                # Create interactive plot (Style A points and labels)
                fig = go.Figure()

                # Main survival curve
                fig.add_trace(go.Scatter(x=surv_df.index, y=surv_df.iloc[:, 0], mode='lines', name="Survival Prob.",
                                         line=dict(color='#007bff', width=3)))

                # Highlights at 1, 3, 5 years with red dots and labels
                for t, p in zip(node_times, node_probs):
                    fig.add_trace(go.Scatter(
                        x=[t], y=[p],
                        mode='markers+text',
                        text=f"{p:.1%}",
                        textposition="top right",
                        marker=dict(size=12, color='red'),
                        showlegend=False  # hide from legend
                    ))
                    # Add horizontal dash lines for reference, like A's grid
                    fig.add_shape(type="line", x0=0, y0=p, x1=t, y1=p, line=dict(color="red", width=1, dash="dash"))
                    # Add vertical dash lines
                    fig.add_shape(type="line", x0=t, y0=0, x1=t, y1=p, line=dict(color="red", width=1, dash="dash"))

                fig.update_layout(
                    title="Predicted Survival Curve",
                    xaxis_title="Time (Months)",
                    yaxis_title="Survival Probability",
                    yaxis=dict(range=[0, 1.05]),
                    template="plotly_white",
                    margin=dict(l=0, r=10, t=50, b=0)
                )

                st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(
                    f"Prediction failed. Please ensure the inputs are correct and match the training data format. Error: {e}")

    else:
        st.info("👈 Please enter the patient's data in the sidebar and click 'Predict'.")

st.markdown("---")
# Professional Instruction and Disclaimer derived from Style B
st.caption(
    "Instructions: 1. Select patient's data on the left. 2. Press predict button. 3. The model will generate predictions.")
st.caption(
    "Disclaimer: This tool is for research purposes only and its results should not be used as the sole basis for medical decisions.")