import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import qrcode
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# Page Configuration
st.set_page_config(
    page_title="NEURO-PULSE | AI Wellbeing & XAI Observatory",
    page_icon="🧠",
    layout="wide"
)

# Permanent Top Crisis Support Banner (CBSE Safety Guideline)
st.error(
    "🚨 **Immediate Support Always Available (24/7 Free & Confidential):** "
    "**Tele-MANAS (Govt. of India):** Call `14416` or `1800-891-4416` | "
    "**Kiran Helpline:** `1800-599-0019` | "
    "**Global Directory:** [findahelpline.com](https://findahelpline.com)  \n"
    "*Disclaimer: This is an educational CBSE Class XII AI Capstone prototype using synthetic data. It does NOT provide medical advice, clinical diagnosis, or personal risk assessment.*"
)

# Header
st.title("🧠 NEURO-PULSE: Student Wellbeing & Explainable AI Observatory")
st.caption("Aligned with **UN SDG 3 (Good Health & Well-being)** • Zero Personal Data Stored • Transparent Machine Learning")

# Load Synthetic Dataset
@st.cache_data
def load_data():
    return pd.read_csv("synthetic_wellbeing_data.csv")

df = load_data()
feature_cols = [
    "study_hours",
    "sleep_hours",
    "screen_time_hrs",
    "physical_mins",
    "social_connection_score",
    "exam_days_left"
]

# Navigation Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎛️ 1. What-If AI Simulator",
    "🔬 2. Bias & Metrics Lab",
    "🌿 3. Calm Tools & Worry Shredder",
    "📞 4. Verified Support & Scripts",
    "📱 5. Live QR Code & About"
])

# ==========================================
# TAB 1: INTERACTIVE WHAT-IF SIMULATOR & XAI
# ==========================================
with tab1:
    st.subheader("Interactive Lifestyle Pattern Explorer (Synthetic Model Inference)")
    st.write("Adjust the sliders below to explore how different daily routine patterns map to general educational wellness guides—and compare how **three different ML algorithms** interpret the same numbers.")

    col1, col2 = st.columns([1, 1.3], gap="large")

    with col1:
        st.markdown("#### Adjust Sample Routine Parameters")
        study_hrs = st.slider("Daily Study Hours", 2.0, 12.0, 7.5, 0.5)
        sleep_hrs = st.slider("Nightly Sleep Hours", 3.0, 9.5, 6.0, 0.5)
        screen_hrs = st.slider("Recreational Screen Time (hrs)", 0.5, 8.0, 3.5, 0.5)
        phys_mins = st.slider("Daily Physical Activity (mins)", 0, 60, 20, 5)
        social_score = st.slider("Social / Peer Connection (1 = Low, 5 = High)", 1, 5, 3, 1)
        exam_days = st.slider("Days Until Next Major Exam", 1, 45, 12, 1)

        input_data = pd.DataFrame([[
            study_hrs, sleep_hrs, screen_hrs, phys_mins, social_score, exam_days
        ]], columns=feature_cols)

    with col2:
        X = df[feature_cols]
        y = df["support_pathway"]

        rf_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
        dt_model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X, y)
        lr_model = LogisticRegression(max_iter=1000, random_state=42).fit(X, y)

        rf_pred = rf_model.predict(input_data)[0]
        dt_pred = dt_model.predict(input_data)[0]
        lr_pred = lr_model.predict(input_data)[0]
        rf_conf = np.max(rf_model.predict_proba(input_data)) * 100

        st.markdown("#### Primary Suggested Resource Pathway")
        st.success(f"📘 **{rf_pred}** *(Model Pattern Match: {rf_conf:.1f}%)*")

        st.markdown("#### Multi-Model Consensus Check")
        m1, m2, m3 = st.columns(3)
        m1.info(f"**Random Forest**\n\n{rf_pred}")
        m2.info(f"**Decision Tree**\n\n{dt_pred}")
        m3.info(f"**Logistic Regression**\n\n{lr_pred}")

        st.markdown("#### Explainable AI (XAI): Which Factors Drove This Result?")
        importances = pd.Series(rf_model.feature_importances_, index=[
            "Study Hours", "Sleep Hours", "Screen Time", "Physical Activity", "Social Connection", "Exam Proximity"
        ]).sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(6, 2.8))
        importances.plot(kind="barh", color="#2E86C1", ax=ax)
        ax.set_xlabel("Relative Feature Importance Weight")
        ax.set_title("Global Feature Influence in Random Forest Classifier")
        plt.tight_layout()
        st.pyplot(fig)

        st.caption("⚠️ **Responsible AI Note:** Even a 99% pattern match is only a mathematical similarity to synthetic rows—never a psychological assessment.")

# ==========================================
# TAB 2: DATA ETHICS, BIAS & METRICS LAB
# ==========================================
with tab2:
    st.subheader("Model Evaluation, Confusion Matrix & Algorithmic Bias Simulator")
    st.write("Explore standard CBSE evaluation metrics (**Accuracy, Precision, Recall, F1-Score**) and test what happens when training data becomes skewed.")

    c1, c2 = st.columns([1, 2])
    with c1:
        algo_choice = st.selectbox(
            "Select Classification Algorithm",
            ["Random Forest", "Decision Tree", "Logistic Regression"]
        )
        bias_mode = st.checkbox(
            "⚠️ Inject Dataset Bias (Remove 80% of 'Peer & Counselor' training examples)",
            value=False
        )
        st.info(
            "**Why test bias?** If an AI is trained mostly on exam-stress cases and rarely sees social-isolation cases, its **Recall** drops—meaning it misses people who need connection support."
        )

    with c2:
        X_train, X_test, y_train, y_test = train_test_split(
            df[feature_cols], df["support_pathway"], test_size=0.25, random_state=42, stratify=df["support_pathway"]
        )

        if bias_mode:
            keep_mask = (y_train != "Peer & Counselor Connection Toolkit") | (np.arange(len(y_train)) % 5 == 0)
            X_train = X_train[keep_mask]
            y_train = y_train[keep_mask]

        if algo_choice == "Random Forest":
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
        elif algo_choice == "Decision Tree":
            clf = DecisionTreeClassifier(max_depth=4, random_state=42)
        else:
            clf = LogisticRegression(max_iter=1000, random_state=42)

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy", f"{acc*100:.1f}%")
        k2.metric("Precision", f"{prec*100:.1f}%")
        k3.metric("Recall", f"{rec*100:.1f}%")
        k4.metric("F1-Score", f"{f1*100:.1f}%")

        fig_cm, ax_cm = plt.subplots(figsize=(6, 3.5))
        cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[
            "Balanced", "Exam Strategy", "Peer/Counselor", "Sleep Recovery"
        ])
        disp.plot(cmap="Blues", ax=ax_cm, colorbar=False)
        ax_cm.set_title(f"Confusion Matrix ({algo_choice}{' - BIASED' if bias_mode else ''})")
        plt.xticks(rotation=20)
        plt.tight_layout()
        st.pyplot(fig_cm)

    with st.expander("📂 View Synthetic Dataset Sample (100% Invented Records)"):
        st.dataframe(df.head(15), use_container_width=True)

# ==========================================
# TAB 3: CALM TOOLS & ZERO-TRACE WORRY SHREDDER
# ==========================================
with tab3:
    st.subheader("Zero-Storage Student Calm Sanctuary")
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("### 🗑️ Ephemeral Worry Shredder")
        st.write("Type out whatever is stressing you right now. When you click **Shred & Dissolve**, it vanishes permanently—**nothing is saved to any database or file.**")
        if "worry_text" not in st.session_state:
            st.session_state.worry_text = ""

        worry_input = st.text_area(
            "Write your thought here (100% private, never stored):",
            value=st.session_state.worry_text,
            height=130,
            key="worry_box"
        )
        if st.button("🔥 Shred & Dissolve Thought", type="primary"):
            st.session_state.worry_text = ""
            st.toast("Poof! Your thought has been completely cleared from memory.", icon="✨")
            st.success("Cleared! Zero bytes saved. Take one slow breath.")

    with right:
        st.markdown("### 🌬️ 4-7-8 Exam Focus Breathing Guide")
        st.write("Use this proven rhythmic pacing technique before opening your textbook or entering an exam hall:")
        st.info(
            "1. **Inhale quietly through your nose** for **4 seconds**\n"
            "2. **Hold your breath gently** for **7 seconds**\n"
            "3. **Exhale slowly through your mouth** for **8 seconds**\n"
            "4. **Repeat 4 times** to slow your heart rate and reset focus."
        )
        st.markdown("### 💡 Quick Study Reset Rules")
        st.write("- **50/10 Rule:** 50 minutes focused revision + 10 minutes away from screens.\n- **Sleep Anchor:** Protecting 7 hours of sleep improves memory recall far more than late-night cramming.")

# ==========================================
# TAB 4: VERIFIED SUPPORT & CONVERSATION SCRIPTS
# ==========================================
with tab4:
    st.subheader("How to Reach Out & Verified Support Directories")
    c_left, c_right = st.columns(2, gap="large")

    with c_left:
        st.markdown("### 💬 'Bridge to a Human' Conversation Builder")
