

import streamlit as st
import time 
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

st.set_page_config(page_title="NEURO-PULSE | AI Wellbeing Observatory", page_icon="🧠", layout="wide")

lang = st.radio("Language / ভাষা / भाषा", ["English", "বাংলা", "हिन्दी"], horizontal=True)

banners = {
    "English": "🚨 Immediate Support Always Available (24/7 Free & Confidential): Tele-MANAS (Govt. of India): Call 14416 or 1800-891-4416 | Kiran Helpline: 1800-599-0019 | Global Directory: https://findahelpline.com — Disclaimer: Educational CBSE Class XII AI Capstone prototype using synthetic data. Does NOT provide medical advice, clinical diagnosis, or personal risk assessment.",
    "বাংলা": "🚨 তাৎক্ষণিক সহায়তা সর্বদা উপলব্ধ (২৪/৭ বিনামূল্যে এবং গোপনীয়): টেলি-মানস (ভারত সরকার): কল করুন 14416 অথবা 1800-891-4416 | কিরণ হেল্পলাইন: 1800-599-0019 — দাবিত্যাগ: এটি সিন্থেটিক ডেটা ব্যবহার করে তৈরি একটি শিক্ষামূলক প্রোটোটাইপ। এটি কোনো চিকিৎসা পরামর্শ বা ব্যক্তিগত ঝুঁকি মূল্যায়ন প্রদান করে না।",
    "हिन्दी": "🚨 तत्काल सहायता हमेशा उपलब्ध (24/7 निःशुल्क और गोपनीय): टेली-मानस (भारत सरकार): कॉल करें 14416 या 1800-891-4416 | किरण हेल्पलाइन: 1800-599-0019 — अस्वीकरण: यह सिंथेटिक डेटा का उपयोग करने वाला एक शैक्षिक प्रोटोटाइप है। यह चिकित्सा सलाह या व्यक्तिगत जोखिम मूल्यांकन प्रदान नहीं करता है।"
}

st.error(banners[lang])

st.title("🧠 NEURO-PULSE: Student Wellbeing & Explainable AI Observatory")
st.caption("Aligned with UN SDG 3 (Good Health & Well-being) • Zero Personal Data Stored • Transparent Machine Learning")

@st.cache_data
def load_data():
    return pd.read_csv("synthetic_wellbeing_data.csv")

df = load_data()
feature_cols = ["study_hours", "sleep_hours", "screen_time_hrs", "physical_mins", "social_connection_score", "exam_days_left"]

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. What-If AI Simulator",
    "2. Bias & Metrics Lab",
    "3. Calm Tools & Shredder",
    "4. Verified Support & Scripts",
    "5. Live QR Code & About"
])

with tab1:
    st.subheader("Interactive Lifestyle Pattern Explorer (Synthetic Model Inference)")
    col1, col2 = st.columns([1, 1.3], gap="large")
    with col1:
        study_hrs = st.slider("Daily Study Hours", 2.0, 12.0, 7.5, 0.5)
        sleep_hrs = st.slider("Nightly Sleep Hours", 3.0, 9.5, 6.0, 0.5)
        screen_hrs = st.slider("Recreational Screen Time (hrs)", 0.5, 8.0, 3.5, 0.5)
        phys_mins = st.slider("Daily Physical Activity (mins)", 0, 60, 20, 5)
        social_score = st.slider("Social / Peer Connection (1 = Low, 5 = High)", 1, 5, 3, 1)
        exam_days = st.slider("Days Until Next Major Exam", 1, 45, 12, 1)
        input_data = pd.DataFrame([[study_hrs, sleep_hrs, screen_hrs, phys_mins, social_score, exam_days]], columns=feature_cols)
    with col2:
        X, y = df[feature_cols], df["support_pathway"]
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
        dt_model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X, y)
        lr_model = LogisticRegression(max_iter=1000, random_state=42).fit(X, y)
        rf_pred = rf_model.predict(input_data)[0]
        rf_conf = np.max(rf_model.predict_proba(input_data)) * 100
        st.success(f"Suggested Guide: {rf_pred} (Pattern Match: {rf_conf:.1f}%)")
        m1, m2, m3 = st.columns(3)
        m1.info(f"Random Forest:\n\n{rf_pred}")
        m2.info(f"Decision Tree:\n\n{dt_model.predict(input_data)[0]}")
        m3.info(f"Logistic Regression:\n\n{lr_model.predict(input_data)[0]}")
        importances = pd.Series(rf_model.feature_importances_, index=["Study Hours", "Sleep Hours", "Screen Time", "Physical Activity", "Social Connection", "Exam Proximity"]).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(6, 2.8))
        importances.plot(kind="barh", color="#2E86C1", ax=ax)
        ax.set_title("Global Feature Influence in Random Forest Classifier")
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("#### 📊 Your Inputs vs. Healthy Baseline")
        b1, b2, b3 = st.columns(3)
        b1.metric("Sleep", f"{sleep_hrs} hrs", f"{sleep_hrs - 8.0:+.1f} hrs vs ideal")
        b2.metric("Screen Time", f"{screen_hrs} hrs", f"{screen_hrs - 2.0:+.1f} hrs vs ideal", delta_color="inverse")
        b3.metric("Activity", f"{phys_mins} mins", f"{phys_mins - 45:+d} mins vs ideal")
with tab2:
    st.subheader("Model Evaluation, Confusion Matrix & Algorithmic Bias Simulator")
    c1, c2 = st.columns([1, 2])
    with c1:
        algo_choice = st.selectbox("Select Algorithm", ["Random Forest", "Decision Tree", "Logistic Regression"])
        bias_mode = st.checkbox("Inject Dataset Bias (Remove 80% Peer data)", value=False)
    with c2:
        X_train, X_test, y_train, y_test = train_test_split(df[feature_cols], df["support_pathway"], test_size=0.25, random_state=42, stratify=df["support_pathway"])
        if bias_mode:
            keep_mask = (y_train != "Peer & Counselor Connection Toolkit") | (np.arange(len(y_train)) % 5 == 0)
            X_train, y_train = X_train[keep_mask], y_train[keep_mask]
        clf = RandomForestClassifier(n_estimators=100, random_state=42) if algo_choice == "Random Forest" else (DecisionTreeClassifier(max_depth=4, random_state=42) if algo_choice == "Decision Tree" else LogisticRegression(max_iter=1000, random_state=42))
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy", f"{accuracy_score(y_test, y_pred)*100:.1f}%")
        k2.metric("Precision", f"{precision_score(y_test, y_pred, average='weighted', zero_division=0)*100:.1f}%")
        k3.metric("Recall", f"{recall_score(y_test, y_pred, average='weighted', zero_division=0)*100:.1f}%")
        k4.metric("F1-Score", f"{f1_score(y_test, y_pred, average='weighted', zero_division=0)*100:.1f}%")
        fig_cm, ax_cm = plt.subplots(figsize=(6, 3.5))
        ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred, labels=clf.classes_), display_labels=["Balanced", "Exam", "Peer", "Sleep"]).plot(cmap="Blues", ax=ax_cm, colorbar=False)
        plt.tight_layout()
        st.pyplot(fig_cm)
        with st.expander("🔍 Inspect Synthetic Training Data (Zero Real Student Data)"):
            st.caption("Sample rows from the mathematically generated synthetic dataset:")
            st.dataframe(df.head(10), use_container_width=True)
            st.bar_chart(df["support_pathway"].value_counts())
            

with tab3:
    st.subheader("Zero-Storage Student Calm Sanctuary")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("### Ephemeral Worry Shredder")
        if "worry_text" not in st.session_state:
            st.session_state.worry_text = ""
        st.text_area("Write your thought here (never stored):", value=st.session_state.worry_text, height=130, key="worry_box")
        if st.button("Shred & Dissolve Thought", type="primary"):
            st.session_state.worry_text = ""
            st.success("Cleared! Zero bytes saved. Take one slow breath.")
    with right:
        st.markdown("### 4-7-8 Exam Focus Breathing Guide")
            st.info("1. Inhale through nose for 4 seconds\n\n2. Hold breath for 7 seconds\n\n3. Exhale slowly for 8 seconds\n\n4. Repeat 4 times.")
         if st.button("▶️ Start 1 Guided 4-7-8 Breathing Cycle"):
                    status = st.empty()
                    bar = st.progress(0)
                    phases = [
                        ("🌬️ Inhale slowly through nose...", 4),
                        ("⏸️ Hold your breath...", 7),
                        ("😮‍💨 Exhale slowly through mouth...", 8)
                    ]
                    for text, seconds in phases:
                        for s in range(1, seconds + 1):
                            status.info(f"**{text}** ({s}/{seconds}s)")
                            bar.progress(int((s / seconds) * 100))
                            time.sleep(1)
                        status.success("✅ Cycle complete! Repeat up to 4 times for calm focus.")
with tab4:
    st.subheader("How to Reach Out & Verified Support Directories")
    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        recipient = st.selectbox("Who would you like to talk to?", ["Parent / Guardian", "School Teacher", "School Counselor", "Close Friend"])
        scripts = {
            "Parent / Guardian": "Hi Mom/Dad, I have been feeling a lot of pressure with upcoming exams lately and it is affecting my sleep and focus. I wanted to share how I am feeling and see if we can plan a calmer routine together.",
            "School Teacher": "Hello Sir/Ma'am, I am trying my best to keep up with the syllabus, but I am feeling overwhelmed right now. Could you spare 5 minutes after class to help me prioritize what to focus on first?",
            "School Counselor": "Hi, I am a Class XII student dealing with heavy academic stress and fatigue. Could we schedule a short confidential session this week so I can learn healthier ways to manage my workload?",
            "Close Friend": "Hey, I have been feeling burnt out with studies lately. Do you have 10 minutes to take a walk or chat about something unrelated to exams?"
        }
        st.text_area("Ready-to-use conversation starter:", value=scripts[recipient], height=130)
    with c_right:
        st.markdown("### Verified Support Helplines (India & West Bengal)")
        st.markdown("- Tele-MANAS (Govt. of India 24/7): 14416 or 1800-891-4416\n- Kiran Mental Health Helpline: 1800-599-0019\n- Vandrevala Foundation: +91 9999 666 555\n- Global Directory: https://findahelpline.com")

with tab5:
    st.subheader("Instant App QR Code & CBSE Capstone Overview")
    q1, q2 = st.columns([1, 1.5], gap="large")
    with q1:
        app_url = st.text_input("Paste your live Streamlit website link here:", value="https://streamlit.app")
        qr = qrcode.QRCode(version=1, box_size=8, border=2)
        qr.add_data(app_url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        buf = BytesIO()
        img.save(buf, format="PNG")
        st.image(buf.getvalue(), caption="Scan to open NEURO-PULSE on any phone", width=220)
        st.download_button(label="Download QR Code PNG", data=buf.getvalue(), file_name="neuropulse_qr.png", mime="image/png")
    with q2:
        st.markdown("### CBSE Class XII AI Capstone Compliance")
        st.markdown("- Problem Domain: UN SDG 3 — Good Health and Well-being\n- Data Source: 100% Synthetic Lifestyle Dataset (100 records)\n- AI Models: Random Forest, Decision Tree, Logistic Regression\n- Ethics: Zero logins, zero personal data storage, permanent helpline banner.")
