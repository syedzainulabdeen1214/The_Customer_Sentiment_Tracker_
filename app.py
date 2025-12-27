import streamlit as st
import joblib
import os
import pandas as pd
import numpy as np
import altair as alt

# ===================== Page Config =====================
st.set_page_config(
    page_title="📊 Customer Sentiment Tracker",
    page_icon="📈",
    layout="wide"
)

# ===================== Custom CSS =====================
st.markdown("""
<style>
/* Soft neon gradient background for dashboard */
body {
    background: radial-gradient(circle at top left, #121212, #1C1C1C);
    color: #ffffff;
    font-family: 'Segoe UI', sans-serif;
}
/* Text area */
.stTextArea textarea {
    background-color: #1C1C1C;
    color: #FFDE7D;
    border: 2px solid #FFA500;
    border-radius: 12px;
    font-size: 16px;
}
/* Buttons */
.stButton>button {
    background: linear-gradient(90deg,#FFA500,#FF8C42);
    color: white;
    font-weight: bold;
    border-radius: 12px;
    padding: 10px 20px;
    box-shadow: 0 0 10px #FFA500;
    transition: all 0.3s ease-in-out;
}
.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 20px #FF8C42;
}
/* Headings */
h1, h3, h4 {
    text-shadow: 0 0 8px #FFA500;
}
/* Progress bar custom neon style */
.stProgress > div > div {
    background: linear-gradient(90deg,#8AFFA6,#42C7FF);
    box-shadow: 0 0 10px #42C7FF;
    border-radius: 12px;
}
/* Cards for dashboards */
.dashboard-card {
    background: linear-gradient(145deg,#1C1C1C,#121212);
    border-radius: 20px;
    padding: 20px;
    box-shadow: 0 0 20px rgba(0,255,255,0.2);
    transition: transform 0.3s;
    margin-bottom: 20px;
}
.dashboard-card:hover {
    transform: scale(1.02);
    box-shadow: 0 0 30px rgba(0,255,255,0.3);
}
</style>
""", unsafe_allow_html=True)

# ===================== Header =====================
st.markdown("<h1 style='text-align:center; color:#FF8C42;'>📊 Customer Sentiment Tracker</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align:center; color:#FFDE7D;'>Live Brand Reputation Monitoring</h4>", unsafe_allow_html=True)
st.write(" ")

# ===================== Paths =====================
MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

# ===================== Load Model =====================
model = None
vectorizer = None

if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
else:
    st.warning("⚠️ Model or vectorizer not found. Run 'trainer.py' first!")

# ===================== Tabs =====================
tab1, tab2, tab3 = st.tabs([
    "📝 Analyze Review", 
    "📊 Dashboard Insights", 
    "ℹ️ About Project"
])

# ===================== TAB 1 – Analyze Review =====================
with tab1:
    st.markdown("<div class='dashboard-card'>", unsafe_allow_html=True)
    user_review = st.text_area(
        "Type a customer review:",
        placeholder="Start typing...",
        height=150
    )

    if user_review and model is not None:
        vectorized = vectorizer.transform([user_review])
        prob = model.predict_proba(vectorized)[0]
        pos_score = prob[1]

        st.subheader("🔮 Sentiment Pulse:")
        st.progress(pos_score)

        if pos_score > 0.8:
            st.image("https://cdn-icons-png.flaticon.com/512/616/616408.png", width=80)
            st.markdown(f"<h3 style='color:#8AFFA6;'>Positive Sentiment: {pos_score*100:.1f}% 🔥 Brand is Booming!</h3>", unsafe_allow_html=True)
        elif pos_score < 0.2:
            st.image("https://cdn-icons-png.flaticon.com/512/1828/1828843.png", width=80)
            st.markdown(f"<h3 style='color:#FF6B6B;'>Negative Sentiment: {(1-pos_score)*100:.1f}% ⚠️ Reputation Alert!</h3>", unsafe_allow_html=True)
        else:
            st.image("https://cdn-icons-png.flaticon.com/512/565/565491.png", width=80)
            st.markdown(f"<h3 style='color:#FFD700;'>Neutral Sentiment: {pos_score*100:.1f}% ⚖️</h3>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ===================== TAB 2 – Dashboard Insights =====================
with tab2:
    st.markdown("<div class='dashboard-card'>", unsafe_allow_html=True)
    st.subheader("📈 Multi-Dashboard Overview")
    st.write("Live visualization of sentiment distribution and trends.")

    # Dummy data for demonstration (replace with real analytics)
    sentiment_data = pd.DataFrame({
        "Sentiment": ["Positive", "Neutral", "Negative"],
        "Count": [128, 47, 19]
    })

    # Bar chart for sentiment distribution
    st.markdown("### Sentiment Distribution")
    st.bar_chart(sentiment_data.set_index("Sentiment"))

    # Flow chart / trend chart
    st.markdown("### Sentiment Trend Over Time")
    trend_data = pd.DataFrame({
        "Date": pd.date_range(start="2025-01-01", periods=7),
        "Positive": np.random.randint(50, 150, size=7),
        "Neutral": np.random.randint(20, 60, size=7),
        "Negative": np.random.randint(5, 30, size=7)
    })

    trend_data_melted = trend_data.melt('Date', var_name='Sentiment', value_name='Count')
    chart = alt.Chart(trend_data_melted).mark_line(point=True).encode(
        x='Date:T',
        y='Count:Q',
        color='Sentiment:N'
    ).properties(width=800, height=400)
    st.altair_chart(chart, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ===================== TAB 3 – About Project =====================
with tab3:
    st.markdown("""
    <div class='dashboard-card'>
        <h2 style="color:#8AFFA6;">ℹ️ About Customer Sentiment Tracker</h2>
        <p>
        <b>Customer Sentiment Tracker</b> is a real-time sentiment analysis tool designed
        to monitor brand reputation through customer feedback. It leverages machine learning
        to determine whether reviews are positive, neutral, or negative, and provides actionable insights.
        </p>

        <h3 style="color:#FFD700;">🧠 How It Works</h3>
        <ul>
            <li>💬 User types or pastes a customer review</li>
            <li>📊 Text is transformed into numerical features using <b>TF-IDF or CountVectorizer</b></li>
            <li>🤖 Pre-trained <b>ML model</b> predicts sentiment probabilities</li>
            <li>🌟 Sentiment is displayed dynamically with a neon-style progress bar and icons</li>
        </ul>

        <h3 style="color:#FFD700;">⚙️ Technologies Used</h3>
        <ul>
            <li>Python</li>
            <li>Streamlit</li>
            <li>Scikit-learn</li>
            <li>Pandas & NumPy</li>
            <li>Joblib for model serialization</li>
        </ul>

        <h3 style="color:#FFD700;">🎯 Project Goal</h3>
        <p>
        To provide businesses with a quick, intuitive tool to gauge customer sentiment,
        detect potential reputation risks, and improve decision-making for marketing strategies.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ===================== Footer =====================
st.markdown("---")
st.markdown(
    "<p style='text-align:center;opacity:.7;'>© 2025 | Built by <b>Syed Zain ul Abdin</b> | Customer Sentiment Tracker AI 🤖</p>",
    unsafe_allow_html=True
)
