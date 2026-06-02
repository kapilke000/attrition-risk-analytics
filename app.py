
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# --- ADVANCED EXECUTIVE PAGE CONFIG ---
st.set_page_config(
    page_title="Customer Retention Analytics Hub",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- MODERN ULTRA-PREMIUM JET BLACK INTERFACE (CSS) ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    /* Clean Dark Global Font & Premium Palette */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        background-color: #090d16 !important; /* Elegant Soft Jet-Black */
        color: #f8fafc !important; 
    }
    
    /* Sleek Sidebar Design */
    [data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
    }
    
    /* Executive Crisp Title */
    .main-title { 
        font-size: 36px; 
        font-weight: 700; 
        color: #ffffff;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1px; 
        margin-bottom: 2px; 
    }
    .sub-title { 
        font-size: 14px; 
        color: #64748b; 
        font-weight: 400;
        margin-bottom: 30px; 
    }
    
    /* Premium Dark Card Styling */
    .premium-card { 
        background: #0f172a; 
        padding: 24px; 
        border-radius: 16px; 
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
        margin-bottom: 25px;
    }
    
    /* Clean Metrics Row for Dark Mode */
    div[data-testid="stMetric"] {
        background: #0f172a;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 16px 20px;
        border-radius: 12px;
    }
    div[data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 26px !important;
        font-weight: 700 !important;
        color: #ffffff !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- MODEL LOADING ENGINE ---
@st.cache_resource
def load_analytics_engine():
    try:
        return joblib.load("naive.joblib")
    except Exception as e:
        st.error(f"Engine Boot Error: {e}")
        return None

model = load_analytics_engine()

# --- SIDEBAR CONTROLS ---
st.sidebar.markdown('<h2 style="color:#38bdf8; font-weight:700; font-size:22px; letter-spacing:-0.5px;">⚙️ Parameters</h2>', unsafe_allow_html=True)
st.sidebar.markdown("---")

with st.sidebar.expander("👤 Customer Profile", expanded=True):
    customer_age = st.number_input("Age", min_value=18, max_value=100, value=46)
    gender = st.selectbox("Gender", ["Female", "Male"])
    education = st.selectbox("Education Level", ["Graduate", "High School", "College", "Uneducated", "Post-Graduate", "Doctorate", "Unknown"])
    marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced", "Unknown"])
    income = st.selectbox("Income Bracket", ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +", "Unknown"])

with st.sidebar.expander("💳 Account Details", expanded=True):
    credit_limit = st.slider("Credit Limit ($)", 1000, 50000, 12500, step=500)
    total_revolving_bal = st.slider("Total Revolving Balance ($)", 0, 5000, 1500)
    avg_open_to_buy = credit_limit - total_revolving_bal
    avg_utilization_ratio = float(total_revolving_bal) / float(credit_limit) if credit_limit > 0 else 0.0

with st.sidebar.expander("🔄 Activity Metrics", expanded=True):
    months_on_book = st.number_input("Months on Book (Tenure)", value=36)
    total_relationship_count = st.slider("Total Products Owned", 1, 6, 4)
    months_inactive_12_mon = st.slider("Months Inactive (Last 12 months)", 0, 6, 1)
    contacts_count_12_mon = st.slider("Support Contacts (Last 12 months)", 0, 10, 2)
    total_trans_amt = st.number_input("Total Transaction Amount ($)", value=4500)
    total_trans_ct = st.number_input("Total Transaction Count", value=78)
    total_amt_chng_q4_q1 = st.number_input("Transaction Amount Change Ratio", value=0.75)
    total_ct_chng_q4_q1 = st.number_input("Transaction Count Change Ratio", value=0.70)

# --- MAIN DASHBOARD INTERFACE ---
st.markdown('<div class="main-title">Customer Retention Analytics Hub</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Enterprise predictive modeling engine designed for real-time portfolio risk analysis.</div>', unsafe_allow_html=True)

if model is not None:
    # 38 Features Vector Alignment Array Matrix
    input_vector = {
        "CLIENTNUM": 999999999, "Customer_Age": customer_age, "Dependent_count": 2,
        "Months_on_book": months_on_book, "Total_Relationship_Count": total_relationship_count,
        "Months_Inactive_12_mon": months_inactive_12_mon, "Contacts_Count_12_mon": contacts_count_12_mon,
        "Credit_Limit": credit_limit, "Total_Revolving_Bal": total_revolving_bal, "Avg_Open_To_Buy": avg_open_to_buy,
        "Total_Amt_Chng_Q4_Q1": total_amt_chng_q4_q1, "Total_Trans_Amt": total_trans_amt, "Total_Trans_Ct": total_trans_ct,
        "Total_Ct_Chng_Q4_Q1": total_ct_chng_q4_q1, "Avg_Utilization_Ratio": avg_utilization_ratio,
        "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1": 0.0001,
        "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2": 0.9999,
        "Gender_F": 1 if gender == "Female" else 0, "Gender_M": 1 if gender == "Male" else 0,
        "Education_Level_College": 1 if education == "College" else 0, "Education_Level_Doctorate": 1 if education == "Doctorate" else 0,
        "Education_Level_Graduate": 1 if education == "Graduate" else 0, "Education_Level_High School": 1 if education == "High School" else 0,
        "Education_Level_Post-Graduate": 1 if education == "Post-Graduate" else 0, "Education_Level_Uneducated": 1 if education == "Uneducated" else 0,
        "Education_Level_Unknown": 1 if education == "Unknown" else 0,
        "Marital_Status_Divorced": 1 if marital_status == "Divorced" else 0, "Marital_Status_Married": 1 if marital_status == "Married" else 0,
        "Marital_Status_Single": 1 if marital_status == "Single" else 0, "Marital_Status_Unknown": 1 if marital_status == "Unknown" else 0,
        "Income_Category_$120K +": 1 if income == "$120K +" else 0, "Income_Category_$40K - $60K": 1 if income == "$40K - $60K" else 0,
        "Income_Category_$60K - $80K": 1 if income == "$60K - $80K" else 0, "Income_Category_$80K - $120K": 1 if income == "$80K - $120K" else 0,
        "Income_Category_Less than $40K": 1 if income == "Less than $40K" else 0, "Income_Category_Unknown": 1 if income == "Unknown" else 0,
        "Card_Category_Blue": 1, "Card_Category_Gold": 0, "Card_Category_Platinum": 0, "Card_Category_Silver": 0
    }
    df_vector = pd.DataFrame([input_vector])

    # High-Fidelity Information KPIs
    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    kpi_col1.metric("Customer Segment", f"{gender}, {customer_age} Yrs")
    kpi_col2.metric("Total Line of Credit", f"${credit_limit:,.0f}")
    kpi_col3.metric("Utilization Density", f"{avg_utilization_ratio*100:.1f}%")
    kpi_col4.metric("Activity Pulse", f"{total_trans_ct} Trans")

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown('<div class="premium-card">', unsafe_allow_html=True)
        st.subheader("🎯 Risk Assessment Matrix")
        prediction = model.predict(df_vector)[0]
        probabilities = model.predict_proba(df_vector)[0]
        risk_score = probabilities[1] * 100

        # Polished Dark Gauge Chart Implementation
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            number={'suffix': "%", 'font': {'color': '#ffffff', 'size': 36}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': "#4b5563"},
                'bar': {'color': "#ef4444" if risk_score > 50 else "#10b981"},
                'bgcolor': "#1e293b",
                'steps': [
                    {'range': [0, 40], 'color': 'rgba(16, 185, 129, 0.05)'},
                    {'range': [40, 70], 'color': 'rgba(245, 158, 11, 0.05)'},
                    {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.05)'}
                ]
            }
        ))
        fig_gauge.update_layout(height=200, margin=dict(t=20, b=20), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "#94a3b8"})
        st.plotly_chart(fig_gauge, use_container_width=True)

        if prediction == 1:
            st.markdown('<div style="background-color:rgba(239,68,68,0.08); border-left:4px solid #ef4444; padding:14px; border-radius:8px; font-weight:600; color:#fca5a5;">🚨 CRITICAL STATUS: High Risk of Attrition. Immediate retention protocol recommended.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="background-color:rgba(16,185,129,0.08); border-left:4px solid #10b981; padding:14px; border-radius:8px; font-weight:600; color:#a7f3d0;">✅ STABLE STATUS: Low Attrition Risk. Standard maintenance active.</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="premium-card">', unsafe_allow_html=True)
        st.subheader("🕸  Behavioral Vector Space")
        
        categories = ['Tenure', 'Products Owned', 'Inactivity', 'Support Calls', 'Trans Scale']
        radar_values = [
            min(months_on_book/60.0, 1.0),
            total_relationship_count/6.0,
            months_inactive_12_mon/6.0,
            min(contacts_count_12_mon/5.0, 1.0),
            min(total_trans_ct/100.0, 1.0)
        ]
        
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=radar_values,
            theta=categories,
            fill='toself',
            name='User Metrics',
            line_color='#6366f1',
            fillcolor='rgba(99, 102, 241, 0.15)'
         ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, gridcolor="rgba(255,255,255,0.05)"),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.05)")
            ),
            showlegend=False, height=240, margin=dict(t=20, b=20), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "#94a3b8"}
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # What-If Simulator Sandbox
    st.markdown('<div class="premium-card">', unsafe_allow_html=True)
    st.subheader("🧪 Prescriptive Simulation Laboratory")
    col_ws1, col_ws2 = st.columns(2)
    
    with col_ws1:
        st.markdown("<p style='color:#38bdf8; font-weight:600; margin-bottom:5px;'>⚡ Optimization Scenario</p>", unsafe_allow_html=True)
        st.caption("Hypothetical adjustment: Increase transaction volume and eliminate desk inquiries.")
        v_opt = input_vector.copy()
        v_opt["Total_Trans_Ct"] += 25
        v_opt["Contacts_Count_12_mon"] = 0
        p_opt = model.predict_proba(pd.DataFrame([v_opt]))[0][1] * 100
        st.metric("Simulated Shift", f"{p_opt:.2f}%", f"{p_opt - risk_score:.2f}% Risk Shift")

    with col_ws2:
        st.markdown("<p style='color:#f87171; font-weight:600; margin-bottom:5px;'>⚠️ Degradation Stress Test</p>", unsafe_allow_html=True)
        st.caption("Hypothetical adjustment: Simulate account inactivity and sudden drop in usage.")
        v_str = input_vector.copy()
        v_str["Months_Inactive_12_mon"] = 4
        v_str["Total_Trans_Ct"] = max(5, total_trans_ct - 30)
        p_str = model.predict_proba(pd.DataFrame([v_str]))[0][1] * 100
        st.metric("Simulated Spike", f"{p_str:.2f}%", f"+{p_str - risk_score:.2f}% Risk Spike", delta_color="inverse")
    st.markdown('</div>', unsafe_allow_html=True)