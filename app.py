import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="IPL Match Predictor", page_icon="🏏", layout="wide")

# --- CUSTOM CSS FOR ATTRACTIVE UI ---
st.markdown("""
    <style>
    .main { background-color: #f4f6f9; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    .stButton>button {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white; border-radius: 8px; height: 55px; font-size: 20px;
        font-weight: bold; border: none; box-shadow: 0 4px 6px rgba(0,0,0,0.1); transition: 0.3s;
    }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 6px 12px rgba(0,0,0,0.2); color: #f1c40f; }
    h1 { text-align: center; color: #1e3c72; font-weight: 800; text-transform: uppercase; letter-spacing: 2px; margin-bottom: 0px; }
    .winner-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 20px; border-radius: 15px; text-align: center; color: white;
        font-size: 30px; font-weight: 900; box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin-top: 20px; margin-bottom: 20px; text-transform: uppercase; letter-spacing: 1px;
    }
    </style>
""", unsafe_allow_html=True)

# --- 1. DATA LOADING & MODEL TRAINING (CACHED) ---
@st.cache_resource(show_spinner=False)
def train_model():
    try:
        df = pd.read_csv('ipl.csv')
    except FileNotFoundError:
        st.error("⚠️ 'ipl.csv' not found. Please put it in the same folder as this script.")
        st.stop()

    features = ['team1', 'team2', 'city', 'toss_winner', 'toss_decision', 'winner']
    df = df[features].copy()
    df = df.dropna()

    team_replacements = {
        'Delhi Daredevils': 'Delhi Capitals', 'Deccan Chargers': 'Sunrisers Hyderabad',
        'Pune Warriors': 'Rising Pune Supergiant', 'Kings XI Punjab': 'Punjab Kings',
        'Gujarat Lions': 'Gujarat Titans'
    }
    df = df.replace(team_replacements)

    active_teams = [
        'Chennai Super Kings', 'Mumbai Indians', 'Royal Challengers Bangalore',
        'Kolkata Knight Riders', 'Sunrisers Hyderabad', 'Rajasthan Royals',
        'Delhi Capitals', 'Punjab Kings', 'Gujarat Titans', 'Lucknow Super Giants'
    ]

    df = df[(df['team1'].isin(active_teams)) & (df['team2'].isin(active_teams)) & 
            (df['toss_winner'].isin(active_teams)) & (df['winner'].isin(active_teams))]

    df_viz = df.copy()

    encoder = LabelEncoder()
    teams_combined = pd.concat([df['team1'], df['team2'], df['toss_winner'], df['winner']])
    encoder.fit(teams_combined)

    df['team1'] = encoder.transform(df['team1']).tolist()
    df['team2'] = encoder.transform(df['team2']).tolist()
    df['toss_winner'] = encoder.transform(df['toss_winner']).tolist()
    df['winner'] = encoder.transform(df['winner']).tolist()

    city_encoder = LabelEncoder()
    df['city'] = city_encoder.fit_transform(df['city']).tolist()

    toss_decision_encoder = LabelEncoder()
    df['toss_decision'] = toss_decision_encoder.fit_transform(df['toss_decision']).tolist()

    X = df.drop('winner', axis=1)
    y = df['winner']
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    return model, encoder, city_encoder, toss_decision_encoder, df_viz

with st.spinner("⚙️ Initializing  Engine... Please wait!"):
    model, encoder, city_encoder, toss_decision_encoder, df_viz = train_model()

available_teams = sorted(encoder.classes_.tolist())
available_cities = sorted(city_encoder.classes_.tolist())
available_toss_decisions = sorted(toss_decision_encoder.classes_.tolist())

# --- 2. HEADER SECTION ---
st.markdown("<h1>🏏  IPL Match Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #7f8c8d; font-size: 18px;'>Provide match details below to generate an AI-driven prediction</p>", unsafe_allow_html=True)
st.write("---")

# --- 3. DYNAMIC USER INPUT SECTION ---
with st.container():
    st.markdown("### 📝 Match Settings")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        team1 = st.selectbox("🏏 Select Team 1", options=available_teams, index=None, placeholder="Choose First Team...")
    with col2:
        teams_for_team2 = [t for t in available_teams if t != team1] if team1 else available_teams
        team2 = st.selectbox("🏏 Select Team 2", options=teams_for_team2, index=None, placeholder="Choose Opponent...")
    with col3:
        city = st.selectbox("🏟️ Select Venue (City)", options=available_cities, index=None, placeholder="Choose City...")

    st.write("") 

    col4, col5 = st.columns(2)
    with col4:
        toss_options = [team1, team2] if (team1 and team2) else []
        toss_winner = st.selectbox("🪙 Toss Winner", options=toss_options, index=None, placeholder="Who won the toss?" if toss_options else "Select teams first...")
    with col5:
        toss_decision = st.selectbox("🏏 Toss Decision", options=available_toss_decisions, index=None, placeholder="Bat or Field?")

st.write("---")

# --- 4. PREDICTION LOGIC ---
if st.button("🚀 PREDICT MATCH OUTCOME", use_container_width=True):
    
    if not all([team1, team2, city, toss_winner, toss_decision]):
        st.error("⚠️ Action Required: Please fill out ALL the empty fields before predicting!")
    else:
        st.balloons()
        
        t1_enc = encoder.transform([team1])[0]
        t2_enc = encoder.transform([team2])[0]
        city_enc = city_encoder.transform([city])[0]
        toss_w_enc = encoder.transform([toss_winner])[0]
        toss_d_enc = toss_decision_encoder.transform([toss_decision])[0]
        
        input_data = [[t1_enc, t2_enc, city_enc, toss_w_enc, toss_d_enc]]
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore") 
            prediction_enc = model.predict(input_data)[0]
            winner = encoder.inverse_transform([prediction_enc])[0]
            
            probabilities = model.predict_proba(input_data)[0]
            t1_raw_prob = probabilities[model.classes_.tolist().index(t1_enc)]
            t2_raw_prob = probabilities[model.classes_.tolist().index(t2_enc)]
            
            total_prob = t1_raw_prob + t2_raw_prob
            t1_prob = (t1_raw_prob / total_prob) * 100 if total_prob > 0 else 50
            t2_prob = (t2_raw_prob / total_prob) * 100 if total_prob > 0 else 50

        # --- 5. DISPLAY PREDICTION RESULTS ---
        st.markdown(f"<div class='winner-box'>🏆 Predicted Winner: {winner}</div>", unsafe_allow_html=True)
        st.markdown("#### 📊 AI Confidence (Win Probability)")
        
        # Changed layout to 2 columns so the Donut chart has plenty of room to be clear
        col_prob1, col_prob2 = st.columns([1.2, 1])
        
        with col_prob1:
            st.write("") # Spacing
            st.markdown(f"<h4 style='color:#3498db;'>{team1}</h4>", unsafe_allow_html=True)
            st.progress(int(t1_prob))
            st.write(f"**{t1_prob:.1f}%**")
            
            st.markdown(f"<h4 style='color:#e74c3c; margin-top:20px;'>{team2}</h4>", unsafe_allow_html=True)
            st.progress(int(t2_prob))
            st.write(f"**{t2_prob:.1f}%**")
            
        with col_prob2:
            # --- IMPROVED DONUT CHART ---
            fig_prob, ax_prob = plt.subplots(figsize=(5, 4))
            wedges, texts, autotexts = ax_prob.pie(
                [t1_prob, t2_prob], 
                autopct='%1.1f%%', 
                startangle=90, 
                colors=['#3498db', '#e74c3c'], 
                wedgeprops=dict(width=0.4, edgecolor='white', linewidth=3) # Thick white borders
            )
            # Make the percentage text bold and white for clarity
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontsize(14)
                autotext.set_fontweight('bold')
                
            ax_prob.legend(wedges, [team1, team2], title="Teams", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
            ax_prob.set_title("Probability Breakdown", fontweight='bold')
            ax_prob.axis('equal')
            fig_prob.patch.set_alpha(0)
            st.pyplot(fig_prob)
        
        st.divider()

        # --- 6. DYNAMIC HISTORICAL VISUALIZATIONS ---
        st.markdown(f"### 📈 Historical Analysis: {team1} vs {team2} at {city}")
        
        h2h_data = df_viz[((df_viz['team1'] == team1) & (df_viz['team2'] == team2)) | 
                          ((df_viz['team1'] == team2) & (df_viz['team2'] == team1))]
        venue_data = df_viz[(df_viz['city'] == city) & (df_viz['winner'].isin([team1, team2]))]

        fig_col1, fig_col2, fig_col3 = st.columns(3)

        with fig_col1:
            fig1, ax1 = plt.subplots(figsize=(5, 5))
            if not h2h_data.empty:
                sns.countplot(x='winner', data=h2h_data, palette='coolwarm', hue='winner', ax=ax1, legend=False)
                ax1.set_title('Overall H2H Wins', fontweight='bold')
                ax1.set_ylabel('Matches Won')
                ax1.set_xlabel('')
                ax1.tick_params(axis='x', rotation=15) # Tilt long names
            else:
                ax1.text(0.5, 0.5, 'No Matches Found', ha='center', va='center', color='gray')
                ax1.axis('off')
                ax1.set_title('Overall H2H Wins', fontweight='bold')
            st.pyplot(fig1)

        with fig_col2:
            fig2, ax2 = plt.subplots(figsize=(5, 5))
            if not venue_data.empty:
                sns.countplot(x='winner', data=venue_data, palette='viridis', hue='winner', ax=ax2, legend=False)
                ax2.set_title(f'Wins at {city}', fontweight='bold')
                ax2.set_ylabel('Matches Won')
                ax2.set_xlabel('')
                ax2.tick_params(axis='x', rotation=15)
            else:
                ax2.text(0.5, 0.5, 'Neither Team has won here', ha='center', va='center', color='gray')
                ax2.axis('off')
                ax2.set_title(f'Wins at {city}', fontweight='bold')
            st.pyplot(fig2)

        with fig_col3:
            # --- IMPROVED PIE CHART ---
            fig3, ax3 = plt.subplots(figsize=(5, 5))
            if not h2h_data.empty:
                toss_counts = h2h_data['toss_decision'].value_counts()
                
                # Flat colors, thick white borders, bold text
                wedges, texts, autotexts = ax3.pie(
                    toss_counts, 
                    labels=toss_counts.index.str.upper(), 
                    autopct='%1.1f%%', 
                    startangle=140, 
                    colors=['#f39c12', '#2ecc71'], 
                    wedgeprops={'edgecolor': 'white', 'linewidth': 3}
                )
                for autotext in autotexts:
                    autotext.set_fontsize(14)
                    autotext.set_fontweight('bold')
                    autotext.set_color('white')
                for text in texts:
                    text.set_fontsize(12)
                    text.set_fontweight('bold')
                    
                ax3.set_title('Toss Decisions (H2H)', fontweight='bold', pad=20)
            else:
                ax3.text(0.5, 0.5, 'No Toss Data Available', ha='center', va='center', color='gray')
                ax3.axis('off')
                ax3.set_title('Toss Decisions (H2H)', fontweight='bold')
            st.pyplot(fig3)