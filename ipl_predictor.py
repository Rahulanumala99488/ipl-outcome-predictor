import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import warnings

## 1. Load the Dataset
try:
    df = pd.read_csv('ipl.csv')
    print("Dataset loaded successfully! Training Model...\n")
except FileNotFoundError:
    print("Error: 'ipl.csv' not found. Make sure it's in the same folder.")
    exit()


## 2. Data Cleaning & Preprocessing

features = ['team1', 'team2', 'city', 'toss_winner', 'toss_decision', 'winner']
df = df[features].copy()
df = df.dropna()

team_replacements = {
    'Delhi Daredevils': 'Delhi Capitals',
    'Deccan Chargers': 'Sunrisers Hyderabad',
    'Pune Warriors': 'Rising Pune Supergiant',
    'Kings XI Punjab': 'Punjab Kings',
    'Gujarat Lions': 'Gujarat Titans'
}
df = df.replace(team_replacements)

active_teams = [
    'Chennai Super Kings', 'Mumbai Indians', 'Royal Challengers Bangalore',
    'Kolkata Knight Riders', 'Sunrisers Hyderabad', 'Rajasthan Royals',
    'Delhi Capitals', 'Punjab Kings', 'Gujarat Titans', 'Lucknow Super Giants'
]

df = df[(df['team1'].isin(active_teams)) & 
        (df['team2'].isin(active_teams)) & 
        (df['toss_winner'].isin(active_teams)) & 
        (df['winner'].isin(active_teams))]

# Save a copy of the clean text data for our custom graphs later
df_viz = df.copy()


## 3. Encoding Categorical Data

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


## 4. Machine Learning Model Training

X = df.drop('winner', axis=1)
y = df['winner']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


## 5. Functions for Prediction & Custom Graphs

def predict_match_with_probability(team1, team2, city, toss_winner, toss_decision):
    try:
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

        print("\n" + "="*50)
        print(f"🏟️ Match: {team1} vs {team2} at {city}")
        print(f"🪙 Toss: {toss_winner} decided to {toss_decision}")
        print("-" * 50)
        print(f"🏆 Predicted Winner: {winner.upper()}")
        print(f"📊 Head-to-Head Win Probability:")
        print(f"   🟢 {team1}: {t1_prob:.1f}%")
        print(f"   🔴 {team2}: {t2_prob:.1f}%")
        print("="*50 + "\n")
        
    except ValueError as e:
        print("\nError: Spelling mismatch. Make sure inputs are correct.")

def show_custom_visualizations(data, team1, team2, city):
    print("\nGenerating Input-Based Visualizations... Close each graph window to continue!")

    # Filter data for only matches played between Team 1 and Team 2
    h2h_data = data[((data['team1'] == team1) & (data['team2'] == team2)) | 
                    ((data['team1'] == team2) & (data['team2'] == team1))]

    # Filter data for matches won by either team at the specific venue
    venue_data = data[(data['city'] == city) & (data['winner'].isin([team1, team2]))]

    # Graph 1: Head-to-Head Overall Wins
    plt.figure(figsize=(7, 5))
    if not h2h_data.empty:
        sns.countplot(x='winner', data=h2h_data, palette='coolwarm', hue='winner', legend=False)
        plt.title(f'Overall Head-to-Head Wins: {team1} vs {team2}')
        plt.xlabel('Winner')
        plt.ylabel('Matches Won')
    else:
        plt.text(0.5, 0.5, 'No Historical Matches Found Between These Teams', ha='center', va='center', fontsize=12)
        plt.title(f'Overall Head-to-Head Wins: {team1} vs {team2}')
    plt.tight_layout()
    plt.show(block=True)

    # Graph 2: Wins at the Selected Venue
    plt.figure(figsize=(7, 5))
    if not venue_data.empty:
        sns.countplot(x='winner', data=venue_data, palette='Set2', hue='winner', legend=False)
        plt.title(f'Total Wins for Both Teams at Venue: {city}')
        plt.xlabel('Team')
        plt.ylabel('Matches Won (Against Any Opponent)')
    else:
        plt.text(0.5, 0.5, f'Neither Team Has Recorded a Win at {city}', ha='center', va='center', fontsize=12)
        plt.title(f'Total Wins at Venue: {city}')
    plt.tight_layout()
    plt.show(block=True)

    # Graph 3: Toss Decisions when playing each other
    if not h2h_data.empty:
        plt.figure(figsize=(7, 5))
        sns.countplot(x='toss_decision', data=h2h_data, palette='Pastel1', hue='toss_decision', legend=False)
        plt.title(f'Toss Decisions in H2H Matches ({team1} vs {team2})')
        plt.xlabel('Toss Decision')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show(block=True)


# 6. DYNAMIC TERMINAL INPUT SYSTEM

def get_user_choice(prompt, options, columns=1):
    print(f"\n--- {prompt} ---")
    if columns == 2:
        for i in range(0, len(options), 2):
            col1 = f"{i+1}. {options[i]}"
            if i + 1 < len(options):
                col2 = f"{i+2}. {options[i+1]}"
                print(f"{col1:<35} {col2}")
            else:
                print(f"{col1}")
    else:
        for i, option in enumerate(options, 1):
            print(f"{i}. {option}")
    
    while True:
        try:
            choice = int(input(f"Enter the number of your choice (1-{len(options)}): "))
            if 1 <= choice <= len(options):
                return options[choice - 1]
            else:
                print(f"⚠️ Please enter a number between 1 and {len(options)}.")
        except ValueError:
            print("⚠️ Invalid input! Please enter a valid number.")

def get_dynamic_city(available_cities):
    print("\n--- Select Venue (City) ---")
    cities_lower = {city.lower(): city for city in available_cities}
    
    while True:
        user_input = input("Enter City Name (or type 'list' to see options): ").strip()
        
        if user_input.lower() == 'list':
            print("\nAvailable Cities:")
            for i in range(0, len(available_cities), 4):
                row = available_cities[i:i+4]
                print(" | ".join([f"{c:<14}" for c in row]))
            print()
            continue
            
        if user_input.lower() in cities_lower:
            return cities_lower[user_input.lower()]
        else:
            print(f"⚠️ City '{user_input}' not found. Check spelling or type 'list'.")

# Extract exact names from encoders
available_teams = sorted(encoder.classes_.tolist())
available_cities = sorted(city_encoder.classes_.tolist())
available_toss_decisions = sorted(toss_decision_encoder.classes_.tolist())

# Main Dynamic Loop
while True:
    print("\n" + "*"*50)
    print("   🏏 IPL DYNAMIC PREDICTOR MENU 🏏")
    print("*"*50)

    selected_team1 = get_user_choice("Select Team 1", available_teams, columns=2)
    
    teams_for_team2 = [t for t in available_teams if t != selected_team1]
    selected_team2 = get_user_choice("Select Team 2", teams_for_team2, columns=2)

    selected_city = get_dynamic_city(available_cities)
    
    selected_toss_winner = get_user_choice("Select Toss Winner", [selected_team1, selected_team2])
    selected_toss_decision = get_user_choice("Select Toss Decision", available_toss_decisions)

    # --- Run Prediction ---
    predict_match_with_probability(
        team1=selected_team1, 
        team2=selected_team2, 
        city=selected_city, 
        toss_winner=selected_toss_winner, 
        toss_decision=selected_toss_decision
    )

    # --- SHOW CUSTOMIZED GRAPHS ---
    show_graphs = input("📊 Do you want to see historical Head-to-Head graphs for this matchup? (y/n): ").strip().lower()
    if show_graphs == 'y':
        show_custom_visualizations(df_viz, selected_team1, selected_team2, selected_city)

    # --- Predict another match? ---
    again = input("\nDo you want to predict another match? (y/n): ").strip().lower()
    if again != 'y':
        print("\nExiting Predictor. Have a great day! 🏏\n")
        break






    