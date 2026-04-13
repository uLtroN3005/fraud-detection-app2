from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# -------- Train ML Model -------- #
data = {
    "amount": [100, 200, 5000, 50, 30000, 120, 7000, 80],
    "location_change": [0, 0, 1, 0, 1, 0, 1, 0],
    "transactions_last_min": [1, 2, 5, 1, 10, 1, 6, 1],
    "fraud": [0, 0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)
X = df.drop("fraud", axis=1)
y = df["fraud"]

model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X, y)

# -------- Rule Engine -------- #
def rule_engine(t):
    if t["amount"] > 20000:
        return "HIGH"
    if t["transactions_last_min"] > 5 or t["location_change"] == 1:
        return "MEDIUM"
    return "LOW"

# -------- ML Risk -------- #
def ml_score(t):
    input_df = pd.DataFrame([t])
    return model.predict_proba(input_df)[0][1]

# -------- Decision Engine -------- #
def decide(t):
    rule = rule_engine(t)
    ml = ml_score(t)

    if rule == "HIGH" or ml > 0.8:
        return "🚫 BLOCKED (High Risk)"
    elif rule == "MEDIUM" or ml > 0.5:
        return "⚠️ VERIFY (Suspicious Activity)"
    else:
        return "✅ APPROVED (Safe)"

# -------- Routes -------- #
@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        try:
            t = {
                "amount": float(request.form["amount"]),
                "location_change": int(request.form["location"]),
                "transactions_last_min": int(request.form["freq"])
            }
            result = decide(t)
        except:
            result = "❌ Invalid input. Try again."

    return render_template("index.html", result=result)
