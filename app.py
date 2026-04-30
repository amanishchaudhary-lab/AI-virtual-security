import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, redirect, url_for, flash

app = Flask(__name__)
app.secret_key = "border_ai_secret"

# Paths
MODEL_PATH = "model/border_model.pkl"
DATASET_PATH = "dataset.csv"
LOGS_PATH = "logs.csv"
CHART_DIR = "static/charts"

os.makedirs(CHART_DIR, exist_ok=True)

# Load model
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Feature names
FEATURE_COLUMNS = [
    "movement_score",
    "person_count",
    "vehicle_count",
    "night_activity",
    "zone_id",
    "temperature",
    "signal_loss",
    "alert_level"
]

# -------------------------------
# Utility Functions
# -------------------------------

def calculate_risk_score(data):
    risk = (
        data["movement_score"] * 0.30 +
        data["person_count"] * 8 +
        data["vehicle_count"] * 10 +
        data["night_activity"] * 15 +
        data["signal_loss"] * 0.8 +
        data["alert_level"] * 10
    )
    return round(min(risk, 100), 2)

def get_status(prediction, risk_score):
    if prediction == 1 and risk_score >= 80:
        return "CRITICAL"
    elif prediction == 1 and risk_score >= 60:
        return "HIGH ALERT"
    elif prediction == 1:
        return "SUSPICIOUS"
    else:
        return "NORMAL"

def ensure_logs_file():
    if not os.path.exists(LOGS_PATH):
        df = pd.DataFrame(columns=[
            "timestamp", "zone_id", "movement_score", "person_count",
            "vehicle_count", "night_activity", "temperature",
            "signal_loss", "alert_level", "prediction",
            "risk_score", "status"
        ])
        df.to_csv(LOGS_PATH, index=False)

def load_logs():
    ensure_logs_file()
    return pd.read_csv(LOGS_PATH)

def save_log(record):
    ensure_logs_file()
    df = pd.read_csv(LOGS_PATH)
    df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    df.to_csv(LOGS_PATH, index=False)

def generate_charts():
    df = load_logs()

    # Clear old charts if no data
    if df.empty:
        for chart in ["activity_chart.png", "zone_chart.png", "threat_chart.png"]:
            path = os.path.join(CHART_DIR, chart)
            if os.path.exists(path):
                os.remove(path)
        return

    # Chart 1: Activity by Time
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date
    activity_counts = df.groupby("date").size()

    plt.figure(figsize=(8, 4))
    activity_counts.plot(kind="line", marker="o")
    plt.title("Daily Border Activity")
    plt.xlabel("Date")
    plt.ylabel("Records")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "activity_chart.png"))
    plt.close()

    # Chart 2: Zone Wise Alerts
    zone_counts = df.groupby("zone_id").size()

    plt.figure(figsize=(8, 4))
    zone_counts.plot(kind="bar")
    plt.title("Zone Wise Surveillance Records")
    plt.xlabel("Zone ID")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "zone_chart.png"))
    plt.close()

    # Chart 3: Threat Status Distribution
    threat_counts = df["status"].value_counts()

    plt.figure(figsize=(8, 4))
    threat_counts.plot(kind="bar")
    plt.title("Threat Status Distribution")
    plt.xlabel("Status")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "threat_chart.png"))
    plt.close()

# -------------------------------
# Routes
# -------------------------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    df = load_logs()

    total_records = len(df)
    suspicious = len(df[df["prediction"] == 1]) if not df.empty else 0
    normal = len(df[df["prediction"] == 0]) if not df.empty else 0
    critical = len(df[df["status"] == "CRITICAL"]) if not df.empty else 0

    latest_records = df.tail(10).iloc[::-1].to_dict(orient="records") if not df.empty else []

    generate_charts()

    return render_template(
        "dashboard.html",
        total_records=total_records,
        suspicious=suspicious,
        normal=normal,
        critical=critical,
        latest_records=latest_records
    )

@app.route("/add-record", methods=["GET", "POST"])
def add_record():
    if request.method == "POST":
        try:
            data = {
                "movement_score": float(request.form["movement_score"]),
                "person_count": int(request.form["person_count"]),
                "vehicle_count": int(request.form["vehicle_count"]),
                "night_activity": int(request.form["night_activity"]),
                "zone_id": int(request.form["zone_id"]),
                "temperature": float(request.form["temperature"]),
                "signal_loss": float(request.form["signal_loss"]),
                "alert_level": int(request.form["alert_level"])
            }

            input_df = pd.DataFrame([data])
            prediction = int(model.predict(input_df)[0])
            risk_score = calculate_risk_score(data)
            status = get_status(prediction, risk_score)

            record = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **data,
                "prediction": prediction,
                "risk_score": risk_score,
                "status": status
            }

            save_log(record)
            flash(f"Record Added Successfully! Status: {status}", "success")
            return redirect(url_for("records"))

        except Exception as e:
            flash(f"Error: {str(e)}", "danger")

    return render_template("add_record.html")

@app.route("/records")
def records():
    df = load_logs()
    records = df.iloc[::-1].to_dict(orient="records") if not df.empty else []
    return render_template("records.html", records=records)

@app.route("/analytics")
def analytics():
    generate_charts()
    df = load_logs()

    zone_summary = []
    if not df.empty:
        summary = df.groupby("zone_id").agg({
            "risk_score": "mean",
            "prediction": "sum"
        }).reset_index()

        summary.columns = ["zone_id", "avg_risk_score", "suspicious_count"]
        zone_summary = summary.to_dict(orient="records")

    return render_template("analytics.html", zone_summary=zone_summary)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None

    if request.method == "POST":
        try:
            data = {
                "movement_score": float(request.form["movement_score"]),
                "person_count": int(request.form["person_count"]),
                "vehicle_count": int(request.form["vehicle_count"]),
                "night_activity": int(request.form["night_activity"]),
                "zone_id": int(request.form["zone_id"]),
                "temperature": float(request.form["temperature"]),
                "signal_loss": float(request.form["signal_loss"]),
                "alert_level": int(request.form["alert_level"])
            }

            input_df = pd.DataFrame([data])
            prediction = int(model.predict(input_df)[0])
            risk_score = calculate_risk_score(data)
            status = get_status(prediction, risk_score)

            result = {
                "prediction": "Suspicious" if prediction == 1 else "Normal",
                "risk_score": risk_score,
                "status": status
            }

        except Exception as e:
            flash(f"Prediction Error: {str(e)}", "danger")

    return render_template("predict.html", result=result)

if __name__ == "__main__":
    ensure_logs_file()
    app.run(debug=True)
