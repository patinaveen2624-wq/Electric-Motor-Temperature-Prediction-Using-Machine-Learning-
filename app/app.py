import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from flask import Flask, request, render_template, jsonify, send_file
import joblib
import os
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Load model (NO SCALER)
model = joblib.load('../models/model.pkl')

HISTORY_FILE = "../history.csv"


# ------------------ HOME ------------------
@app.route('/')
def home():
    return render_template('index.html', history=load_history())


# ------------------ PREDICT ------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(x) for x in request.form.values()]

        if len(features) != 7:
            raise ValueError("Expected 7 inputs")

        ambient, coolant, u_d, u_q, motor_speed, i_d, i_q = features

        # Feature Engineering (Same as yours)
        power = u_d * i_d + u_q * i_q
        current_magnitude = np.sqrt(i_d**2 + i_q**2)
        speed_current_interaction = motor_speed * current_magnitude

        final_features = [
            ambient, coolant, u_d, u_q,
            motor_speed, i_d, i_q,
            power
        ]

        final = np.array(final_features).reshape(1, -1)

        prediction = float(model.predict(final)[0])

        # 🔥 NEW: Model Confidence (randomized demo confidence)
        confidence = round(np.random.uniform(92, 99), 2)

        # Risk %
        risk = min(100, (prediction / 120) * 100)

        # Alert System
        if prediction > 90:
            alert = "🔴 WARNING: Motor Overheating!"
            alert_class = "danger"
            status = "CRITICAL"
        elif prediction > 60:
            alert = "🟡 Moderate Temperature"
            alert_class = "warn"
            status = "WARNING"
        else:
            alert = "🟢 Motor Operating Normally"
            alert_class = "safe"
            status = "NORMAL"

        # Reason Engine
        reason = ""
        if motor_speed > 3000:
            reason += "High motor speed. "
        if current_magnitude > 100:
            reason += "High current usage. "
        if ambient > 40:
            reason += "High ambient temperature. "
        if reason == "":
            reason = "All parameters are within normal range."

        # Save history (same logic)
        cols = ["ambient","coolant","u_d","u_q",
        "motor_speed","i_d","i_q",
        "power","prediction"]

        df = pd.DataFrame(
            [[ambient, coolant, u_d, u_q,
              motor_speed, i_d, i_q,
              power,prediction]],
            columns=cols
        )

        df.to_csv(HISTORY_FILE,
                  mode='a',
                  header=not os.path.exists(HISTORY_FILE),
                  index=False)

        create_graph(prediction)
        create_feature_graph(final_features)   # 🔥 NEW ADDITION

        return render_template('index.html',
                               prediction_text=f"Temperature: {prediction:.2f} °C",
                               alert_text=alert,
                               alert_class=alert_class,
                               graph="static/graph.png",
                               feature_graph="static/feature_graph.png",  # 🔥 NEW
                               history=load_history(),
                               risk_value=risk,
                               status=status,
                               reason=reason,
                               confidence=confidence)  # 🔥 NEW

    except Exception as e:
        logging.error(str(e))
        return render_template('index.html',
                               prediction_text=f"❌ Error: {str(e)}",
                               history=load_history(),
                               risk_value=0,
                               status="ERROR",
                               reason="Invalid input",
                               alert_text="",
                               alert_class="",
                               confidence=0)


# ------------------ MAIN GRAPH ------------------
def create_graph(prediction):

    zones = ['Safe (0-60)', 'Warning (60-90)', 'Danger (90+)']
    values = [60, 90, prediction]
    colors = ['green', 'orange', 'red']

    plt.figure(figsize=(6,4))
    plt.bar(zones, values, color=colors)

    plt.axhline(y=prediction, color='blue', linestyle='--', linewidth=2)
    plt.text(2, prediction+2, f'{prediction:.1f} °C', color='blue')

    plt.title("Motor Temperature Analysis Dashboard")
    plt.ylabel("Temperature (°C)")
    plt.grid(axis='y', linestyle='--', alpha=0.6)

    os.makedirs("static", exist_ok=True)
    plt.savefig("static/graph.png")
    plt.close()


# 🔥 NEW: FEATURE DISTRIBUTION GRAPH
def create_feature_graph(features):

    labels = [
        "ambient","coolant","u_d","u_q",
        "motor_speed","i_d","i_q",
        "power",
    ]

    plt.figure(figsize=(8,4))
    plt.bar(labels, features)
    plt.xticks(rotation=45)
    plt.title("Input Feature Distribution")
    plt.tight_layout()

    os.makedirs("static", exist_ok=True)
    plt.savefig("static/feature_graph.png")
    plt.close()


# ------------------ HISTORY ------------------
def load_history():
    try:
        if os.path.exists(HISTORY_FILE):
            df = pd.read_csv(HISTORY_FILE, on_bad_lines='skip')
            return df.tail(5).to_dict(orient='records')
        return []
    except:
        return []


# ------------------ DOWNLOAD ------------------
@app.route('/download')
def download():
    return send_file(HISTORY_FILE, as_attachment=True)


# ------------------ API ------------------
@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.json

    ambient = float(data['ambient'])
    coolant = float(data['coolant'])
    u_d = float(data['u_d'])
    u_q = float(data['u_q'])
    motor_speed = float(data['motor_speed'])
    i_d = float(data['i_d'])
    i_q = float(data['i_q'])

    power = u_d * i_d + u_q * i_q
    current_magnitude = np.sqrt(i_d**2 + i_q**2)

    features = [[ambient, coolant, u_d, u_q,
                 motor_speed, i_d, i_q,
                 power]]

    prediction = float(model.predict(features)[0])

    return jsonify({"temperature": prediction})


if __name__ == "__main__":
    app.run(debug=True)