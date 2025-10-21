from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
import sqlite3
import datetime
import os

app = Flask(__name__)
CORS(app)

MODEL_PATH = "covercrop_model.pkl"
ENCODER_PATH = "main_crop_encoder.pkl"
DB_PATH = "records.db"

# Load model and encoder
if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    print("✅ Model and encoder loaded successfully!")
else:
    model = None
    encoder = None
    print("❌ Model or encoder not found!")


# ---------------------------
# ROUTES FOR HTML PAGES
# ---------------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict')
def predict_page():
    return render_template('predict.html')

@app.route('/recent')
def recent_page():
    return render_template('recent.html')


# ---------------------------
# API: Predict Cover Crop
# ---------------------------
@app.route("/api/predict", methods=["POST"])
def predict():
    if model is None or encoder is None:
        return jsonify({"error": "Model or encoder not loaded"}), 500

    try:
        data = request.get_json()

        soil_ph = float(data.get("soil_ph", 0))
        rainfall = float(data.get("rainfall", 0))
        temperature = float(data.get("temperature", 0))
        area = float(data.get("area", 0))
        main_crop = data.get("main_crop", "").strip()

        if not main_crop:
            return jsonify({"error": "Main crop is required"}), 400
        if main_crop not in encoder.classes_:
            return jsonify({"error": f"Unknown main crop: {main_crop}"}), 400

        main_crop_encoded = encoder.transform([main_crop])[0]
        input_features = [[soil_ph, rainfall, temperature, area, main_crop_encoded]]

        predicted_crop = model.predict(input_features)[0]
        probabilities = model.predict_proba(input_features)[0]

        prob_dict = {c: round(p, 3) for c, p in zip(model.classes_, probabilities)}
        prob_dict = dict(sorted(prob_dict.items(), key=lambda x: x[1], reverse=True))

        save_record(soil_ph, rainfall, temperature, area, main_crop, predicted_crop)

        return jsonify({
            "cover_crop": predicted_crop,
            "probabilities": prob_dict,
            "timestamp": datetime.datetime.now().isoformat()
        }), 200

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return jsonify({"error": str(e)}), 500


# ---------------------------
# API: Recent Records
# ---------------------------
@app.route("/api/records", methods=["GET"])
def get_records():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                soil_ph REAL,
                rainfall REAL,
                temperature REAL,
                area REAL,
                main_crop TEXT,
                cover_crop TEXT,
                created_at TEXT
            )
        """)
        cursor.execute("SELECT * FROM records ORDER BY id DESC LIMIT 50")
        rows = cursor.fetchall()
        conn.close()

        records = [
            {
                "id": r[0],
                "soil_ph": r[1],
                "rainfall": r[2],
                "temperature": r[3],
                "area": r[4],
                "main_crop": r[5],
                "cover_crop": r[6],
                "created_at": r[7]
            } for r in rows
        ]

        return jsonify({"records": records}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------
# Helper: Save prediction record
# ---------------------------
def save_record(soil_ph, rainfall, temperature, area, main_crop, cover_crop):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            soil_ph REAL,
            rainfall REAL,
            temperature REAL,
            area REAL,
            main_crop TEXT,
            cover_crop TEXT,
            created_at TEXT
        )
    """)
    cursor.execute("""
        INSERT INTO records (soil_ph, rainfall, temperature, area, main_crop, cover_crop, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (soil_ph, rainfall, temperature, area, main_crop, cover_crop, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()


# ---------------------------
# Run App
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)
