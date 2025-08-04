from flask import Flask, request, jsonify
import cv2
import numpy as np
import pandas as pd
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# تحميل بيانات الأصناف
df_ref = pd.read_csv("rice_reference.csv")

def classify_grain(length, width):
    for _, row in df_ref.iterrows():
        if row['length_min'] <= length <= row['length_max'] and row['width_min'] <= width <= row['width_max']:
            return row['variety']
    return "Unknown"

@app.route("/analyze", methods=["POST"])
def analyze_image():
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files['image']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    _, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    results = []
    for c in contours:
        if cv2.contourArea(c) < 20:
            continue
        rect = cv2.minAreaRect(c)
        length = max(rect[1]) / 10
        width = min(rect[1]) / 10
        variety = classify_grain(length, width)
        results.append(variety)

    total = len(results)
    breakdown = pd.Series(results).value_counts().to_dict()

    if total == 0:
        return jsonify({"total": 0})

    percentages = {k: round(v / total * 100, 2) for k, v in breakdown.items()}
    majority = max(breakdown, key=breakdown.get)
    mixture = "Yes" if len(breakdown) > 1 else "No"

    return jsonify({
        "total_grains": total,
        "breakdown": breakdown,
        "percentages": percentages,
        "majority": majority,
        "mixture": mixture
    })

@app.route("/")
def home():
    return "Rice Analyzer Backend is running ✅"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
