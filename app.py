from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import zipfile
import os

app = Flask(__name__)

# === 1️⃣ Unzip your fine-tuned BERT model if not already unzipped ===
MODEL_DIR = "bert_model_finetuned"
ZIP_PATH = "bert_model_finetuned.zip"

if not os.path.exists(MODEL_DIR):
    print("📦 Extracting model files...")
ZIP_PATH = "bert_model_finetuned.zip"

if os.path.exists(ZIP_PATH):
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall("model")
else:
    print("⚠️ Model file not found, skipping load for now.")
)

# === 2️⃣ Load tokenizer and model ===
print("🚀 Loading BERT model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
print("✅ Model loaded successfully.")

# === 3️⃣ Routes ===

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "✅ SiteBlocker AI API running!"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        text = data.get("text", "")

        if not text.strip():
            return jsonify({"error": "No text provided"}), 400

        # Tokenize and predict
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        predicted_label = torch.argmax(outputs.logits, dim=1).item()

        prediction = "Ethical ✅" if predicted_label == 1 else "Unethical 🚫"
        return jsonify({"text": text, "prediction": prediction})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# === 4️⃣ Run locally (Render uses gunicorn to start this) ===
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

