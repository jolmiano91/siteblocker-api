from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import zipfile
import os

app = Flask(__name__)

# === 1️⃣ Unzip your fine-tuned BERT model if not already unzipped ===
MODEL_DIR = "model"
ZIP_PATH = "bert_model_finetuned.zip"

if os.path.exists(ZIP_PATH):
    print("📦 Extracting model zip...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(MODEL_DIR)
    print("✅ Model extracted successfully.")
else:
    print("⚠️ Model zip not found. Make sure to upload it in Render after deployment.")

# === 2️⃣ Load tokenizer and model ===
try:
    print("🚀 Loading BERT model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    tokenizer, model, device = None, None, "cpu"

# === 3️⃣ Routes ===
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "✅ SiteBlocker AI API is running!"})

@app.route("/predict", methods=["POST"])
def predict():
    if model is None or tokenizer is None:
        return jsonify({"error": "Model not loaded yet on server."}), 500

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

# === 4️⃣ Run locally (Render uses gunicorn) ===
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
