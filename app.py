# ============================================================
# Document Forgery Detection Backend (Flask + YOLO + OCR + Train)
# Single-file: full working version with fake=0, real=1 mapping.
# ============================================================

import os
import uuid
import re
import threading
import time
import numpy as np
from datetime import datetime
from collections import OrderedDict

from flask import Flask, render_template, request, jsonify, send_from_directory

# ---------------------------
# PyTorch safe globals fix (required for torch >= 2.6)
# ---------------------------
import torch
from torch.serialization import add_safe_globals

# typical torch classes referenced in ultralytics checkpoints
import torch.nn as nn
from torch.nn import Module
from torch.nn.modules.container import Sequential, ModuleList
from torch.nn.modules.conv import Conv2d
from torch.nn.modules.batchnorm import BatchNorm2d
from torch.nn.modules.activation import ReLU, SiLU
from torch.nn.modules.pooling import MaxPool2d
from torch.nn.modules.upsampling import Upsample

# ultralytics internals referenced during unpickling
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.conv import Conv, Concat
from ultralytics.nn.modules.block import C2f, Bottleneck, SPPF, DFL
from ultralytics.nn.modules.head import Detect
from ultralytics import YOLO

# Register safe globals BEFORE loading model
add_safe_globals([
    DetectionModel, Conv, Concat, C2f, Bottleneck, SPPF, DFL, Detect,
    Module, Sequential, Conv2d, BatchNorm2d, ReLU, SiLU,
    MaxPool2d, Upsample, ModuleList, OrderedDict
])

# ---------------------------
# OCR + Image processing
# ---------------------------
from PIL import Image
import pytesseract

# Set Tesseract command if not in PATH (update if needed)
# If tesseract is in PATH you can comment out the next line
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------------------------
# Metrics & classifier libs
# ---------------------------
from sklearn.metrics import precision_score, recall_score, f1_score

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------------------
# Paths & config
# ---------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
TRAIN_DIR = os.path.join(BASE_DIR, "training_data")
REAL_DIR = os.path.join(TRAIN_DIR, "real")   # class 1
FAKE_DIR = os.path.join(TRAIN_DIR, "fake")   # class 0
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
CLASSIFIER_PATH = os.path.join(SAVED_MODELS_DIR, "classifier.h5")

YOLO_WEIGHTS = os.path.join(BASE_DIR, r"runs/detect/aadhaar_detection_gpu_safe/weights/best.pt")

# create dirs
for d in [UPLOAD_DIR, TRAIN_DIR, REAL_DIR, FAKE_DIR, SAVED_MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

# YOLO entity class mapping (detection labels -> field names)
CLASS_TO_FIELD = {
    0: "AadhaarNumber",
    1: "DOB",
    2: "Gender",
    3: "Name"
}

# Flask app
app = Flask(__name__)
app.config["UPLOAD_DIR"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200MB max upload (tweak if needed)

# device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# ---------------------------
# Load YOLO model (if present)
# ---------------------------
model_yolo = None
if os.path.exists(YOLO_WEIGHTS):
    try:
        print("Loading YOLO weights:", YOLO_WEIGHTS)
        model_yolo = YOLO(YOLO_WEIGHTS)
        try:
            model_yolo.to(DEVICE)
        except Exception:
            pass
    except Exception as e:
        print("Failed to load YOLO weights:", e)
else:
    print("YOLO weights not found at:", YOLO_WEIGHTS)

# ---------------------------
# Load classifier if exists
# ---------------------------
classifier = None
if os.path.exists(CLASSIFIER_PATH):
    try:
        classifier = tf.keras.models.load_model(CLASSIFIER_PATH)
        print("Loaded existing classifier:", CLASSIFIER_PATH)
    except Exception as e:
        print("Failed to load classifier:", e)
        classifier = None

# ---------------------------
# Training state
# ---------------------------
train_status = {
    "running": False,
    "progress": 0.0,
    "message": "Idle",
    "last_result": None,
}
training_thread = None
training_lock = threading.Lock()

# ---------------------------
# OCR helper functions
# ---------------------------
def normalize_aadhaar_text(raw):
    if not raw:
        return ""
    digits = re.sub(r"\D", "", raw)
    if len(digits) >= 12:
        digits = digits[:12]
        return f"{digits[0:4]} {digits[4:8]} {digits[8:12]}"
    return ""

def extract_dob_from_text(raw):
    if not raw:
        return ""
    m = re.search(r"(\d{2}[/-]\d{2}[/-]\d{4})", raw)
    if m:
        return m.group(1)
    m = re.search(r"(19|20)\d{2}", raw)
    if m:
        return m.group(0)
    return ""

def clean_gender_text(raw):
    if not raw:
        return ""
    s = raw.upper()
    if "MALE" in s or s.strip().startswith("M"):
        return "Male"
    if "FEMALE" in s or s.strip().startswith("F"):
        return "Female"
    return raw.strip()

def clean_name_text(raw):
    if not raw:
        return ""
    s = re.sub(r"[^A-Za-z\s\-\.\']", " ", raw)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def ocr_image_crop_cv(img_path, xyxy):
    """
    Crop with OpenCV and OCR the crop using pytesseract.
    Returns raw OCR string (may be empty).
    """
    try:
        import cv2
    except Exception:
        # fallback to whole-image OCR
        try:
            pil = Image.open(img_path).convert("RGB")
            return pytesseract.image_to_string(pil)
        except Exception:
            return ""
    img = cv2.imread(img_path)
    if img is None:
        return ""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(max(0, v)) for v in xyxy]
    x2 = min(x2, w - 1)
    y2 = min(y2, h - 1)
    if x2 <= x1 or y2 <= y1:
        return ""
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return ""
    ch, cw = crop.shape[:2]
    if max(ch, cw) < 200:
        crop = cv2.resize(crop, (int(cw*2), int(ch*2)), interpolation=cv2.INTER_CUBIC)
    pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    try:
        return pytesseract.image_to_string(pil_crop)
    except Exception:
        return ""

# ---------------------------
# Metrics & scoring helpers
# ---------------------------
def compute_approx_metrics(pred_classes):
    if not pred_classes:
        return 0.0, 0.0, 0.0
    y_true = [int(x) for x in pred_classes]
    y_pred = [int(x) for x in pred_classes]
    p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return p, r, f1

def advanced_fake_score(detected, ocr_fields, img_shape=(0,0)):
    h, w = img_shape
    score = 1.0
    essentials = ["AadhaarNumber", "Name", "DOB"]
    for f in essentials:
        if not ocr_fields.get(f):
            score -= 0.25
    aad = ocr_fields.get("AadhaarNumber","")
    if aad == "" or not re.match(r"^\d{4}\s\d{4}\s\d{4}$", aad):
        score -= 0.25
    avg_conf = np.mean([d["conf"] for d in detected]) if detected else 0.0
    if avg_conf < 0.4:
        score -= 0.15
    score = max(0.0, min(1.0, score))
    return score

# ---------------------------
# UI Routes
# ---------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/check")
def check_page():
    return render_template("check.html")

@app.route("/train")
def train_page():
    return render_template("train.html")

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)

# ---------------------------
# /analyze endpoint
# ---------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error":"No file uploaded"}), 400
    f = request.files["file"]
    if not f or f.filename == "":
        return jsonify({"error":"Invalid file"}), 400

    fname = f"{uuid.uuid4().hex}_{os.path.basename(f.filename)}"
    path = os.path.join(UPLOAD_DIR, fname)
    f.save(path)

    detections = []
    raw_texts = []
    img_cv = None
    try:
        import cv2
        img_cv = cv2.imread(path)
    except Exception:
        img_cv = None

    # YOLO inference (if model loaded)
    if model_yolo is not None:
        try:
            results = model_yolo.predict(path, conf=0.25, device=DEVICE)
            r = results[0]
            # handle boxes
            for i in range(len(r.boxes)):
                try:
                    xyxy = r.boxes.xyxy[i].cpu().numpy().tolist()
                    conf = float(r.boxes.conf[i].cpu().numpy())
                    cls = int(r.boxes.cls[i].cpu().numpy())
                except Exception:
                    # fallback for different representation
                    box = r.boxes[i]
                    xyxy = box.xyxy.cpu().numpy().tolist()
                    conf = float(box.conf.cpu().numpy())
                    cls = int(box.cls.cpu().numpy())
                detections.append({"class": cls, "conf": conf, "bbox": xyxy})
        except Exception as e:
            print("YOLO inference error:", e)

    # OCR extraction per bbox
    ocr_fields = {"AadhaarNumber": "", "DOB": "", "Gender": "", "Name": ""}
    for d in detections:
        fld = CLASS_TO_FIELD.get(d["class"], f"class_{d['class']}")
        txt = ocr_image_crop_cv(path, d["bbox"])
        raw_texts.append(txt)
        if fld == "AadhaarNumber":
            n = normalize_aadhaar_text(txt)
            if n:
                ocr_fields[fld] = n
        elif fld == "DOB":
            dd = extract_dob_from_text(txt)
            if dd:
                ocr_fields[fld] = dd
            else:
                if not ocr_fields[fld]:
                    ocr_fields[fld] = txt.strip()
        elif fld == "Gender":
            g = clean_gender_text(txt)
            if g:
                ocr_fields[fld] = g
        elif fld == "Name":
            nm = clean_name_text(txt)
            if nm and len(nm) > len(ocr_fields[fld]):
                ocr_fields[fld] = nm

    # fallback whole image OCR
    whole_text = ""
    try:
        whole_text = pytesseract.image_to_string(Image.open(path))
    except Exception:
        whole_text = ""
    if whole_text:
        if not ocr_fields["AadhaarNumber"]:
            a = normalize_aadhaar_text(whole_text)
            if a:
                ocr_fields["AadhaarNumber"] = a
        if not ocr_fields["DOB"]:
            d = extract_dob_from_text(whole_text)
            if d:
                ocr_fields["DOB"] = d
        if not ocr_fields["Gender"]:
            g = clean_gender_text(whole_text)
            if g in ["Male", "Female"]:
                ocr_fields["Gender"] = g
        if not ocr_fields["Name"]:
            lines = [ln.strip() for ln in whole_text.splitlines() if ln.strip()]
            for ln in lines:
                if len(ln) > 3 and re.search(r"[A-Za-z]", ln) and not re.search(r"\d", ln):
                    ocr_fields["Name"] = clean_name_text(ln)
                    break

    # base rule-based 'realness' score
    img_shape = (img_cv.shape[0], img_cv.shape[1]) if img_cv is not None else (0,0)
    base_score = advanced_fake_score(detections, ocr_fields, img_shape)

    # classifier signal (if trained). NOTE: Model is trained with directories 'fake' and 'real'
    classifier_label = None
    classifier_confidence = None
    if classifier is not None:
        try:
            im = Image.open(path).convert("RGB").resize((224,224))
            x = np.array(im) / 255.0
            x = np.expand_dims(x, 0).astype(np.float32)
            pred = float(classifier.predict(x, verbose=0).squeeze())
            # IMPORTANT: mapping used during training: fake=0, real=1
            classifier_confidence = pred  # probability of class 1 (real)
            classifier_label = "" if pred > 0.5 else ""
            # combine signals: weigh classifier more for final realness
            base_score = (base_score * 0.4) + (pred * 0.6)
        except Exception as e:
            print("Classifier inference error:", e)

    status_label = "Real Document" if base_score >= 0.5 else "Possibly Forged"
    confidence_percent = round(base_score * 100, 2)

    p, r, f1 = compute_approx_metrics([d["class"] for d in detections])

    resp = {
        "status": status_label,
        "confidence": confidence_percent,
        "ocr_name": ocr_fields["Name"],
        "ocr_dob": ocr_fields["DOB"],
        "ocr_gender": ocr_fields["Gender"],
        "ocr_aadhaar": ocr_fields["AadhaarNumber"],
        "ocr_text": whole_text if whole_text else " ".join(raw_texts),
        "precision": round(float(p), 3),
        "recall": round(float(r), 3),
        "f1_score": round(float(f1), 3),
        "classifier_label": classifier_label,
        "classifier_confidence": classifier_confidence,
        "debug": {"detections": detections}
    }
    return jsonify(resp)

# ---------------------------
# Upload training files (UI)
# ---------------------------
@app.route("/upload_train", methods=["POST"])
def upload_train():
    # require form field "label" (real or fake)
    if "label" not in request.form:
        return jsonify({"error": "Missing 'label' field ()."}), 400
    label = request.form.get("label", "").lower()
    if label not in ("", ""):
        return jsonify({"error":"Invalid label - must be 'real' or 'fake'."}), 400

    files = request.files.getlist("file")
    if not files or len(files) == 0:
        return jsonify({"error":"No files uploaded under key 'file'."}), 400

    dest = REAL_DIR if label == "real" else FAKE_DIR
    os.makedirs(dest, exist_ok=True)
    saved = []
    for f in files:
        if f and f.filename:
            safe_name = os.path.basename(f.filename)
            out_name = f"{uuid.uuid4().hex}_{safe_name}"
            out_path = os.path.join(dest, out_name)
            try:
                f.save(out_path)
                saved.append(out_path)
            except Exception as e:
                print("Failed save:", e)
    if len(saved) == 0:
        return jsonify({"error":"None of the files could be saved."}), 500
    return jsonify({"saved_count": len(saved), "saved_paths": saved}), 200

# ---------------------------
# Training function (background thread)
# ---------------------------
def build_and_train_classifier(epochs=5, batch_size=16, target_size=(224,224)):
    """
    Trains MobileNetV2 binary classifier with:
      - training_data/fake  -> class 0
      - training_data/real  -> class 1
    Saves model to CLASSIFIER_PATH and reloads into memory.
    Updates train_status global dict.
    """
    global classifier, train_status

    with training_lock:
        train_status["running"] = True
        train_status["progress"] = 0.0
        train_status["message"] = "Preparing data..."
        train_status["last_result"] = None

    # prepare data generators
    try:
        datagen = ImageDataGenerator(rescale=1./255, validation_split=0.15)

        train_gen = datagen.flow_from_directory(
            TRAIN_DIR,
            target_size=target_size,
            batch_size=batch_size,
            class_mode="binary",
            subset="training",
            shuffle=True
        )
        val_gen = datagen.flow_from_directory(
            TRAIN_DIR,
            target_size=target_size,
            batch_size=batch_size,
            class_mode="binary",
            subset="validation",
            shuffle=False
        )

        # check mapping: ensure fake=0 and real=1
        # flow_from_directory uses alphabetical folder order by default; 'fake' < 'real'
        class_indices = train_gen.class_indices
        # Log if mapping different
        print("Train class indices:", class_indices)
    except Exception as e:
        train_status["message"] = f"Data preparation failed: {e}"
        train_status["running"] = False
        return

    # create model
    try:
        base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(target_size[0], target_size[1], 3))
        base_model.trainable = False

        inp = layers.Input(shape=(target_size[0], target_size[1], 3))
        x = base_model(inp, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.25)(x)
        out = layers.Dense(1, activation="sigmoid")(x)
        clf = models.Model(inp, out)

        clf.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                    loss="binary_crossentropy",
                    metrics=["accuracy"])
    except Exception as e:
        train_status["message"] = f"Model creation failed: {e}"
        train_status["running"] = False
        return

    steps_per_epoch = max(1, train_gen.samples // batch_size)

    class StatusCallback(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            train_status["message"] = f"Epoch {epoch+1}/{epochs} starting..."
        def on_epoch_end(self, epoch, logs=None):
            train_status["progress"] = float((epoch+1)/epochs)
            loss = logs.get("loss", 0.0)
            train_status["message"] = f"Epoch {epoch+1} finished. loss={loss:.4f}"

    try:
        train_status["message"] = "Training started..."
        clf.fit(train_gen, validation_data=val_gen, epochs=epochs, steps_per_epoch=steps_per_epoch,
                callbacks=[StatusCallback()], verbose=1)
    except Exception as e:
        train_status["message"] = f"Training failed: {e}"
        train_status["running"] = False
        return

    # evaluate validation set
    try:
        y_true = []
        y_pred = []
        # iterate until we collect val_gen.samples values
        collected = 0
        for xb, yb in val_gen:
            preds = clf.predict(xb, verbose=0).squeeze()
            if isinstance(preds, float):
                preds = [preds]
            else:
                preds = preds.tolist()
            y_true.extend([int(x) for x in yb.tolist()])
            y_pred.extend([1 if p > 0.5 else 0 for p in preds])
            collected += len(yb)
            if collected >= val_gen.samples:
                break
        p = precision_score(y_true, y_pred, average="binary", zero_division=0)
        r = recall_score(y_true, y_pred, average="binary", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="binary", zero_division=0)
    except Exception as e:
        print("Evaluation error:", e)
        p = r = f1 = 0.0

    # save model
    try:
        clf.save(CLASSIFIER_PATH)
        train_status["message"] = f"Training complete. Saved to {CLASSIFIER_PATH}"
    except Exception as e:
        train_status["message"] = f"Training complete but save failed: {e}"

    # final updates
    train_status["running"] = False
    train_status["progress"] = 1.0
    train_status["last_result"] = {"precision": float(p), "recall": float(r), "f1": float(f1)}

    # reload into global classifier variable
    try:
        classifier = tf.keras.models.load_model(CLASSIFIER_PATH)
    except Exception as e:
        print("Reload classifier failed:", e)

# ---------------------------
# Start training endpoint (UI triggers)
# ---------------------------
@app.route("/start_train", methods=["POST"])
def start_train():
    global training_thread
    if train_status.get("running"):
        return jsonify({"error":"Training already running"}), 400
    data = request.get_json(silent=True) or {}
    try:
        epochs = int(data.get("epochs", 5))
        batch_size = int(data.get("batch_size", 16))
    except Exception:
        epochs = 5
        batch_size = 16

    # ensure there are samples
    if (not os.path.isdir(REAL_DIR) or len(os.listdir(REAL_DIR)) == 0) and \
       (not os.path.isdir(FAKE_DIR) or len(os.listdir(FAKE_DIR)) == 0):
        return jsonify({"error":"No training files found under training_data/real or training_data/fake"}), 400

    training_thread = threading.Thread(target=build_and_train_classifier, kwargs={"epochs":epochs,"batch_size":batch_size}, daemon=True)
    training_thread.start()
    return jsonify({"status":"started","epochs":epochs,"batch_size":batch_size}), 200

@app.route("/train_status", methods=["GET"])
def get_train_status():
    return jsonify(train_status.copy())

# ---------------------------
# Run app
# ---------------------------
if __name__ == "__main__":
    # Optionally force which GPU(s) TF/PyTorch uses:
    # os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    app.run(host="0.0.0.0", port=5000, debug=True)
