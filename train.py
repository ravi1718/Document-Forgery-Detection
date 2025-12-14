from ultralytics import YOLO
import yaml
import os

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------
DATASET_DIR = "Aadhar-card-entity-detection-1"
TRAIN_PATH = os.path.join(DATASET_DIR, "train", "images")
VAL_PATH = os.path.join(DATASET_DIR, "valid", "images")

DATA_YAML = "data.yaml"

# ---------------------------------------------------
# WRITE FIXED data.yaml (5 classes)
# ---------------------------------------------------
data_config = {
    "train": TRAIN_PATH,
    "val": VAL_PATH,
    "nc": 5,
    "names": [
        "AadhaarNumber",
        "DOB",
        "Gender",
        "Name",
        "Address"
    ]
}

with open(DATA_YAML, "w") as f:
    yaml.dump(data_config, f, default_flow_style=False)

print("\n✔ data.yaml written successfully:\n", data_config)

# ---------------------------------------------------
# TRAIN YOLOv8 nano model (GPU SAFE)
# ---------------------------------------------------
print("\n🚀 Starting YOLOv8 training on GPU...\n")

model = YOLO("yolov8n.pt")  # Nano model (best for GTX 1650 – 4GB VRAM)

results = model.train(
    data=DATA_YAML,
    imgsz=512,        # Safe image size for low VRAM
    epochs=5,         # <<< YOU REQUESTED THIS
    batch=2,          # MUST be small for 1650 GPU
    device=0,         # Use GPU
    workers=0,        # Avoid multiprocessing issues
    name="aadhaar_detection_gpu_safe"
)

print("\n🎉 Training completed successfully! Model saved in /runs/detect/aadhaar_detection_gpu_safe")
