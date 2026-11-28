from ultralytics import YOLO

# Load a pretrained model
model = YOLO("ai_models/mobile_using_model.pt")

# Run prediction on the webcam using built-in ultralytics functionality
model.predict(
    source="Video1.mp4",
    show=True,
    device="mps",
    imgsz=416,
)
