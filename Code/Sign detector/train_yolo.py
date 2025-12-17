from ultralytics import YOLO

model = YOLO("yolov8m.pt")

model.train(
    data="/home/abood_nawasreh/Documents/DA-499/Code/Sign detector/data.yaml",
    epochs=50,
    imgsz=512,
    device=0,
    batch=2,
)
