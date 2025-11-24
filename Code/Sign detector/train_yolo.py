from ultralytics import YOLO

model = YOLO("yolov8s.pt")

model.train(
    data="/home/abood_nawasreh/Documents/DA-499/Code/Sgin detector/traffic_sign.yaml",
    epochs=50,
    imgsz=640,
    device=0
)
