from ultralytics import YOLO

model = YOLO("yolov8s.pt")

model.train(
    data="C:/Users/Abood_2004/Desktop/Yarmouk University/Year 4/Term 1/Graduation project/DA-499/Code/Sgin detector/traffic_sign.yaml",
    epochs=10,
    imgsz=640
)
