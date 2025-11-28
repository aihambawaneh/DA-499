from ultralytics import YOLO

def main():
    model = YOLO("/home/abood_nawasreh/Documents/DA-499/runs/detect/train5/weights/best.pt")

    metrics = model.val(
        data="/home/abood_nawasreh/Documents/DA-499/Code/Sign detector/data.yaml",
        split="test",
        workers=0   # VERY IMPORTANT on Fedora
    )

    print(metrics)

if __name__ == "__main__":
    main()

