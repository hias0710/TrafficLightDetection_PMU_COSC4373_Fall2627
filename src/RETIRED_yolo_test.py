
from ultralytics import YOLO
from pathlib import Path
import cv2

# Load pretrained YOLO model
model = YOLO("yolo11n.pt")

# Dataset folder
dataset_path = Path("dataset/test_images")

# Select the first three images
image_paths = sorted(dataset_path.glob("*.jpg"))[:100]

if not image_paths:
    raise FileNotFoundError("No JPG images found in dataset/test_images")

# Create output folder
output_path = Path("outputs/yolo_test")
output_path.mkdir(parents=True, exist_ok=True)

print(f"Testing YOLO on {len(image_paths)} images...\n")

# Run detection
results = model.predict(
    source=[str(path) for path in image_paths],
    classes=[9],
    conf=0.2,
    iou=0.45,
    imgsz=1600,
    device="cpu",
    verbose=False
)

# Process and save results
for image_path, result in zip(image_paths, results):

    # Generate annotated image
    annotated_image = result.plot()

    # Save image
    save_path = output_path / image_path.name
    cv2.imwrite(str(save_path), annotated_image)

    # Print detection information
    print("=" * 45)
    print("Image:", image_path.name)
    print("Traffic lights detected:", len(result.boxes))

    for i, box in enumerate(result.boxes, start=1):
        confidence = float(box.conf[0])
        coordinates = box.xyxy[0].tolist()

        print(f"Detection {i}:")
        print(f"  Confidence: {confidence:.3f}")
        print(f"  Bounding box: {coordinates}")

print("\nTesting complete!")
print("Annotated images saved to:", output_path)
