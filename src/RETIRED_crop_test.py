
from ultralytics import YOLO
from pathlib import Path
import cv2

# Load the same pretrained YOLO model
model = YOLO("yolo11n.pt")

# Dataset folder
dataset_path = Path("dataset/test_images")
image_paths = sorted(dataset_path.glob("*.jpg"))[:100]

if not image_paths:
    raise FileNotFoundError("No JPG images found in dataset/test_images")

# Output folder
output_path = Path("outputs/yolo_crops")
output_path.mkdir(parents=True, exist_ok=True)

print(f"Extracting traffic-light crops from {len(image_paths)} images...\n")

# Run YOLO with the same settings as the original test
results = model.predict(
    source=[str(path) for path in image_paths],
    classes=[9],
    conf=0.2,
    iou=0.45,
    imgsz=1600,
    device="cpu",
    verbose=False
)

total_crops = 0

for image_path, result in zip(image_paths, results):

    # Load original image
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not load: {image_path.name}")
        continue

    height, width = image.shape[:2]

    for i, box in enumerate(result.boxes, start=1):

        # Get bounding-box coordinates
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # Convert coordinates to integers
        x1, y1, x2, y2 = map(round, [x1, y1, x2, y2])

        # Add 15% padding around the bounding box
        pad_x = round((x2 - x1) * 0.15)
        pad_y = round((y2 - y1) * 0.15)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width, x2 + pad_x)
        y2 = min(height, y2 + pad_y)

        # Extract crop
        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        # Save crop
        confidence = float(box.conf[0])
        crop_name = (
            f"{image_path.stem}_detection_{i}_"
            f"{confidence:.2f}.jpg"
        )

        cv2.imwrite(str(output_path / crop_name), crop)

        total_crops += 1

print("\nExtraction complete!")
print("Total crops:", total_crops)
print("Saved to:", output_path)
