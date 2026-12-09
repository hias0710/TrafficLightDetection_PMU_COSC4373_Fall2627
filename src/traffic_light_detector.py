
from ultralytics import YOLO
from pathlib import Path
import cv2

from state_classification import classify_state


# Load pretrained YOLO model
model = YOLO("yolo11n.pt")

# Dataset directory
project_dir = Path(__file__).resolve().parent.parent
dataset_path = project_dir / "dataset" / "test_images"

image_paths = sorted(dataset_path.glob("*.jpg"))

if not image_paths:
    raise FileNotFoundError("No JPG images found.")

# Output directory
output_path = project_dir / "outputs" / "classified"
output_path.mkdir(parents=True, exist_ok=True)

# Process images in batches
# Current machine doesn't have enough memory to process 400 at once
BATCH_SIZE = 50
total_images = len(image_paths)

print(f"Total images: {total_images}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Total batches: {(total_images + BATCH_SIZE - 1) // BATCH_SIZE}\n")


for batch_start in range(0, total_images, BATCH_SIZE):

    batch_paths = image_paths[batch_start:batch_start + BATCH_SIZE]

    batch_number = (batch_start // BATCH_SIZE) + 1

    print("=" * 60)
    print(f"Processing batch {batch_number}")
    print(f"Images: {batch_start + 1} to {batch_start + len(batch_paths)}")
    print("=" * 60)

    # Run YOLO on this batch only
    results = model.predict(
        source=[str(path) for path in batch_paths],
        classes=[9],
        conf=0.2,
        iou=0.45,
        imgsz=1600,
        device="cpu",
        verbose=False
    )

    # Process each image in the batch
    for image_path, result in zip(batch_paths, results):

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        print("\nImage:", image_path.name)
        print("Traffic lights detected:", len(result.boxes))

        for i, box in enumerate(result.boxes, start=1):

            # Get bounding-box coordinates
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            # Keep coordinates inside the image
            height, width = image.shape[:2]

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            # Extract traffic-light region
            crop = image[y1:y2, x1:x2]

            # Classify its state
            state, scores = classify_state(crop)

            confidence = float(box.conf[0])

            print(f"  Detection {i}:")
            print(f"    YOLO confidence: {confidence:.3f}")
            print(f"    State: {state}")
            print(f"    Scores: {scores}")

            # Select colors based on classification
            box_colors = {
                "Red": (0, 0, 255),
                "Yellow": (0, 255, 255),
                "Green": (0, 255, 0),
                "Unknown": (255, 255, 255)
            }

            box_color = box_colors.get(state, (255, 255, 255))

            # Draw bounding box
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                box_color,
                2
            )

            # Draw classification label
            label = f"{state} ({confidence:.2f})"

            cv2.putText(
                image,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                2
            )

        # Save annotated image
        cv2.imwrite(
            str(output_path / image_path.name),
            image
        )

    # Release batch results before processing the next batch
    del results

    print(f"\nBatch {batch_number} complete.")

print("\nAll images processed!")
print("Results saved to:", output_path)
