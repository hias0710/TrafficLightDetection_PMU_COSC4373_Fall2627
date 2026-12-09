
from pathlib import Path
import cv2

from state_classification import classify_state


# Dataset directory
project_dir = Path(__file__).resolve().parent.parent
dataset_dir = project_dir / "dataset" / "test_images"

images = sorted(dataset_dir.glob("*.jpg"))

if not images:
    raise FileNotFoundError("No JPG images found!")

# Test on the first 15 images
for image_path in images[:15]:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    state, scores = classify_state(image)

    print("=" * 45)
    print("Image:", image_path.name)
    print("Classification:", state)
    print("Scores:", scores)

print("\nClassification testing complete!")
