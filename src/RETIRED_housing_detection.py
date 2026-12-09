
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from preprocessing import load_image


def detect_dark_regions(image):
    """
    Detect dark regions that could represent
    traffic-light housings.
    """

    # Convert image to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Threshold dark pixels
    _, dark_mask = cv2.threshold(
        gray,
        70,
        255,
        cv2.THRESH_BINARY_INV
    )

    # Connect nearby dark regions
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
    )

    cleaned_mask = cv2.morphologyEx(
        dark_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return gray, dark_mask, cleaned_mask


def find_housing_candidates(mask, image_shape):
    """
    Find rectangular regions that could represent
    traffic-light housings.
    """

    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    image_height, image_width = image_shape[:2]

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        x, y, w, h = cv2.boundingRect(contour)

        # Reject very small regions
        if w < 8 or h < 8:
            continue

        # Reject extremely large regions
        if w > image_width * 0.20:
            continue

        if h > image_height * 0.20:
            continue

        # Calculate aspect ratio
        aspect_ratio = w / float(h)

        # Allow vertical and horizontal housings
        if aspect_ratio < 0.15 or aspect_ratio > 5.0:
            continue

        # Calculate rectangularity
        rectangularity = area / float(w * h)

        if rectangularity < 0.35:
            continue

        candidates.append(contour)

    return candidates


def draw_housing_candidates(image, candidates):

    output = image.copy()

    for index, contour in enumerate(candidates):

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            output,
            f"Candidate {index + 1}",
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    return output


def display_results(gray, dark_mask, cleaned_mask, output):

    images = [
        ("Grayscale", gray),
        ("Dark Pixel Mask", dark_mask),
        ("After Morphological Closing", cleaned_mask),
        ("Housing Candidates", cv2.cvtColor(
            output,
            cv2.COLOR_BGR2RGB
        ))
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    for ax, (title, image) in zip(axes.flat, images):

        if len(image.shape) == 2:
            ax.imshow(image, cmap="gray")
        else:
            ax.imshow(image)

        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    # Locate dataset
    project_dir = Path(__file__).resolve().parent.parent

    dataset_dir = project_dir / "dataset" / "test_images"

    images = sorted(dataset_dir.glob("*.jpg"))

    if not images:
        raise FileNotFoundError("No JPG images found!")

    # Select the first image
    image_path = images[0]

    print(f"Processing: {image_path.name}")

    # Load image
    image = load_image(image_path)

    print("Image dimensions:", image.shape)

    # Detect dark regions
    gray, dark_mask, cleaned_mask = detect_dark_regions(image)

    # Find potential housing candidates
    candidates = find_housing_candidates(
        cleaned_mask,
        image.shape
    )

    print(f"\nHousing candidates found: {len(candidates)}")

    # Print candidate information
    for index, contour in enumerate(candidates):

        x, y, w, h = cv2.boundingRect(contour)

        print(
            f"Candidate {index + 1}: "
            f"X={x}, Y={y}, "
            f"Width={w}, Height={h}"
        )

    # Draw candidate boxes
    output = draw_housing_candidates(
        image,
        candidates
    )

    # Display results
    display_results(
        gray,
        dark_mask,
        cleaned_mask,
        output
    )

    print("\nHousing detection completed!")
