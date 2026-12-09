
import cv2
import matplotlib.pyplot as plt

from pathlib import Path
from preprocessing import load_image, convert_to_hsv
from segmentation import create_color_masks


def clean_mask(mask):
    """
    Remove small noise and fill small gaps using
    morphological opening and closing.
    """

    # Create a small elliptical kernel
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    # Remove small isolated foreground regions
    opening = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    # Fill small gaps and holes
    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return closing


def display_results(image, masks, cleaned_masks):
    """
    Compare original masks with cleaned masks.
    """

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))

    # Original image
    axes[0, 0].imshow(rgb_image)
    axes[0, 0].set_title("Original Image", pad=12)
    axes[0, 0].axis("off")

    colors = ["Red", "Yellow", "Green"]

    for i, color in enumerate(colors):

        # Original mask
        axes[i, 1].imshow(masks[i], cmap="gray")
        axes[i, 1].set_title(f"{color} - Original", pad=12)
        axes[i, 1].axis("off")

        # Cleaned mask
        axes[i, 2].imshow(cleaned_masks[i], cmap="gray")
        axes[i, 2].set_title(f"{color} - Cleaned", pad=12)
        axes[i, 2].axis("off")

    axes[0, 0].set_title("Original Image", pad=12)

    # Hide unused cells in first column
    for i in range(1, 3):
        axes[i, 0].axis("off")

    fig.suptitle(
        "Morphological Operations: Before and After",
        fontsize=16
    )

    fig.subplots_adjust(
        hspace=0.4,
        wspace=0.2,
        top=0.90
    )

    plt.show()


if __name__ == "__main__":

    # Locate dataset
    project_dir = Path(__file__).resolve().parent.parent
    dataset_dir = project_dir / "dataset" / "test_images"

    images = sorted(dataset_dir.glob("*.jpg"))

    if not images:
        raise FileNotFoundError("No JPG images found!")

    image_path = images[0]

    print(f"Processing: {image_path.name}")

    # Load image
    image = load_image(image_path)

    # Convert to HSV
    hsv_image = convert_to_hsv(image)

    # Generate original color masks
    red_mask, yellow_mask, green_mask = create_color_masks(hsv_image)

    masks = [red_mask, yellow_mask, green_mask]

    # Apply morphological operations
    cleaned_masks = [
        clean_mask(mask) for mask in masks
    ]

    # Display comparison
    display_results(image, masks, cleaned_masks)

    print("Morphological processing completed!")
