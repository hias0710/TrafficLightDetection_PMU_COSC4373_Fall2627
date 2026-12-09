
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from preprocessing import load_image, convert_to_hsv


def create_color_masks(hsv_image):
    """
    Create binary masks for red, yellow, and green colors.
    """

    # Red has two ranges in the HSV color space
    red_lower_1 = np.array([0, 80, 60])
    red_upper_1 = np.array([10, 255, 255])

    red_lower_2 = np.array([170, 80, 60])
    red_upper_2 = np.array([179, 255, 255])

    # Yellow range
    yellow_lower = np.array([15, 80, 60])
    yellow_upper = np.array([34, 255, 255])

    # Green range
    green_lower = np.array([35, 80, 60])
    green_upper = np.array([90, 255, 255])

    # Generate masks
    red_mask_1 = cv2.inRange(
        hsv_image, red_lower_1, red_upper_1
    )

    red_mask_2 = cv2.inRange(
        hsv_image, red_lower_2, red_upper_2
    )

    # Combine both red masks
    red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

    yellow_mask = cv2.inRange(
        hsv_image, yellow_lower, yellow_upper
    )

    green_mask = cv2.inRange(
        hsv_image, green_lower, green_upper
    )

    return red_mask, yellow_mask, green_mask



def display_masks(image, red_mask, yellow_mask, green_mask):
    """
    Display the original image and the three color masks.
    """

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Original image
    axes[0, 0].imshow(rgb_image)
    axes[0, 0].set_title("Original Image", fontsize=14, pad=15)
    axes[0, 0].axis("off")

    # Red mask
    axes[0, 1].imshow(red_mask, cmap="gray")
    axes[0, 1].set_title("Red Mask", fontsize=14, pad=15)
    axes[0, 1].axis("off")

    # Yellow mask
    axes[1, 0].imshow(yellow_mask, cmap="gray")
    axes[1, 0].set_title("Yellow Mask", fontsize=14, pad=15)
    axes[1, 0].axis("off")

    # Green mask
    axes[1, 1].imshow(green_mask, cmap="gray")
    axes[1, 1].set_title("Green Mask", fontsize=14, pad=15)
    axes[1, 1].axis("off")

    # Increase spacing between panels
    fig.subplots_adjust(
        hspace=0.35,
        wspace=0.15,
        top=0.93,
        bottom=0.05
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

    # Load image and convert to HSV
    image = load_image(image_path)
    hsv_image = convert_to_hsv(image)

    # Generate masks
    red_mask, yellow_mask, green_mask = create_color_masks(hsv_image)

    # Display results
    display_masks(image, red_mask, yellow_mask, green_mask)
