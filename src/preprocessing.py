
import cv2
import matplotlib.pyplot as plt
from pathlib import Path


def load_image(image_path):
    """
    Load an image using OpenCV.
    Returns the image in BGR format.
    """
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    return image


def convert_to_hsv(image):
    """
    Convert an image from BGR to HSV color space.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def display_channels(image, hsv_image):
    """
    Display the original image and HSV channels.
    """

    # Convert BGR to RGB for Matplotlib
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Separate HSV channels
    hue, saturation, value = cv2.split(hsv_image)

    # Display results
    plt.figure(figsize=(14, 9))

    plt.subplot(2, 2, 1)
    plt.imshow(rgb_image)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(hue, cmap="gray")
    plt.title("Hue Channel")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(saturation, cmap="gray")
    plt.title("Saturation Channel")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(value, cmap="gray")
    plt.title("Value Channel")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    # Locate the dataset
    project_dir = Path(__file__).resolve().parent.parent
    dataset_dir = project_dir / "dataset" / "test_images"

    # Select the first available image
    images = sorted(dataset_dir.glob("*.jpg"))

    if not images:
        raise FileNotFoundError("No JPG images found in the dataset!")

    image_path = images[0]

    print(f"Loading image: {image_path.name}")

    # Load and process
    image = load_image(image_path)
    hsv_image = convert_to_hsv(image)

    print("Image loaded successfully!")
    print("Original image dimensions:", image.shape)
    print("HSV image dimensions:", hsv_image.shape)

    display_channels(image, hsv_image)
