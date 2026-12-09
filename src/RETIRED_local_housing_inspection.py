
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from preprocessing import load_image, convert_to_hsv
from segmentation import create_color_masks
from morphology import clean_mask

from contour_detection import (
    find_contours,
    filter_contours,
    calculate_shape_features,
    calculate_candidate_score,
    calculate_size_score
)



def inspect_local_housing(image, features, dark_threshold=70):
    """
    Measure darkness in four narrow regions surrounding
    a colored lamp candidate.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image_height, image_width = gray.shape

    x = features["x"]
    y = features["y"]
    w = features["width"]
    h = features["height"]

    # Thickness of each inspection band
    thickness = max(3, int(min(w, h) * 0.75))

    # Extract four surrounding bands
    top = gray[
        max(0, y - thickness):y,
        max(0, x - thickness):min(image_width, x + w + thickness)
    ]

    bottom = gray[
        min(image_height, y + h):min(image_height, y + h + thickness),
        max(0, x - thickness):min(image_width, x + w + thickness)
    ]

    left = gray[
        max(0, y - thickness):min(image_height, y + h + thickness),
        max(0, x - thickness):x
    ]

    right = gray[
        max(0, y - thickness):min(image_height, y + h + thickness),
        min(image_width, x + w):min(image_width, x + w + thickness)
    ]

    def dark_ratio(region):

        if region.size == 0:
            return 0.0

        return np.count_nonzero(region < dark_threshold) / region.size

    ratios = {
        "top": dark_ratio(top),
        "bottom": dark_ratio(bottom),
        "left": dark_ratio(left),
        "right": dark_ratio(right)
    }

    return ratios


def inspect_color_brightness(hsv_image, features):

    x = features["x"]
    y = features["y"]
    w = features["width"]
    h = features["height"]

    # Extract the candidate region from HSV
    roi = hsv_image[y:y+h, x:x+w]

    saturation = roi[:, :, 1]
    brightness = roi[:, :, 2]

    return {
        "mean_saturation": float(np.mean(saturation)),
        "mean_brightness": float(np.mean(brightness)),
        "max_brightness": int(np.max(brightness))
    }





def draw_inspection_results(image, results):

    output = image.copy()

    image_height, image_width = image.shape[:2]

    for result in results:

        features = result["features"]
        ratios = result["ratios"]

        x = features["x"]
        y = features["y"]
        w = features["width"]
        h = features["height"]

        thickness = max(3, int(min(w, h) * 0.75))

        # Green means relatively dark; orange means relatively bright
        def get_color(ratio):
            if ratio >= 0.25:
                return (0, 255, 0)
            return (0, 165, 255)

        # Top band
        cv2.rectangle(
            output,
            (max(0, x - thickness), max(0, y - thickness)),
            (min(image_width - 1, x + w + thickness), y),
            get_color(ratios["top"]),
            2
        )

        # Bottom band
        cv2.rectangle(
            output,
            (max(0, x - thickness), y + h),
            (min(image_width - 1, x + w + thickness),
             min(image_height - 1, y + h + thickness)),
            get_color(ratios["bottom"]),
            2
        )

        # Left band
        cv2.rectangle(
            output,
            (max(0, x - thickness), max(0, y - thickness)),
            (x, min(image_height - 1, y + h + thickness)),
            get_color(ratios["left"]),
            2
        )

        # Right band
        cv2.rectangle(
            output,
            (x + w, max(0, y - thickness)),
            (min(image_width - 1, x + w + thickness),
             min(image_height - 1, y + h + thickness)),
            get_color(ratios["right"]),
            2
        )

        # Original candidate
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

    return output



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

    # Convert to HSV
    hsv_image = convert_to_hsv(image)

    # Generate color masks
    red_mask, yellow_mask, green_mask = create_color_masks(hsv_image)

    # Clean green mask
    green_clean = clean_mask(green_mask)

    # Extract green contours
    contours = find_contours(green_clean)

    candidates = filter_contours(
        contours,
        image.shape
    )

    print(f"\nGreen contours: {len(contours)}")
    print(f"Green candidates: {len(candidates)}")

    # Calculate candidate scores
    candidate_info = []

    for contour in candidates:

        features = calculate_shape_features(contour)

        shape_score = calculate_candidate_score(features)
        size_score = calculate_size_score(features)

        combined_score = (
            0.75 * shape_score +
            0.25 * size_score
        )

        candidate_info.append(
            (combined_score, features)
        )

    # Sort by existing combined score
    candidate_info.sort(
        key=lambda item: item[0],
        reverse=True
    )

    
    
    # Inspect brightness and saturation of top candidates
    print("\nColor brightness inspection:")
    print("Score | Mean S | Mean V | Max V | X | Y")

    for score, features in candidate_info[:15]:

        color_info = inspect_color_brightness(
            hsv_image,
            features
        )

        print(
            f"{score:.3f} | "
            f"{color_info['mean_saturation']:.1f} | "
            f"{color_info['mean_brightness']:.1f} | "
            f"{color_info['max_brightness']} | "
            f"{features['x']} | "
            f"{features['y']}"
        )



    # Draw inspection results
    print("\nColor brightness inspection completed!")

    # Display original and inspection results
    output_rgb = cv2.cvtColor(
        output,
        cv2.COLOR_BGR2RGB
    )

    original_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    axes[0].imshow(original_rgb)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(output_rgb)
    axes[1].set_title("Green Candidates with Local Housing Inspection")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

    print("\nLocal housing inspection completed!")
