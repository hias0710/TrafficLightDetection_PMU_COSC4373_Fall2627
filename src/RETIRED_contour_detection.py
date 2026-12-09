
import cv2
import matplotlib.pyplot as plt

from pathlib import Path
from preprocessing import load_image, convert_to_hsv
from segmentation import create_color_masks
from morphology import clean_mask


def find_contours(mask):
    """
    Find external contours in a binary mask.
    """

    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return contours


def calculate_shape_features(contour):
    """
    Calculate geometric properties of a contour.
    """

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    x, y, w, h = cv2.boundingRect(contour)

    aspect_ratio = w / float(h)

    # Circularity: 1.0 represents a perfect circle
    if perimeter > 0:
        circularity = (4 * 3.14159 * area) / (perimeter ** 2)
    else:
        circularity = 0

    # Extent: proportion of bounding box occupied by contour
    extent = area / float(w * h) if w * h > 0 else 0

    return {
        "area": area,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "extent": extent
    }


def calculate_candidate_score(features):
    """
    Rank candidates based on their geometric properties.

    Higher scores indicate shapes more closely resembling
    individual illuminated traffic-light lamps.
    """

    circularity_score = min(features["circularity"], 1.0)

    # Favor approximately square bounding boxes
    aspect_score = min(
        features["aspect_ratio"],
        1.0 / features["aspect_ratio"]
    )

    # Favor reasonably filled shapes
    extent_score = min(features["extent"] / 0.8, 1.0)

    score = (
        0.50 * circularity_score +
        0.30 * aspect_score +
        0.20 * extent_score
    )

    return score


def calculate_size_score(features):
    """
    Experimental size score.

    Gives preference to candidates with sufficient
    pixel area without completely rejecting small objects.
    """

    area = features["area"]

    if area < 5:
        return 0.1

    elif area < 15:
        return 0.4

    elif area < 30:
        return 0.7

    elif area < 500:
        return 1.0

    else:
        return 0.5


def filter_contours(contours, image_shape, min_area=3):
    """
    Filter contours using area, dimensions,
    and aspect ratio.
    """

    candidates = []

    image_height, image_width = image_shape[:2]

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # Reject extremely large regions
        if w > image_width * 0.20:
            continue

        if h > image_height * 0.20:
            continue

        # Calculate width-to-height ratio
        aspect_ratio = w / float(h)

        # Reject extremely elongated regions
        if aspect_ratio < 0.15 or aspect_ratio > 6.0:
            continue

        candidates.append(contour)

    return candidates


def draw_candidates(image, ranked_candidates, color, color_name):
    """
    Draw bounding rectangles around the highest-ranked candidates.
    """

    output = image.copy()

    for score, features, contour in ranked_candidates:

        x = features["x"]
        y = features["y"]
        w = features["width"]
        h = features["height"]

        area = features["area"]

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        cv2.putText(
            output,
            f"{color_name}: {score:.2f}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1
        )

    return output


def display_results(red_image, yellow_image, green_image):
    """
    Display the three color detection results side by side.
    """

    images = [
        ("Red Candidates", red_image),
        ("Yellow Candidates", yellow_image),
        ("Green Candidates", green_image)
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    for ax, (title, image) in zip(axes, images):

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        ax.imshow(rgb)
        ax.set_title(title, pad=12)
        ax.axis("off")

    fig.subplots_adjust(
        wspace=0.15,
        top=0.85
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    # Locate the dataset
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

    # Clean masks
    red_clean = clean_mask(red_mask)
    yellow_clean = clean_mask(yellow_mask)
    green_clean = clean_mask(green_mask)

    masks = [
        ("Red", red_clean, (0, 0, 255)),
        ("Yellow", yellow_clean, (0, 255, 255)),
        ("Green", green_clean, (0, 255, 0))
    ]

    outputs = []

    # Process each color
    for color_name, mask, draw_color in masks:

        contours = find_contours(mask)

        candidates = filter_contours(
            contours,
            image.shape
        )

        print(f"\n{color_name}:")
        print(f"Total contours: {len(contours)}")
        print(f"Candidates after filtering: {len(candidates)}")

        # Analyze candidate shapes and sizes
        candidate_info = []

        for contour in candidates:

            features = calculate_shape_features(contour)

            shape_score = calculate_candidate_score(features)

            size_score = calculate_size_score(features)

            # Combine shape and size scores
            score = (
                0.75 * shape_score +
                0.25 * size_score
            )

            candidate_info.append(
                (score, features, contour)
            )

        # Sort candidates by combined score (highest first)
        candidate_info.sort(
            key=lambda item: item[0],
            reverse=True
        )

        print("\nTop candidates by combined score:")

        print(
            "Score | Area | X | Y | Width | Height | "
            "Aspect | Circularity | Extent"
        )

        # Print the top 15 candidates
        for score, features, contour in candidate_info[:15]:

            print(
                f"{score:.3f} | "
                f"{features['area']:.0f} | "
                f"{features['x']} | "
                f"{features['y']} | "
                f"{features['width']} | "
                f"{features['height']} | "
                f"{features['aspect_ratio']:.2f} | "
                f"{features['circularity']:.3f} | "
                f"{features['extent']:.3f}"
            )

        # Draw the top 15 ranked candidates
        top_candidates = candidate_info[:15]

        output = draw_candidates(
            image,
            top_candidates,
            draw_color,
            color_name
        )

        # Save processed image for the three-panel display
        outputs.append(output)

    # Display all three color results
    if len(outputs) == 3:

        display_results(
            outputs[0],
            outputs[1],
            outputs[2]
        )

    # ------------------------------------------------
    # Zoom in on the central green traffic-light area
    # ------------------------------------------------

    # Use the green detection image
    green_output = outputs[2]

    # Define the crop region
    x1, x2 = 900, 1800
    y1, y2 = 750, 1150

    # Crop the image
    green_zoom = green_output[y1:y2, x1:x2]

    # Convert BGR to RGB for Matplotlib
    green_zoom_rgb = cv2.cvtColor(
        green_zoom,
        cv2.COLOR_BGR2RGB
    )

    # Display the zoomed image
    plt.figure(figsize=(12, 7))

    plt.imshow(green_zoom_rgb)
    plt.title("Zoomed Green Traffic-Light Candidates")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("\nContour detection completed!")
