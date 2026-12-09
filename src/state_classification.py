
import cv2
import numpy as np

from segmentation import create_color_masks
from morphology import clean_mask


def classify_state(crop):
    """
    Identify the illuminated traffic-light color.

    Parameters:
        crop: Traffic-light image region in BGR format.

    Returns:
        state: Red, Yellow, Green, or Unknown.
        scores: Number of bright pixels detected for each color.
    """

    if crop is None or crop.size == 0:
        return "Unknown", {
            "Red": 0,
            "Yellow": 0,
            "Green": 0
        }

    # Convert the crop to HSV
    hsv_image = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Generate color masks using the existing segmentation module
    red_mask, yellow_mask, green_mask = create_color_masks(hsv_image)

    masks = {
        "Red": red_mask,
        "Yellow": yellow_mask,
        "Green": green_mask
    }

    # Apply existing morphological operations
    cleaned_masks = {
        color: clean_mask(mask)
        for color, mask in masks.items()
    }

    # Identify sufficiently bright pixels
    brightness_mask = cv2.inRange(
        hsv_image,
        np.array([0, 80, 160]),
        np.array([179, 255, 255])
    )

    # Count bright pixels belonging to each color
    scores = {}

    for color, mask in cleaned_masks.items():

        bright_pixels = cv2.bitwise_and(
            mask,
            brightness_mask
        )

        scores[color] = cv2.countNonZero(bright_pixels)

    # Find the color with the highest score
    best_color = max(scores, key=scores.get)
    best_score = scores[best_color]

    # Insufficient evidence
    if best_score < 3:
        return "Unknown", scores

    # Check whether the result is ambiguous
    sorted_scores = sorted(
        scores.values(),
        reverse=True
    )

    if sorted_scores[1] >= best_score * 0.8:
        return "Unknown", scores

    return best_color, scores
