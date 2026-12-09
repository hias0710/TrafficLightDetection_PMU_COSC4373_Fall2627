
import cv2
from pathlib import Path

from preprocessing import load_image, convert_to_hsv
from segmentation import create_color_masks
from morphology import clean_mask
from contour_detection import find_contours, filter_contours


# Selected images and their expected active states
selected_images = {
    "00069.jpg": ["Red"],
    "00035.jpg": ["Green"],
    "01045.jpg": ["Red", "Green"]
}


def process_image(image_path):

    image = load_image(image_path)
    hsv_image = convert_to_hsv(image)

    red_mask, yellow_mask, green_mask = create_color_masks(
        hsv_image
    )

    masks = [
        ("Red", clean_mask(red_mask), (0, 0, 255)),
        ("Yellow", clean_mask(yellow_mask), (0, 255, 255)),
        ("Green", clean_mask(green_mask), (0, 255, 0))
    ]

    overlay = image.copy()
    counts = {}

    for color_name, mask, color in masks:

        contours = find_contours(mask)

        candidates = filter_contours(
            contours,
            image.shape
        )
        
        
        
        # Analyze contour geometry
        shape_info = []

        for contour in candidates:

            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)

            x, y, w, h = cv2.boundingRect(contour)

            aspect_ratio = w / float(h)

            if perimeter > 0:
                circularity = (
                    4 * 3.14159265 * area
                ) / (perimeter * perimeter)
            else:
                circularity = 0

            shape_info.append({
                "area": area,
                "width": w,
                "height": h,
                "aspect_ratio": aspect_ratio,
                "circularity": circularity
            })

        # Sort by area
        shape_info.sort(
            key=lambda item: item["area"],
            reverse=True
        )

        print(f"\n{color_name} shape analysis:")
        print("Area | Width | Height | Aspect | Circularity")

        for item in shape_info[:10]:

            print(
                f"{item['area']:.0f} | "
                f"{item['width']} | "
                f"{item['height']} | "
                f"{item['aspect_ratio']:.2f} | "
                f"{item['circularity']:.3f}"
            )



        counts[color_name] = len(candidates)

        
        for contour in candidates:

            x, y, w, h = cv2.boundingRect(contour)

            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)

            if perimeter > 0:
                circularity = (
                    4 * 3.14159265 * area
                ) / (perimeter ** 2)
            else:
                circularity = 0

            cv2.rectangle(
                overlay,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            label = f"{circularity:.2f}"

            cv2.putText(
                overlay,
                label,
                (x, max(y - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )


    return overlay, counts


def create_contact_sheet(results, output_path):

    columns = 4
    cell_width = 400
    cell_height = 255
    image_height = 225

    rows = (len(results) + columns - 1) // columns

    sheet = 255 * __import__("numpy").ones(
        (rows * cell_height, columns * cell_width, 3),
        dtype="uint8"
    )

    for index, (filename, image, counts) in enumerate(results):

        row = index // columns
        col = index % columns

        x = col * cell_width
        y = row * cell_height

        height, width = image.shape[:2]

        scale = min(
            cell_width / width,
            image_height / height
        )

        new_width = int(width * scale)
        new_height = int(height * scale)

        thumbnail = cv2.resize(
            image,
            (new_width, new_height)
        )

        offset_x = x + (cell_width - new_width) // 2
        offset_y = y + (image_height - new_height) // 2

        sheet[
            offset_y:offset_y + new_height,
            offset_x:offset_x + new_width
        ] = thumbnail

        label = (
            f"{filename} | "
            f"R:{counts['Red']} "
            f"Y:{counts['Yellow']} "
            f"G:{counts['Green']}"
        )

        cv2.putText(
            sheet,
            label,
            (x + 5, y + image_height + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1
        )

    cv2.imwrite(str(output_path), sheet)


if __name__ == "__main__":

    project_dir = Path(__file__).resolve().parent.parent

    dataset_dir = project_dir / "dataset" / "test_images"

    results_dir = project_dir / "results" / "batch_candidates"

    results_dir.mkdir(parents=True, exist_ok=True)

    processed_results = []

    for filename, expected_states in selected_images.items():

        image_path = dataset_dir / filename

        if not image_path.exists():
            print(f"\nMissing image: {filename}")
            continue

        overlay, counts = process_image(image_path)

        # Save full-resolution result
        output_path = results_dir / f"candidates_{filename}"

        cv2.imwrite(str(output_path), overlay)

        processed_results.append(
            (filename, overlay, counts)
        )

        print(f"\nImage: {filename}")
        print(f"Expected states: {', '.join(expected_states)}")

        print(
            f"Candidates - Red: {counts['Red']}, "
            f"Yellow: {counts['Yellow']}, "
            f"Green: {counts['Green']}"
        )

    if processed_results:

        contact_sheet_path = (
            project_dir / "results" /
            "selected_candidates_contact_sheet.jpg"
        )

        create_contact_sheet(
            processed_results,
            contact_sheet_path
        )

        print("\nContact sheet saved!")
        print(contact_sheet_path)

    print("\nBatch inspection completed!")
