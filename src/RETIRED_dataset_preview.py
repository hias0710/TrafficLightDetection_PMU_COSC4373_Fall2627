
import cv2
from pathlib import Path
import math


if __name__ == "__main__":

    project_dir = Path(__file__).resolve().parent.parent

    dataset_dir = project_dir / "dataset" / "test_images"
    results_dir = project_dir / "results"

    results_dir.mkdir(exist_ok=True)

    # Find supported image files
    extensions = {".jpg", ".jpeg", ".png"}

    images = sorted(
        path for path in dataset_dir.iterdir()
        if path.suffix.lower() in extensions
    )

    if not images:
        raise FileNotFoundError("No images found!")

    # Contact sheet settings
    columns = 5
    rows = 10
    images_per_sheet = columns * rows

    thumb_width = 240
    thumb_height = 135

    for page in range(math.ceil(len(images) / images_per_sheet)):

        start = page * images_per_sheet
        page_images = images[start:start + images_per_sheet]

        sheet = 255 * (
            cv2.UMat(
                rows * (thumb_height + 30),
                columns * thumb_width,
                cv2.CV_8UC3
            ).get()
        )

        for index, image_path in enumerate(page_images):

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            thumbnail = cv2.resize(
                image,
                (thumb_width, thumb_height)
            )

            row = index // columns
            col = index % columns

            x = col * thumb_width
            y = row * (thumb_height + 30)

            sheet[
                y:y + thumb_height,
                x:x + thumb_width
            ] = thumbnail

            cv2.putText(
                sheet,
                image_path.name,
                (x + 5, y + thumb_height + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1
            )

        output_path = (
            results_dir / f"contact_sheet_{page + 1:02d}.jpg"
        )

        cv2.imwrite(str(output_path), sheet)

        print(f"Saved: {output_path.name}")

    print(f"\nTotal images: {len(images)}")
    print("Dataset preview completed!")
