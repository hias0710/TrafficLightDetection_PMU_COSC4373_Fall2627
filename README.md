# Smart Traffic Light Color and State Detector

A Python computer-vision project that detects traffic lights in still
images and estimates the illuminated state of each detected traffic
light as **Red**, **Yellow**, **Green**, or **Unknown**.

The system combines a pretrained YOLO object-detection model with
traditional OpenCV image-processing techniques. YOLO locates
traffic-light regions; a separate HSV color-segmentation pipeline
examines each detected region and estimates its active color.

> **Scope:** This project processes the images in `dataset/test_images`
> in batches of 50. It does not train a neural network and does not use
> the dataset's training folder. The current implementation is designed
> for still-image processing rather than continuous live video.

## Contents

-   [How it works](#how-it-works)
-   [Project structure](#project-structure)
-   [Requirements](#requirements)
-   [Installation](#installation)
-   [Dataset setup](#dataset-setup)
-   [Running the program](#running-the-program)
-   [Output](#output)
-   [Algorithms and implementation
    details](#algorithms-and-implementation-details)
-   [Configuration](#configuration)
-   [Limitations and interpretation](#limitations-and-interpretation)
-   [Troubleshooting](#troubleshooting)

## How it works

The program follows a two-stage approach:

1.  **Traffic-light detection:** A pretrained YOLO model detects objects
    belonging to the `traffic light` class and returns bounding boxes
    around them.
2.  **Traffic-light state classification:** Each detected bounding box
    is cropped from the original image. OpenCV then uses HSV color
    masks, morphological operations, and brightness filtering to
    estimate whether the traffic light is Red, Yellow, Green, or
    Unknown.

The program annotates the original image with a bounding box and a text
label. Both use a color corresponding to the estimated state.

Images are processed in batches of 50 to reduce peak memory usage. The
annotated result for each image is saved before the program proceeds
through the next batch.

## Project structure

The relevant files and folders should be arranged as follows:

``` text
TrafficLightDetector/
├── dataset/
│   └── test_images/
│       ├── image_001.jpg
│       ├── image_002.jpg
│       └── ...
├── outputs/
│   └── classified/          # Created automatically
├── src/
│   ├── traffic_light_detector.py
│   ├── state_classification.py
│   ├── segmentation.py
│   ├── morphology.py
│   └── preprocessing.py
├── yolo11n.pt               # YOLO weights; see note below
├── requirements.txt
└── README.md
```

The project may also contain retired experimental scripts. They are not
needed to run the final pipeline:

-   `batch_inspection.py`
-   `classification_test.py`
-   `contour_detection.py`
-   `crop_test.py`
-   `dataset_preview.py`
-   `housing_detection.py`
-   `local_housing_inspection.py`
-   `yolo_test.py`

`__pycache__` is generated automatically by Python and does not need to
be included in the repository.

### Required source files

  -----------------------------------------------------------------------
  File                                Responsibility
  ----------------------------------- -----------------------------------
  `traffic_light_detector.py`         Main entry point. Loads YOLO,
                                      processes the dataset in batches,
                                      calls the classifier, annotates
                                      images, and saves results.

  `state_classification.py`           Classifies the color state inside a
                                      detected traffic-light crop.

  `segmentation.py`                   Creates HSV masks for red, yellow,
                                      and green pixels.

  `morphology.py`                     Removes small mask noise and closes
                                      small gaps using morphological
                                      operations.

  `preprocessing.py`                  Provides image-loading and
                                      color-conversion helpers used by
                                      the image-processing modules.
  -----------------------------------------------------------------------

## Requirements

-   Python 3.10 or newer is recommended.
-   pip
-   The Python packages listed in `requirements.txt`
-   The pretrained YOLO weights file, `yolo11n.pt`
-   The project images in `dataset/test_images`

The model runs on the CPU by default. A CUDA-capable NVIDIA GPU is not
required.

## Installation

### 1. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd TrafficLightDetector
```

Replace `<YOUR_GITHUB_REPOSITORY_URL>` with your GitHub repository URL.

### 2. Create a virtual environment

**Windows PowerShell:**

``` powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

If PowerShell activation is unavailable, use Command Prompt:

``` bat
venv\Scripts\activate.bat
```

**macOS / Linux:**

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Ultralytics installs the dependencies needed to run YOLO, including
PyTorch. The program explicitly selects CPU execution.

### 4. Obtain the YOLO weights

The detector loads a file named `yolo11n.pt` from the project root:

``` python
model = YOLO("yolo11n.pt")
```

Ultralytics can download the weights automatically when the file is not
present locally, provided the machine has internet access.
Alternatively, place a compatible `yolo11n.pt` weights file in the
project root.

Do not rename the weights file unless you also update the model path in
`src/traffic_light_detector.py`.

## Dataset setup

Place the JPG images to be processed in:

``` text
dataset/test_images/
```

The current script searches this directory for files matching `*.jpg`,
sorts the paths, and processes all matching images it finds.

The project was developed using the 400 images in the test-image folder.
The training folder is not required by this implementation and is not
used to train or fine-tune YOLO.

If your dataset uses a different folder name or image extension, update
the dataset path or file search pattern in `traffic_light_detector.py`.

## Running the program

Run this command from the **project root**, not from inside `src`:

``` bash
python src/traffic_light_detector.py
```

The script will:

1.  Load the pretrained YOLO model.
2.  Find JPG images in `dataset/test_images`.
3.  Divide the images into batches of 50.
4.  Run YOLO on one batch.
5.  Classify each detected traffic-light crop.
6.  Draw a state-colored bounding box and label.
7.  Save each annotated image in `outputs/classified`.
8.  Release the batch results and continue to the next batch.

For 400 images, the expected number of batches is eight. The final batch
will contain fewer than 50 images if the total image count is not an
exact multiple of 50.

The console displays the current batch, image filename, number of
detected traffic lights, YOLO confidence, predicted state, and color
scores.

## Output

Annotated images are saved to:

``` text
outputs/classified/
```

The output directory is created automatically. Output filenames are the
same as their corresponding input filenames.

### Annotation colors

OpenCV uses **BGR** color ordering rather than RGB.

  Predicted state   Bounding-box and text color   OpenCV BGR value
  ----------------- ----------------------------- -------------------
  Red               Red                           `(0, 0, 255)`
  Yellow            Yellow                        `(0, 255, 255)`
  Green             Green                         `(0, 255, 0)`
  Unknown           White                         `(255, 255, 255)`

If an output image with the same filename already exists, it is
overwritten.

## Algorithms and implementation details

### 1. Object detection with YOLO

The first stage uses the pretrained `yolo11n.pt` model through the
Ultralytics Python API.

The model is asked to detect only class index `9`, which corresponds to
`traffic light` in the COCO class list. For every detection, YOLO
returns a bounding box and a confidence score.

The current prediction settings are:

  ------------------------------------------------------------------------
  Parameter                                    Value Purpose
  --------------------- ---------------------------- ---------------------
  `classes`                                    `[9]` Restricts detections
                                                     to the traffic-light
                                                     class.

  `conf`                                       `0.2` Minimum confidence
                                                     threshold for a
                                                     detection to be
                                                     retained.

  `iou`                                       `0.45` IoU threshold used by
                                                     non-maximum
                                                     suppression to handle
                                                     overlapping
                                                     detections.

  `imgsz`                                     `1600` Inference image-size
                                                     setting.

  `device`                                   `"cpu"` Runs inference on the
                                                     CPU.
  ------------------------------------------------------------------------

The bounding-box coordinates are converted to integers and clipped to
the image boundaries. This prevents invalid crop coordinates when a box
touches or extends beyond an image edge.

### 2. Extracting the traffic-light region

For each YOLO detection, the program crops the corresponding region from
the original image:

``` python
crop = image[y1:y2, x1:x2]
```

The classifier analyzes this crop rather than the entire image. This
limits color analysis to the region YOLO identified as a traffic light.

### 3. Converting the crop to HSV

The crop is converted from OpenCV's BGR representation to HSV:

``` python
hsv_image = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
```

HSV represents an image using:

-   **Hue:** the color family.
-   **Saturation:** the intensity or purity of the color.
-   **Value:** the brightness.

HSV is useful because color masks can be defined primarily by hue while
also applying minimum saturation and brightness thresholds.

### 4. Color segmentation

The `segmentation.py` module creates binary masks using `cv2.inRange()`.

The current HSV ranges are:

  Color           Lower HSV bound   Upper HSV bound
  --------------- ----------------- -------------------
  Red (range 1)   `[0, 80, 60]`     `[10, 255, 255]`
  Red (range 2)   `[170, 80, 60]`   `[179, 255, 255]`
  Yellow          `[15, 80, 60]`    `[34, 255, 255]`
  Green           `[35, 80, 60]`    `[90, 255, 255]`

Red uses two hue ranges because red appears at both ends of OpenCV's HSV
hue scale. The two red masks are combined into one mask.

Each mask is a binary image: pixels within the corresponding HSV range
are selected, while other pixels are excluded.

### 5. Morphological noise reduction

The `morphology.py` module cleans each color mask using a 3 × 3
elliptical structuring element.

It applies two operations:

1.  **Opening:** erosion followed by dilation. This helps remove small
    isolated foreground regions.
2.  **Closing:** dilation followed by erosion. This helps fill small
    gaps and connect nearby foreground regions.

The operations are applied once each. They reduce some segmentation
noise, but do not guarantee that every remaining pixel belongs to an
illuminated traffic-light lamp.

### 6. Brightness filtering

A color can appear in a traffic-light housing even when that lamp is not
illuminated. To give preference to brighter pixels, the classifier
creates a separate brightness mask:

``` python
brightness_mask = cv2.inRange(
    hsv_image,
    np.array([0, 80, 160]),
    np.array([179, 255, 255])
)
```

This selects pixels with saturation of at least 80 and value
(brightness) of at least 160.

The classifier intersects this mask with each cleaned color mask. It
then counts the remaining pixels for each color using
`cv2.countNonZero()`.

### 7. State decision

The number of selected bright pixels becomes the score for each color:

-   Red score
-   Yellow score
-   Green score

The classifier selects the color with the highest score, subject to two
safeguards:

-   **Minimum evidence:** if the highest score is below 3 pixels, the
    result is `Unknown`.
-   **Ambiguity check:** if the second-highest score is at least 80% of
    the highest score, the result is `Unknown`.

Otherwise, the highest-scoring color is returned.

These rules are heuristic thresholds. They are not probabilities or
calibrated confidence scores. For example, a score of 100 does not mean
that the classifier is 100% confident.

### 8. Annotation and saving

The main program draws the bounding box and writes a label containing
the predicted state and YOLO detection confidence.

The annotation color is selected from the predicted state. The completed
image is then saved in `outputs/classified`.

### 9. Batch processing

Instead of sending the entire dataset to YOLO in one prediction call,
the program slices the sorted image list into groups of 50:

``` python
for batch_start in range(0, total_images, BATCH_SIZE):
    batch_paths = image_paths[batch_start:batch_start + BATCH_SIZE]
```

YOLO processes one group at a time. The program saves the results for
that group, deletes the batch's `results` reference, and then proceeds
to the next group.

Batching reduces the number of images submitted in a single inference
call and can lower peak memory usage. Actual memory consumption still
depends on image dimensions, model behavior, and the machine's available
resources.

## Configuration

The main settings can be changed in `src/traffic_light_detector.py`:

-   **Batch size:** change `BATCH_SIZE = 50` to use smaller or larger
    batches.
-   **Dataset location:** change the `dataset_path` definition.
-   **Output location:** change `output_path`.
-   **YOLO confidence threshold:** change `conf=0.2`.
-   **YOLO inference size:** change `imgsz=1600`.

The HSV ranges, brightness threshold, minimum pixel score, and ambiguity
ratio are defined in `segmentation.py` and `state_classification.py`,
respectively.

Changing these values may affect detection or classification results.
Record any changes when reporting experimental results.

## Limitations and interpretation

-   **Heuristic color classification:** the state classifier uses fixed
    HSV thresholds and pixel counts. It is not a trained
    state-recognition model.
-   **Lighting conditions:** shadows, reflections, glare, weather,
    exposure, and camera differences can affect HSV segmentation.
-   **Small or distant traffic lights:** a small crop may contain too
    few useful pixels to classify reliably.
-   **Partially visible traffic lights:** occlusion, unusual viewing
    angles, or cropped lamps can reduce reliability.
-   **Detection errors:** the state classifier only runs on regions
    detected by YOLO. A missed traffic light cannot be classified by the
    second stage.
-   **Unknown is intentional:** it indicates insufficient or ambiguous
    color evidence under the current rules; it is not an additional
    traffic-light color.
-   **No training or fine-tuning:** the YOLO model is pretrained and
    used for inference only.
-   **Still-image evaluation:** the current implementation processes
    image files. It does not implement video-stream capture or temporal
    tracking.

The output should therefore be interpreted as an estimated traffic-light
state, not a guaranteed ground-truth label. For an academic evaluation,
detection performance and state-classification performance should be
assessed separately using manually verified ground-truth annotations. Do
not treat YOLO confidence as the confidence of the color classifier.

## Troubleshooting

### `ModuleNotFoundError`

Make sure the virtual environment is activated and dependencies have
been installed:

``` bash
pip install -r requirements.txt
```

Run the program from the project root:

``` bash
python src/traffic_light_detector.py
```

### Dataset folder not found or no JPG images found

Check that the images are located in:

``` text
dataset/test_images/
```

The current script searches for lowercase `.jpg` files. If your files
use another extension, update the glob pattern in
`traffic_light_detector.py`.

### YOLO weights cannot be found or downloaded

Check that `yolo11n.pt` is in the project root, or allow Ultralytics to
download it when the program first loads the model. An internet
connection may be needed for the initial download.

### Memory usage is still high

Reduce `BATCH_SIZE` from 50 to 25 or 10. This reduces the number of
images submitted in each prediction call, although it may increase total
processing time.

### Existing output images are replaced

The program saves using the original image filename. Back up the output
directory first if you need to preserve an earlier run.

## Acknowledgements

-   [Ultralytics YOLO](https://docs.ultralytics.com/) for the pretrained
    object-detection model and inference API.
-   [OpenCV](https://opencv.org/) for image loading, HSV conversion,
    color segmentation, morphological operations, and image annotation.
