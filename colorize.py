import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

PROTOTXT = os.path.join(
    MODEL_DIR, "colorization_deploy_v2.prototxt"
)

MODEL = os.path.join(
    MODEL_DIR, "colorization_release_v2.caffemodel"
)

POINTS = os.path.join(
    MODEL_DIR, "pts_in_hull.npy"
)


required_files = [PROTOTXT, MODEL, POINTS]

for file_path in required_files:
    if not os.path.isfile(file_path):
        raise FileNotFoundError(
            f"Required model file not found: {file_path}"
        )

    if os.path.getsize(file_path) == 0:
        raise ValueError(
            f"Model file is empty: {file_path}"
        )


try:
    net = cv2.dnn.readNetFromCaffe(
        PROTOTXT,
        MODEL
    )

    pts = np.load(POINTS)

    # Load cluster centers
    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")

    pts = pts.transpose().reshape(2, 313, 1, 1)

    net.getLayer(class8).blobs = [
        pts.astype("float32")
    ]

    net.getLayer(conv8).blobs = [
        np.full([1, 313], 2.606, dtype="float32")
    ]

except Exception as e:
    raise RuntimeError(
        f"Failed to load colorization model: {str(e)}"
    )


def colorize(image):

    if image is None:
        raise ValueError("Input image is empty.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Input must be a NumPy image array.")

    # Handle grayscale images
    if len(image.shape) == 2:
        image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR
        )

    # Handle images with alpha channel
    elif len(image.shape) == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGRA2BGR
        )

    elif len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Unsupported image format.")

    # Convert image to float
    image = image.astype("float32") / 255.0

    # Convert BGR to LAB
    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    # Resize LAB image
    resized = cv2.resize(
        lab,
        (224, 224)
    )

    # Extract L channel
    L = cv2.split(resized)[0]

    # Mean subtraction
    L -= 50

    # Prepare input blob
    blob = cv2.dnn.blobFromImage(L)

    # Predict color channels
    net.setInput(blob)

    ab = net.forward()[0, :, :, :].transpose(
        (1, 2, 0)
    )

    # Resize predicted channels
    ab = cv2.resize(
        ab,
        (image.shape[1], image.shape[0])
    )

    # Get original L channel
    L = cv2.split(lab)[0]

    # Combine L and AB channels
    colorized = np.concatenate(
        (L[:, :, np.newaxis], ab),
        axis=2
    )

    # Convert LAB back to BGR
    colorized = cv2.cvtColor(
        colorized,
        cv2.COLOR_LAB2BGR
    )

    # Convert to 8-bit image
    colorized = np.clip(
        colorized * 255,
        0,
        255
    ).astype("uint8")

    return colorized
