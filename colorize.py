import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

PROTOTXT = os.path.join(MODEL_DIR, "colorization_deploy_v2.prototxt")
MODEL = os.path.join(MODEL_DIR, "colorization_release_v2.caffemodel")
POINTS = os.path.join(MODEL_DIR, "pts_in_hull.npy")

# Check model files
for file_path in [PROTOTXT, MODEL, POINTS]:
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Model file not found: {file_path}")

# Load the pre-trained Caffe model
net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)

# Load color cluster centers
pts = np.load(POINTS)

class8 = net.getLayerId("class8_ab")
conv8 = net.getLayerId("conv8_313_rh")

pts = pts.transpose().reshape(2, 313, 1, 1)

net.getLayer(class8).blobs = [pts.astype("float32")]
net.getLayer(conv8).blobs = [
    np.full([1, 313], 2.606, dtype="float32")
]


def colorize(image):

    if image is None:
        raise ValueError("Please provide a valid image.")

    # Convert image to float format
    image = image.astype("float32") / 255.0

    # Convert BGR to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Resize image for model prediction
    resized = cv2.resize(lab, (224, 224))

    # Extract L channel
    L = cv2.split(resized)[0]
    L -= 50

    # Prepare image for neural network
    blob = cv2.dnn.blobFromImage(L)

    # Predict AB color channels
    net.setInput(blob)
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))

    # Resize predicted channels to original image dimensions
    ab = cv2.resize(
        ab,
        (image.shape[1], image.shape[0])
    )

    # Combine original L channel with predicted AB channels
    L = cv2.split(lab)[0]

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
