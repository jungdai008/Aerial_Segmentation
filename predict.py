from pathlib import Path
import hashlib, io
import json
import numpy as np
from scipy import ndimage
from PIL import Image
from flask import request, jsonify
from tensorflow import keras

from src import config as cfg

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "models" / "model_config.json"
with open(CONFIG_PATH, "r") as f:
    model_config = json.load(f)

model_winner = model_config["model_winner"]


MODEL_PATH = BASE_DIR / 'models' / model_winner
DRONE_DIR = BASE_DIR / 'Drone Images Test'



if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Place aerial_unet.keras in the models folder.")

api_model = keras.models.load_model(MODEL_PATH, compile=False)
print('Loaded model:', MODEL_PATH)
print('Input shape:', api_model.input_shape)
print('Output shape:', api_model.output_shape)

CLASS_NAMES = cfg.CLASS_NAMES
MODEL_SIZE = cfg.IMAGE_SIZE
PIXEL_THRESHOLD = 0.5
MIN_CELLS = 3

def api_components(prob, threshold, min_cells=3):
    h, w, channels = prob.shape
    found = []

    # Skip background channel (0)
    for c in range(1, channels):
        plane = prob[..., c]
        labels, _ = ndimage.label(plane >= threshold)

        for k, region in enumerate(ndimage.find_objects(labels), 1):
            if region is None:
                continue

            ys, xs = region
            values = plane[ys, xs][labels[ys, xs] == k]

            if len(values) >= min_cells:
                found.append((
                    c - 1,
                    float(values.mean()),
                    xs.start / w,
                    ys.start / h,
                    xs.stop / w,
                    ys.stop / h
                ))

    return sorted(found, key=lambda d: -d[1])


def detect_drone(im):
    w, h = im.size
    nx, ny = (max(1, min(5, round(n / 1800))) for n in (w, h))

    rows = []

    for j in range(ny):
        for i in range(nx):
            x, y = round(i*w/nx), round(j*h/ny)
            x2, y2 = round((i+1)*w/nx), round((j+1)*h/ny)

            tile = im.crop((x, y, x2, y2)).convert('RGB')

            inp = np.asarray(
                tile.resize(
                    (MODEL_SIZE, MODEL_SIZE),
                    Image.Resampling.BILINEAR
                )
            ).astype(np.float32) / 255.0

            prob = api_model(inp[None], training=False).numpy()[0]

            for c, score, l, t, r, b in api_components(
                prob, PIXEL_THRESHOLD, MIN_CELLS
            ):
                bbox = [
                    x + int(np.floor(l * tile.width)),
                    y + int(np.floor(t * tile.height)),
                    x + int(np.ceil(r * tile.width)),
                    y + int(np.ceil(b * tile.height))
                ]

                rows.append(dict(
                    label=CLASS_NAMES[c],
                    confidence=round(score, 6),
                    bbox=bbox
                ))

    return sorted(rows, key=lambda row: -row['confidence'])


def uploaded():
    f = request.files.get('image')
    if f is None:
        raise ValueError('Send multipart field image.')
    raw = f.read()
    try:
        im = Image.open(io.BytesIO(raw), formats=['JPEG', 'PNG', 'TIFF'])
        if im.width * im.height > 50_000_000 or min(im.size) < 48:
            raise ValueError('Expected at least 48 px per side and at most 50 MP.')
        im.load()
        im = im.convert('RGB')
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Unreadable or oversized image.') from exc
    return im, hashlib.sha256(raw).hexdigest()


def image_from_json():
    data = request.get_json(silent=True) or {}
    image_name = data.get('image_path')
    if not isinstance(image_name, str) or not image_name.strip():
        raise ValueError('Send JSON with an image_path filename.')
    # Accept a filename only; prevent paths escaping the Drone Images Test folder.
    name = Path(image_name).name
    if name != image_name or name in ('.', '..'):
        raise ValueError('image_path must be a filename inside Drone Images Test.')
    image_path = DRONE_DIR / name
    if not image_path.is_file():
        raise FileNotFoundError(f'Image not found: {image_path}')
    try:
        im = Image.open(image_path)
        if im.width * im.height > 50_000_000 or min(im.size) < 48:
            raise ValueError('Expected at least 48 px per side and at most 50 MP.')
        im.load()
        return im.convert('RGB')
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Unreadable or oversized image.') from exc


def prediction():
    """Predict from JSON filename or multipart upload."""
    try:
        if request.is_json:
            im = image_from_json()
        else:
            im, _ = uploaded()
    except FileNotFoundError as exc:
        return jsonify(error=str(exc)), 404
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(prediction=detect_drone(im))
