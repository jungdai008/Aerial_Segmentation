# Aerial Image Detection and Mapping API

This project provides an API for detecting objects in aerial/drone images and displaying the results on an interactive satellite map.

The API exposes three endpoints:

- `POST /predict` – runs object/segmentation prediction on an uploaded image and returns the prediction results.
- `POST /map` – processes an uploaded image and returns an interactive map showing the image and detected objects.
- `GET /health` – checks whether the API is running and reports the loaded model and available prediction routes.

## Getting Started

### 1. Download the repository

Clone the repository and move into the project directory:

```bash
git clone <repository-url>
cd <repository-folder>
```

Alternatively, download the repository as a ZIP file, extract it, and open a terminal in the project folder.

### 2. Check the project files

Make sure the project contains the following files and folders:

```text
project-folder/
├── server.py
├── requirements.txt
├── deep_learning.ipynb
├── predict.py
├── map.py
├── models/
└── ...
```

The notebook and Python modules may be organized in subfolders in your repository. The paths used by `server.py`, `predict.py`, and `map.py` must match the actual project structure.

### 3. Start the application

Run:

```bash
python3 server.py
```

You do not need to create or activate the virtual environment manually. The startup script is designed to prepare the environment and run the notebook before starting the API.

## What Happens When You Run `server.py`?

The startup process is designed to run in the following order:

1. **Virtual environment setup** – checks for a project-level `venv` folder. If it does not exist, Python creates it.
2. **Dependency installation** – reads `requirements.txt` and installs the listed Python packages into the virtual environment. The script also installs `ipykernel`, `jupyter`, and `nbconvert` for notebook execution.
3. **Jupyter kernel setup** – registers the virtual environment as a Jupyter kernel named `aerial_local_api` (display name: `Python (Aerial API)`).
4. **Notebook execution** – automatically executes `deep_learning.ipynb` using the virtual environment's Python kernel. The notebook prepares/trains and evaluates the available segmentation models according to its code.
5. **Winner model selection** – the notebook compares the evaluated models and selects the best-performing model based on its validation results. It should save the winning model and the model-selection information in the location expected by `predict.py`.
6. **API startup** – after the notebook completes successfully, `server.py` imports the prediction and mapping functions and starts the Flask API on `http://127.0.0.1:5000`.

The selected model is then used by `predict.py` for the `/predict` and `/map` API workflows. The exact model filename and configuration-file format depend on the save/load implementation in the notebook and `predict.py`; those must agree.

On later runs, the existing `venv` is reused. The startup script installs/checks the dependencies again and executes the notebook again before starting the API.

## Using the API

The prediction and mapping endpoints accept an image upload using a multipart form field named `image`.

### Prediction endpoint

```text
POST http://127.0.0.1:5000/predict
```

Example using `curl`:

```bash
curl -X POST -F "image=@path/to/drone_image.jpg" http://127.0.0.1:5000/predict
```

The endpoint returns the prediction response as JSON.

### Map endpoint

```text
POST http://127.0.0.1:5000/map
```

Example using `curl`:

```bash
curl -X POST -F "image=@path/to/drone_image.jpg" http://127.0.0.1:5000/map
```

The endpoint returns the generated interactive map as HTML. Open the response in a browser or save the returned HTML to a file to view it.

### Health endpoint

Open this address in a browser:

```text
http://127.0.0.1:5000/health
```

It returns the API status, the loaded model filename, and the available prediction routes.

## Important Notes

- Run `python3 server.py` from the project directory, or ensure the paths in the script correctly point to the project files.
- Keep `requirements.txt` up to date with all packages imported by the notebook and API modules.
- The notebook must save the selected winner model to the path and filename expected by `predict.py`.
- `predict.py` must load that saved winner model rather than a hard-coded model that may not be the selected winner.
- The notebook must finish successfully before the Flask API can start. If notebook execution fails, `server.py` stops and reports the error.
- The Flask development server in this setup is intended for local testing, not production deployment.

## Troubleshooting

**The notebook fails with “No such kernel”:** The startup script registers the kernel in the virtual environment before executing the notebook. Check that `ipykernel`, `jupyter`, and `nbconvert` install successfully.

**A dependency is missing:** Add the package to `requirements.txt` and run `python3 server.py` again.

**The API cannot find the winner model:** Check that the notebook saves the model and its configuration to the exact location that `predict.py` reads.

**Port 5000 is already in use:** Stop the other process using port 5000, then run `python3 server.py` again.
