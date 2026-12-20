import subprocess
import sys
from pathlib import Path
import venv


BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / "venv"
REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"
NOTEBOOK_PATH = BASE_DIR / "deep_learning.ipynb"
KERNEL_NAME = "aerial_local_api"

# 1. Create virtual environment if it does not exist
VENV_PYTHON = VENV_DIR / "bin" / "python"
if not VENV_PYTHON.exists():
    print("Creating virtual environment...")
    venv.EnvBuilder(with_pip=True).create(VENV_DIR)
else:
    print("Virtual environment already exists.")

# 2. Install requirements
if not REQUIREMENTS_PATH.exists():
    raise FileNotFoundError(f"Requirements file not found: {REQUIREMENTS_PATH}")

print("Installing dependencies from requirement.txt...")
subprocess.check_call([
    str(VENV_PYTHON), "-m", "pip", "install", "--upgrade", "pip"
])
subprocess.check_call([
    str(VENV_PYTHON), "-m", "pip", "install", "-r", str(REQUIREMENTS_PATH)
])

# Restart server.py using the virtual environment Python
if sys.prefix != str(VENV_DIR):
    subprocess.check_call([str(VENV_PYTHON), str(Path(__file__).resolve())])
    sys.exit()

# 3. Install Jupyter and register the virtual environment as a kernel
print("Setting up Jupyter kernel...")
subprocess.check_call([
    str(VENV_PYTHON), "-m", "pip", "install", "ipykernel", "jupyter", "nbconvert", "flask"
])
subprocess.check_call([
    str(VENV_PYTHON), "-m", "ipykernel", "install",
    "--sys-prefix",
    "--name", KERNEL_NAME,
    "--display-name", "Python (Aerial API)"
])

# 4. Execute notebook using the virtual environment kernel
print("Executing model evaluation notebook...")
subprocess.check_call([
    str(VENV_PYTHON), "-m", "jupyter", "nbconvert",
    "--to", "notebook",
    "--execute",
    str(NOTEBOOK_PATH),
    "--output", "executed_notebook.ipynb",
    "--output-dir", str(BASE_DIR),
    "--ExecutePreprocessor.timeout=-1",
    f"--ExecutePreprocessor.kernel_name={KERNEL_NAME}"
], cwd=BASE_DIR)

print("Notebook execution completed.")




from flask import Flask, jsonify



from predict import prediction, MODEL_PATH
from map import map_image

app = Flask('aerial_api')
app.config['MAX_CONTENT_LENGTH'] = 40 * 1024**2

@app.errorhandler(413)
def too_large(error):
    return jsonify(error='Upload exceeds 40 MiB'), 413


@app.post('/predict')
def predict_route():
    return prediction()


@app.post('/map')
def map_route():
    return map_image()


@app.get('/health')
def health():
    return jsonify(status='ok', model=str(MODEL_PATH.name), routes=['/predict', '/map'])


if __name__ == '__main__':
    # Use the Flask development server for local testing.
    app.run(host='127.0.0.1', port=5000, debug=False)
