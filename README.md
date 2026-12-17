# MNIST MLP Classifier (IDX Binary Loader)

A modular **Multi-Layer Perceptron (MLP)** implementation using `scikit-learn` and `NumPy` to classify handwritten digits (`0–9`) from the MNIST dataset by reading raw `.idx` binary files (plain or `.gz` compressed) without relying on pre-built dataset loaders.

## Project Structure

- `MNIST MLP Classifier.ipynb` — Loads raw IDX files, normalizes pixel values to `[0, 1]`, splits train/validation/test sets, trains an MLP (`64, 32, 16` hidden units, ReLU, Adam), evaluates accuracy, and saves visual outputs.
- `assets/` — Generated plots and sample visualizations displayed in this README.
- `requirements.txt` — Python dependencies required to run the project.
- `.gitignore` — Excludes local environments, caches, and raw dataset binaries.

## Dataset Setup

Place the MNIST IDX files (`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, and `t10k-labels-idx1-ubyte.gz` — or their unpacked `.idx` equivalents) in a local `images/` directory, or point to them using the `MNIST_IMAGES_DIR` environment variable. Raw dataset files are excluded from version control.

## Model Architecture & Results

- **Input:** Flattened `28×28` grayscale images (`784` features), normalized to `[0, 1]`
- **Hidden Layers:** `(64, 32, 16)` neurons with `ReLU` activation
- **Optimizer:** `Adam` (`learning_rate_init=0.001`, `batch_size=32`, `max_iter=20`)
- **Evaluation:** `~97.0%` validation accuracy | `~97.2%` test accuracy

## Visualizations

### Sample Digit
![MNIST Sample Digit](assets/sample_digit.png)

### Training Curves
![Training Loss and Validation Accuracy](assets/training_curves.png)