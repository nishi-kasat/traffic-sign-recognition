# German Traffic Sign Recognition Benchmark

## Technical Overview

A single-notebook computer vision project comparing traditional machine learning and deep learning approaches for multi-class traffic sign classification on the GTSRB (German Traffic Sign Recognition Benchmark) dataset. The project trains and evaluates SVM classifiers on raw pixel values, SVM classifiers on HOG (Histogram of Oriented Gradients) features, and a CNN, then measures the effect of a center-crop preprocessing step on CNN performance.

## Problem Statement

Traffic sign classification requires distinguishing between 43 visually similar sign categories under varying image quality, scale, and framing. The project investigates how much feature representation (raw pixels vs. handcrafted HOG features vs. learned CNN features) and input preprocessing (uncropped vs. center-cropped images) affect classification accuracy.

## Proposed Solution

The notebook implements and benchmarks four configurations against each other:
- An SVM baseline trained directly on flattened raw pixel arrays
- An SVM trained on HOG features extracted from the same images, to isolate the effect of handcrafted feature engineering
- A CNN trained end-to-end on the raw images, to compare automatic feature learning against the SVM approaches
- The same trained CNN re-evaluated on a center-cropped ("SAM-like") version of the test set, to measure the effect of region-focused preprocessing

## Key Features

- GTSRB dataset loading via `torchvision.datasets.GTSRB`
- Raw-pixel feature extraction for baseline SVM
- HOG feature extraction (`skimage.feature.hog`, 9 orientations, 8x8 pixels per cell, 2x2 cells per block) for the improved SVM
- A custom CNN (two conv-ReLU-maxpool blocks followed by two fully connected layers) trained with Adam and cross-entropy loss
- A center-crop preprocessing function (crops the central 80% of each image) with a custom PyTorch `Dataset`/`DataLoader` to re-evaluate the CNN on cropped inputs
- Side-by-side accuracy comparison across all four configurations, plus qualitative visualization of sample predictions

## Technology Stack

- Python
- PyTorch / torchvision (CNN model, GTSRB dataset loading, data pipeline)
- scikit-learn (`SVC`, `accuracy_score`)
- scikit-image (`hog` feature extraction)
- OpenCV (image conversion and resizing)
- NumPy
- Matplotlib (visualization)

Note: the notebook's setup cell also installs `ultralytics` and `segment-anything`, but neither package is actually used anywhere in the executed code — the "SAM-like" preprocessing is a simple center-crop, not a Segment Anything Model call.

## Methodology

### Dataset
The German Traffic Sign Recognition Benchmark (GTSRB) dataset, downloaded automatically via `torchvision.datasets.GTSRB`. The notebook's executed run reports a training set of 26,640 images and a test set of 12,630 images, spanning 43 traffic sign classes.

### Preprocessing
- All images are resized to 32x32 and converted to tensors via `torchvision.transforms`.
- For SVM input, images are flattened into 1D raw-pixel vectors.
- For the cropped-CNN evaluation, each test image is center-cropped to its central 80% (10% trimmed from each edge) and resized back to 32x32.

### Feature Engineering
HOG (Histogram of Oriented Gradients) features are extracted from grayscale versions of each image using 9 orientation bins, 8x8 pixel cells, and 2x2 cell blocks, intended to capture edge and shape structure more compactly than raw pixels.

### Model Architectures Compared
- **SVM (raw pixels)**: linear-kernel `SVC` trained directly on flattened pixel arrays.
- **SVM (HOG features)**: linear-kernel `SVC` trained on the extracted HOG feature vectors.
- **CNN**: two convolutional blocks (Conv2d(3→32) → ReLU → MaxPool, Conv2d(32→64) → ReLU → MaxPool) followed by a flatten and two fully connected layers (64*6*6 → 128 → 43 classes), trained for 5 epochs with Adam (lr=0.001) and cross-entropy loss.

### Experimental Comparison Approach
Each model/configuration is trained (or reused, in the CNN-crop case) and evaluated on the same held-out GTSRB test split, with accuracy computed via `sklearn.metrics.accuracy_score` (SVMs) or manual correct/total counting (CNN). Results are printed side by side for direct comparison, and a handful of sample predictions are visualized qualitatively.

## Installation

```bash
git clone https://github.com/nishi-kasat/traffic-sign-recognition-benchmark
cd traffic-sign-recognition-benchmark
pip install torch torchvision scikit-learn scikit-image opencv-python matplotlib numpy
```

The notebook downloads the GTSRB dataset automatically on first run via `torchvision.datasets.GTSRB(download=True)`; no manual dataset setup is required.

## Usage

Open and run `German_Traffic_Sign_Recognition_Benchmark.ipynb` top to bottom (e.g. in Jupyter or Google Colab). The notebook is organized into sequential sections: environment setup, data loading/preprocessing, raw-pixel and HOG feature extraction, SVM training, CNN definition/training, CNN evaluation, center-crop preprocessing and re-evaluation, and a final results comparison with sample-prediction visualization.

## Evaluation and Results

From the notebook's recorded execution output, on the GTSRB test set (12,630 images):

| Model | Test Accuracy |
|---|---|
| SVM (raw pixels) | 78.44% |
| SVM (HOG features) | 80.54% |
| CNN (uncropped test images) | 87.75% |
| CNN (center-cropped test images) | 71.31% |

Observations from these recorded results:
- HOG features improved the SVM's accuracy over raw pixels by about 2.1 percentage points.
- The CNN outperformed both SVM variants on the uncropped test set.
- Center-cropping the test images before evaluation *reduced* the CNN's accuracy substantially (from 87.75% to 71.31%), since the model was trained on uncropped images and the crop changes the scale/framing it saw during training — a result worth noting explicitly since it runs counter to the preprocessing step's stated goal of "improving feature relevance."
- A separate 5-sample qualitative check reported 80% accuracy, consistent with (though too small a sample to be representative of) the full CNN test accuracy above.

## Limitations

- Only one CNN architecture and one hyperparameter configuration (5 epochs, Adam, lr=0.001) was evaluated; no architecture search, cross-validation, or hyperparameter tuning was performed.
- The SVM models use a single linear kernel configuration; other kernels or hyperparameters (e.g. `C`, `gamma`) were not explored.
- The center-crop preprocessing was applied only at evaluation time on a model trained on uncropped images, rather than training a model on cropped images from scratch — this likely explains the accuracy drop and limits what can be concluded about center-cropping as a preprocessing strategy in general.
- The "SAM-like" label for the center-crop step is a naming choice in the notebook; no Segment Anything Model (or `ultralytics`/`segment-anything` package, despite being installed) is actually used for the crop.
- No confusion matrix, per-class precision/recall, or other fine-grained error analysis is included — only overall accuracy is reported.
- Results come from a single run with no reported random-seed control, so exact numbers may vary slightly between runs.

## Future Scope

- Train a CNN on center-cropped images from scratch (rather than evaluating a model trained on uncropped data) to properly assess the value of region-focused preprocessing.
- Replace the heuristic center-crop with an actual Segment Anything Model (SAM) pass, since the `segment-anything` dependency is already installed but unused.
- Add per-class metrics (precision, recall, F1, confusion matrix) to identify which sign classes are hardest to classify and for which approaches.
- Experiment with non-linear SVM kernels, deeper/alternative CNN architectures, and data augmentation to improve accuracy further.
- Add automated tests and a scripted (non-notebook) entry point to make the pipeline easier to reproduce and integrate into CI.
