# 🐱🐶 Cats vs Dogs Classification

A Convolutional Neural Network (CNN) built from scratch to classify images as either a cat or a dog, trained on the Kaggle Cats vs Dogs dataset.

## Overview

This project implements an image classification pipeline using a custom CNN architecture (no pre-trained/transfer learning models) in TensorFlow/Keras. The goal was to learn and apply core deep learning concepts — convolution, batch normalization, pooling, and regularization — by building the model layer by layer rather than fine-tuning an existing network.

## Dataset

- **Source:** [Kaggle Cats vs Dogs dataset](https://www.kaggle.com/c/dogs-vs-cats)
- **Classes:** Cat, Dog
- **Task:** Binary image classification
- **Input size:** 256x256x3

## Model Architecture

Built from scratch using Keras `Sequential` API — no transfer learning:

```
Conv2D(32, 3x3) → BatchNormalization → MaxPooling2D
Conv2D(64, 3x3) → BatchNormalization → MaxPooling2D
Conv2D(128, 3x3) → BatchNormalization → MaxPooling2D
Flatten
Dense(128, relu) → Dropout(0.1)
Dense(64, relu) → Dropout(0.1)
Dense(1, sigmoid)
```

- **Loss:** Binary crossentropy
- **Optimizer:** Adam
- **Epochs:** 10

## Results

| Metric | Value |
|---|---|
| Training Accuracy | 96.15% |
| Validation Accuracy | 81.26% |
| Training Loss | 0.1066 |
| Validation Loss | 0.7788 |

### Observations

Training accuracy climbed steadily to 96%, but validation accuracy plateaued around 80-82% and validation loss started rising again after epoch 6 — a clear sign of overfitting. This is likely because the model has no data augmentation or early stopping to prevent it from memorizing the training set. Adding either (or both) would probably close the gap between training and validation performance.

## How to Run

1. Open `Cats_vs_Dogs_Classification.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Download the dataset from Kaggle (or mount it via Kaggle API in the notebook)
3. Run all cells in order — the notebook handles preprocessing, training, and evaluation
4. (Optional) Upload your own cat/dog image to test predictions at the end

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy, Matplotlib
- Google Colab (GPU runtime)

## Future Improvements

- Add data augmentation (rotation, flip, zoom) to reduce overfitting
- Add early stopping / model checkpointing based on validation loss
- Try transfer learning (MobileNetV2, ResNet50) and compare accuracy vs. this from-scratch model
- Add a simple Streamlit/Gradio demo for live predictions

## Author

**Pankaj** — [GitHub](https://github.com/pankajiam)
