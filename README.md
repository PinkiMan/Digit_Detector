# Real-Time Digit Classifier

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Weights & Biases](https://img.shields.io/badge/Weights_&_Biases-FFBE00?style=for-the-badge&logo=WeightsAndBiases&logoColor=white)](https://wandb.ai/)
[![CustomTkinter](https://img.shields.io/badge/CustomTkinter-1f2937?style=for-the-badge&logo=python&logoColor=blue)](https://github.com/TomSchimansky/CustomTkinter)

An end-to-end machine learning project. It bridges the gap between training a Convolutional Neural Network (CNN) and deploying it into a modern, borderless desktop app for real-time classification.

![Demo](data/imgs/screen_shot.png)

## Why this project stands out

While training a model on the MNIST dataset is a common starting point, this repository focuses on the **engineering and deployment aspects** that make an application ready:

1. **Domain-Specific Augmentation:** Human mouse-drawing introduces variations not present in the perfectly centered MNIST dataset. The training pipeline utilizes `RandomAffine` (translation, scaling, and rotation) instead of noise/color jittering, forcing the model to generalize to off-center and differently sized strokes.
2. **Modern GUI:** No default window borders. The app features a custom-built, rounded, borderless UI using `CustomTkinter` with smooth custom drag logic and real-time inference (the model predicts continuously as you draw).
3. **Professional Training Pipeline:** Includes automated checkpointing, dynamic learning rate scheduling (`ReduceLROnPlateau`), and robust experiment tracking with both **TensorBoard** and **Weights & Biases (W&B)**.

## Features

* **Real-time Classification:** Zero-lag predictions updated on every mouse motion event.
* **Confidence Tracking:** Dynamic UI elements (colors and progress bars) that react to the model's Softmax confidence distribution.
* **Clean OOP Architecture:** Highly modular codebase separated into model architecture, training lifecycle, execution scripts, and UI.
* **Tqdm Integrations:** Clean, synchronized console outputs during training without buffer overlap.

## 📁 Project Structure

```text
digit_classification/
├── data/                  # Auto-generated (datasets, models, logs)
├── src/
│   ├── app.py             # GUI and real-time classification
│   ├── model.py           # CNN architecture definition
│   ├── train.py           # Configuration and training script entry point
│   └── trainer.py         # PyTorchTrainer class (training loop, W&B, checkpoints)
├── requirements.txt
└── README.md
```

---

## Quick Start
### 1. Install Dependencies
Ensure you have Python 3.12+ installed. It is recommended to use a virtual environment.

```
pip install -r requirements.txt
```

### 2. Train the Model
Run the training pipeline. The script will automatically download the dataset, initialize Weights & Biases, and save the best model weights into data/model/mnist_cnn.pth.

```
python src/train.py
```

### 3. Run the Application
Launch the real-time drawing dashboard:

```
python src/app.py
```

---

## Model Architecture
The network is a lightweight PyTorch CNN designed for fast CPU/GPU inference:
- Feature Extractor: 2x Convolutional Blocks (Conv2d -> ReLU -> MaxPool2d) mapping 1 channel to 32 channels.
- Classifier: Fully Connected network flattening the feature maps into a 128-neuron hidden layer, outputting 10 class logits.

## Experiment Tracking
All training runs are automatically logged. You can view the loss curves and accuracy metrics locally using TensorBoard:

```
tensorboard --logdir data/runs
```
Or view your rich dashboards in the cloud via your Weights & Biases account.
