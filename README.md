# 🦴 Machine Vision & CNN Final Project — Femur X-Ray Segmentation

A deep learning **semantic segmentation** project for automatically segmenting femur structures from knee X-ray images using a **UNet** architecture implemented in PyTorch.

## 📌 Overview

This final project applies Convolutional Neural Networks (CNNs) to medical image segmentation. A custom UNet model is trained to precisely delineate femur bones in X-ray images, with applications in orthopedic diagnosis and surgical planning.

## 📁 Project Structure

```
machine_vision_and_cnn_final_project/
├── main.py          # Entry point for training
├── model.py         # Configurable UNet encoder/decoder implementation
├── trainer.py       # Training loop (BCE + Dice losses) with checkpointing
├── dataset.py       # Knee_dataset class with mask handling
├── evaluate.py      # Loads checkpoint, reports metrics, saves Dice chart
├── predict.py       # Inference helper for unlabeled data
├── pth_fix.py       # Rebuilds CSV train/val/test splits from data folders
├── args.py          # Argument parser for training configuration
├── utils.py         # Helper utilities
├── data/            # Raw X-ray images, masks, CSV splits, evaluation output
├── session/         # Training checkpoints
└── predictions/     # Model predictions on test data
```

## 🚀 Features

- **UNet Architecture** — Encoder-decoder with skip connections for precise segmentation
- **Dual Loss Function** — Combined Binary Cross-Entropy (BCE) + Dice loss
- **5-Fold Validation** — Stratified cross-validation for robust evaluation
- **Checkpointing** — Saves best model weights during training
- **Dice Score Metrics** — Per-class evaluation with visualization charts
- **Medical Imaging** — Trained on knee X-ray datasets

## 🛠️ Tech Stack

- **Python** — Core language
- **PyTorch** — Deep learning framework
- **torchvision** — Image transforms
- **OpenCV** — Image I/O and preprocessing
- **Pandas** — CSV dataset management
- **Matplotlib** — Evaluation plots

## 🏃 Getting Started

```bash
# Clone the repository
git clone https://github.com/1avishek/machine-vision-cnn-final.git
cd machine-vision-cnn-final

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install torch torchvision pandas opencv-python matplotlib

# Prepare dataset splits
python3 pth_fix.py

# Train the model
python3 main.py

# Evaluate trained model
python3 evaluate.py
```

## 📊 Results

The UNet model is evaluated using Dice score per class, with results saved as a bar chart in `data/`. Training checkpoints are saved to `session/` with the best validation Dice score.

## 🧠 Architecture

```
Input X-ray Image
       ↓
[Encoder: Conv → MaxPool × 4]
       ↓
[Bottleneck]
       ↓
[Decoder: UpConv + Skip Connections × 4]
       ↓
Segmentation Mask Output
```

## 📄 License

MIT License
