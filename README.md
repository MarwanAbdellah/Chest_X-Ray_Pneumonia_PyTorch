# 🩻 Chest X-Ray Pneumonia Detection with PyTorch

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-orange.svg)]()
[![torchvision](https://img.shields.io/badge/torchvision-0.16-orange.svg)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-teal.svg)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Chest X-Ray Pneumonia Detection with PyTorch** is a deep learning project that classifies chest X-ray images as **PNEUMONIA** or **NORMAL** using four CNN architectures - **AlexNet**, **DenseNet**, **EfficientNet**, and **ResNet** - trained on the public Kaggle Chest X-Ray dataset. Each model is adapted for single-channel grayscale input, fine-tuned on ImageNet weights, and served through a **FastAPI** deployment API with per-model prediction endpoints.

---

## ✨ Key Features

### 🎯 1. Four CNN Architectures
- **AlexNet**, **DenseNet (densenet201)**, **EfficientNet**, and **ResNet (ResNet50)**.
- Each model trained and evaluated independently in its own folder and notebook.

### ⚡ 2. Grayscale Input Adaptation
- First convolution layer replaced with a single-channel (`1 → 64`) convolution to accept grayscale chest X-rays.
- Final classifier head replaced with a 2-class output layer.

### 🔍 3. Pretrained Weights & Label Encoding
- ImageNet-pretrained weights fine-tuned for binary classification.
- Predictions decoded from indices to class names via a shared `label_encoder.pkl` (joblib).

### 📊 4. End-to-End Data Pipeline Notebooks
- `notebooks/Preprocessing/` - data resizing, augmentation, and label encoding.
- `notebooks/Training/` - loading data and training each architecture.

### ⚡ 5. FastAPI Deployment API
- Four endpoints: `/predict_alexnet/`, `/predict_densenet/`, `/predict_efficient_net/`, `/predict_resnet/`.
- Accepts base64-encoded images and returns the predicted class.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Chest X-Ray Image] --> B[Resize 224x224 Grayscale]
    B --> C[AlexNet / DenseNet / EfficientNet / ResNet]
    C --> D[Softmax argmax]
    D --> E[Label Encoder joblib]
    E --> F[PNEUMONIA / NORMAL]
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Deep Learning**: PyTorch 2.1, torchvision 0.16
- **Model Architectures**: AlexNet, DenseNet-201, EfficientNet, ResNet-50 (ImageNet-pretrained)

### Data & Processing
- **Image Processing**: Pillow 10.1.0
- **Preprocessing**: Data resizing, data augmentation, label encoding notebooks

### API / Interface
- **Web API**: FastAPI 0.104.1 + Uvicorn 0.24.0
- **Utilities**: scikit-learn 1.3.2, joblib 1.3.2, pydantic 2.5.1

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.x**
- **Dataset**: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) - download from Kaggle and place it in the project.

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/Chest_X-Ray_Pneumonia_PyTorch.git
cd Chest_X-Ray_Pneumonia_PyTorch
```

### 2. (Optional) Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # For Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train & Evaluate a Model
Training and evaluation are driven by the Jupyter notebooks (one per architecture):
```bash
# Data preparation notebooks
# notebooks/Preprocessing/Data_Resizing.ipynb
# notebooks/Preprocessing/Data_Augmentation.ipynb
# notebooks/Preprocessing/label_encoder.ipynb

# Training notebooks
# notebooks/Training/Resnet.ipynb     (or Alexnet / Densenet / Efficient_net)
```

### 5. Run Inference
```bash
python Alexnet/Inference_alexnet.py      # AlexNet inference
python Resnet/Inference_resnet.py        # ResNet inference
```

### 6. Deployment API
```bash
uvicorn Deployment:app --reload
```
Open your browser at **http://127.0.0.1:8000/docs** and POST a base64-encoded image to any of the four `/predict_*` endpoints.

---

## 🧪 Testing & Verification

No automated test suite is included; verify the pipeline as follows:

- **Training**: review accuracy/loss curves and confusion matrices in the training notebooks.
- **Inference**: call each `Inference_*.py` script on a sample X-ray and confirm a PNEUMONIA / NORMAL label.
- **API**: POST a base64 image to `/predict_resnet/` (or any endpoint) via the FastAPI docs UI and confirm the prediction response.

---

## 📏 Measured results

The training notebooks in this repo report these scores on the 624-image test set:

| Model | Accuracy | Pneumonia recall | Specificity (normal X-rays found) | Macro F1 |
|---|---|---|---|---|
| AlexNet | 0.72 | 0.99 | 0.26 | 0.62 |
| DenseNet-201 | 0.82 | 1.00 | 0.53 | 0.78 |
| ResNet-50 | 0.81 | 1.00 | 0.50 | 0.77 |
| EfficientNet | 0.84 | 1.00 | 0.58 | 0.81 |

These models find almost every pneumonia case but wrongly flag 42% to 74% of normal X-rays as pneumonia. Validation used only 16 images, and the train/test overlap described below was not checked for these runs.

### Benchmark in the sibling repo

The scores below are for **different, retrained models**, not the ones in this repo. A leakage-free benchmark of the same four architecture families lives in
[pneumonia_vs_normal_with_mlflow](https://github.com/MarwanAbdellah/pneumonia_vs_normal_with_mlflow) (one patient-grouped split, the official 624-image test set, 3 seeds, threshold 0.5):

| Model | Test AUROC | Accuracy | Pneumonia recall | Specificity |
|---|---|---|---|---|
| alexnet | 0.981 ± 0.004 | 0.923 ± 0.010 | 0.958 ± 0.038 | 0.863 ± 0.037 |
| densenet121 | 0.984 ± 0.004 | 0.931 ± 0.007 | 0.986 ± 0.008 | 0.838 ± 0.030 |
| efficientnet | 0.981 ± 0.002 | 0.928 ± 0.009 | 0.980 ± 0.004 | 0.842 ± 0.024 |
| resnet | 0.983 ± 0.003 | 0.933 ± 0.011 | 0.974 ± 0.013 | 0.865 ± 0.050 |

Mean ± std over seeds. The benchmark uses torchvision `densenet121`, `efficientnet_b0`, `resnet50` and `alexnet`, so it is not identical to the DenseNet-201 mentioned above. All four land at about 0.98 AUROC; the weak spot is specificity (7-20% of normal X-rays flagged as pneumonia).

**Check your data split before trusting any accuracy.** The shared preprocessing notebooks resize every split and augment/oversample NORMAL training images. In the sibling repo's data the resized `train/` folder ended up containing copies of every val/test image, which makes test numbers meaningless. Before training, confirm that no file name or patient ID (`personNNN_...`, `IM-XXXX`) appears in both train and test, and split by patient, not by image.

## 📁 Project Structure

```text
Chest_X-Ray_Pneumonia_PyTorch/
├── Alexnet/
│   ├── Inference_alexnet.py       # AlexNet inference
│   └── .gitkeep
├── Densenet/
│   ├── Inference_densenet.py      # DenseNet-201 inference
│   └── .gitkeep
├── Efficient_net/
│   ├── Inference_effinet.py       # EfficientNet inference
│   └── .gitkeep
├── Resnet/
│   ├── Inference_resnet.py        # ResNet-50 inference
│   └── .gitkeep
├── notebooks/
│   ├── Preprocessing/             # Data resizing, augmentation, label encoding
│   └── Training/                  # Loading data + training per architecture
├── Deployment.py                  # FastAPI deployment API
├── label_encoder.pkl              # Shared label encoder (joblib)
├── requirements.txt
├── .gitignore
└── README.md
```

> Note: trained model weights (`*.pth`) live inside each `models/` subfolder and are gitignored.

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
