# Deepfake Image Detection Using CNN

A deep learning-based image classification system that detects real and AI-generated facial images using MobileNetV2 and transfer learning.

## Features

- CNN-based feature extraction
- Binary image classification
- Automatic dataset downloading
- Custom image prediction
- Training and validation visualization
- Confusion matrix and performance evaluation

## Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- NumPy
- Matplotlib
- Scikit-learn
- KaggleHub

## Dataset

The project uses the 140K Real and Fake Faces dataset.

Dataset: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

The experiment uses 30,000 images:
- Training: 10,000 images
- Validation: 10,000 images
- Testing: 10,000 images

## Model Architecture

Input Image → Preprocessing → MobileNetV2 → Global Average Pooling → Dense Layer → Dropout → Sigmoid Classifier → Real/Fake

## Experimental Results

| Metric | Result |
|---|---|
| Training Accuracy | 90.29% |
| Best Validation Accuracy | 77.99% |
| Test Accuracy | 78.14% |
| Test Loss | 0.4764 |
| F1-Score | 0.78 |
| Total Parameters | 2,422,081 |
| Completed Epochs | 9 |

## Installation

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python train.py --epochs 10 --limit 5000
```

## Predict an Image

```bash
python predict.py test_images/sample.jpg
```

## Limitations

The model exhibits some overfitting and is primarily trained on GAN-generated facial images. Predictions should not be considered definitive proof of image authenticity.

## Future Scope

- Fine-tuning MobileNetV2
- Improved data augmentation
- Grad-CAM visualization
- Detection of diffusion-generated images
- Web-based deepfake detection interface

## Academic Activity

Department of Computer Science and Engineering

Sharnbasva University, Kalaburagi

Neural Networks and Deep Learning — 22CS73
