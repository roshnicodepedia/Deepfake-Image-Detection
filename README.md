# Deepfake Image Detection

## 📌 Overview

This project focuses on detecting fake images using deep learning techniques. The system classifies images as **real or fake** based on learned visual patterns.

Two approaches are implemented:

* A custom **Convolutional Neural Network (CNN)**
* A **MobileNetV2-based transfer learning model** for improved performance

---

## 🚀 Features

* Real vs Fake image classification
* Custom dataset creation using augmentation
* CNN and MobileNetV2 model comparison
* Model prediction with confidence score
* Visualization of training performance

---

## 🛠️ Tech Stack

* Python
* TensorFlow / Keras
* OpenCV
* Albumentations
* NumPy
* Matplotlib

---

## 📂 Project Structure

```id="projstruct"
Deepfake-Image-Detection/
│
├── src/                # Training, prediction, augmentation scripts
├── models/             # Final trained model
├── results/            # Graphs & architecture diagrams
├── sample_images/      # Sample images for testing
│
├── README.md
├── requirements.txt
├── .gitignore
```

---

## 📦 Dataset

The dataset is **custom-built** and not included in this repository.

### 🔹 Real Images

* Collected from publicly available platforms:

  * Unsplash
  * Pexels
* Total: **184 real images**

---

### 🔹 Fake Image Generation

Fake images were generated using **data augmentation techniques** to simulate manipulated images.

#### ⚙️ Augmentation Techniques Used:

* Gaussian Blur
* Motion Blur
* Image Compression (quality degradation)
* Brightness & Contrast adjustment
* RGB color shifting
* Gaussian Noise
* Horizontal flipping

---

### ⚡ Generation Strategy (Important)

Due to hardware limitations, fake image generation was performed in **two stages**:

1. **Initial Phase**

   * First ~105 real images
   * Generated **3 fake images per real image**

2. **Later Phase**

   * Remaining images
   * Generated **1 fake image per real image**
   * This was done to reduce computational load on the system

---

### 📊 Final Dataset Composition

* Real images: **184**
* Fake images: **386**

---

### ⚠️ Note

The fake images in this project are **augmentation-based synthetic images**, not true deepfakes.
This impacts the model's ability to generalize to real-world deepfake scenarios.

---

## 🧪 Methodology

### 1. Data Preprocessing

* Images resized to **224 × 224**
* Normalization applied
* Data augmentation for diversity

---

### 2. CNN Model

* Multiple convolution + pooling layers
* Fully connected layers for classification
* Observed **overfitting due to limited dataset**

---

### 3. MobileNetV2 (Transfer Learning)

* Pre-trained on ImageNet
* Base model frozen
* Custom layers added:

  * Global Average Pooling
  * Batch Normalization
  * Dense Layer (ReLU)
  * Dropout
  * Sigmoid output layer

👉 This improved performance and reduced overfitting.

---

## 📊 Results

### ✔ Model Performance

* CNN Accuracy: ~60–65% (overfitting observed)
* MobileNetV2 Accuracy: ~70–76% (improved)

---

### 📈 Training Graphs

* Accuracy and loss graphs available in `results/`

---

### 🧠 Model Architecture

* CNN architecture diagram
* MobileNetV2 architecture diagram

---

## 🖼️ Sample Prediction

The model predicts whether an image is real or fake along with a confidence score.

Example:

```id="predex"
Prediction: REAL (50.77%)
```

---

## ▶️ How to Run

### 1. Install dependencies

```id="install"
pip install -r requirements.txt
```

### 2. Run prediction

```id="runpred"
python src/predict_image.py
```

---

## 🖼️ Sample Images

Sample images are provided in the `sample_images/` folder for testing.

---

## ⚠️ Limitations

* Dataset size is relatively small
* Fake images are augmentation-based (not real deepfakes)
* Model shows limited generalization on unseen data

---

## 📌 Future Improvements

* Use real-world deepfake datasets
* Increase dataset size and diversity
* Explore advanced models (EfficientNet, Vision Transformers)
* Deploy as a web application

---

## 👨‍💻 Author

Sanidhya Modi

Roshni Rajani
