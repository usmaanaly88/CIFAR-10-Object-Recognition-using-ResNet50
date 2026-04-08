# CIFAR-10 Object Recognition using ResNet50

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-ResNet50-critical?logo=keras&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A deep learning project that classifies images into **10 object categories** using a fine-tuned **ResNet50** architecture trained on the CIFAR-10 dataset. Comes with an interactive **Streamlit web app** for real-time image classification.

---

## Demo

Upload any image through the web interface and get an instant prediction with confidence scores across all 10 classes.

---

## Project Structure

```
cifar10-resnet50/
│
├── app.py                        # Streamlit web application
├── cifar10_resnet_model.keras    # Pre-trained ResNet50 model weights
├── CIFAR_10_Object_Recognition_using_ResNet50.ipynb   # Training notebook
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

---

##  Classes

The model can recognise the following 10 object categories:

| # | Class | Emoji |
|---|-------|-------|
| 0 | Airplane | ✈️ |
| 1 | Automobile | 🚗 |
| 2 | Bird | 🐦 |
| 3 | Cat | 🐱 |
| 4 | Deer | 🦌 |
| 5 | Dog | 🐶 |
| 6 | Frog | 🐸 |
| 7 | Horse | 🐴 |
| 8 | Ship | 🚢 |
| 9 | Truck | 🚚 |

---

## Model Architecture

The model is built on top of **ResNet50** pre-trained on ImageNet, with custom classification layers added on top:

```
Input (32×32×3)
    │
    ├── UpSampling2D (×2)   →  64×64
    ├── UpSampling2D (×2)   →  128×128
    ├── UpSampling2D (×2)   →  256×256
    │
    ├── ResNet50 (ImageNet weights, frozen base)
    ├── Flatten
    ├── BatchNormalization
    ├── Dense(128, relu)
    ├── Dropout(0.5)
    ├── BatchNormalization
    ├── Dense(64, relu)
    ├── Dropout(0.5)
    ├── BatchNormalization
    └── Dense(10, softmax)   →  Output (10 classes)
```

**Training configuration:**
- Optimizer: `RMSprop` (lr = 2e-5)
- Loss: `Sparse Categorical Crossentropy`
- Epochs: 10
- Validation Split: 10%

---

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1 — Clone the Repository

```bash
git clone https://github.com/your-username/cifar10-resnet50.git
cd cifar10-resnet50
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install streamlit tensorflow pillow numpy
```

### Step 3 — Ensure the Model File is Present

Make sure `cifar10_resnet_model.keras` is in the **same directory** as `app.py`.

```
cifar10-resnet50/
├── app.py
└── cifar10_resnet_model.keras   ✅ required
```

---

## 🚀 Running the App

```bash
streamlit run app.py
```

The app will open automatically in your browser at:

```
http://localhost:8501
```

---

## 🖥️ App Features

| Feature | Description |
|---------|-------------|
| 📤 Image Upload | Supports JPG, JPEG, PNG, BMP, WEBP formats |
| 🎯 Top Prediction | Displays the most likely class with confidence % |
| 📊 All Probabilities | Ranked progress bars for all 10 classes |
| 📋 Class Reference | Sidebar listing all recognisable categories |
| ⚡ Model Caching | Model loads only once — fast subsequent predictions |

---

## 📓 Training the Model Yourself

Open and run the Jupyter notebook:

```bash
jupyter notebook CIFAR_10_Object_Recognition_using_ResNet50.ipynb
```

> **Note:** The notebook was originally designed for Google Colab with Kaggle integration.  
> You will need a `kaggle.json` API key to download the CIFAR-10 dataset from Kaggle.

After training, save the model:

```python
model.save('cifar10_resnet_model.keras')
```

---

## 📦 Requirements

```
streamlit>=1.28.0
tensorflow>=2.12.0
pillow>=9.0.0
numpy>=1.23.0
```

---

## 🛠️ Tech Stack

- **TensorFlow / Keras** — Model training and inference
- **ResNet50** — Pre-trained CNN backbone (ImageNet)
- **Streamlit** — Interactive web application
- **Pillow** — Image loading and preprocessing
- **NumPy** — Numerical operations

---

## 📊 Dataset

**CIFAR-10** is a benchmark dataset consisting of:

- 60,000 colour images (32×32 pixels)
- 10 classes with 6,000 images each
- 50,000 training images / 10,000 test images

Source: [Kaggle CIFAR-10 Competition](https://www.kaggle.com/c/cifar-10)

---

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'Add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Muhammad Usman Ali**  
📧 muhammadusmanalyy@gmail.com
🔗 [GitHub](https://github.com/usmaanaly88) · [LinkedIn](https://www.linkedin.com/in/usman-ali-a7410b334?utm_source=share_via&utm_content=profile&utm_medium=member_ios)

---

> ⭐ If you found this project useful, please consider giving it a star!
