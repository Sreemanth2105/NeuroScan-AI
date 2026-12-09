# 🧠 NeuroScan AI – Brain Tumor Detection Using Deep Learning

## 📌 Project Overview
NeuroScan AI is a deep learning-based project that classifies brain MRI images into four categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

The project uses Custom CNN and ResNet50 models to detect and classify brain MRI images.

## 🎯 Objectives
- Classify brain MRI images into four categories.
- Train and compare deep learning models.
- Build a simple web application for image prediction.

## 🤖 Models Used
1. **Custom CNN** – A convolutional neural network developed from scratch.
2. **ResNet50** – A pretrained deep learning model using transfer learning.

## 📊 Model Performance

| Model | Test Accuracy |
|---|---:|
| Custom CNN V1 | 82.50% |
| Custom CNN V2 | 86.25% |
| ResNet50 | **93.38%** |

## 🛠️ Technologies Used
- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- OpenCV
- Streamlit
- Google Colab

## 🌐 Web Application
The Streamlit application allows users to upload a brain MRI image and view the predicted tumor category and confidence score.

## 📂 Project Files
- `NeuroScan_AI_Main.ipynb` – Main project notebook.
- `NeuroScan_AI_Launcher.ipynb` – Application launcher notebook.
- `app.py` – Streamlit web application.
- `requirements.txt` – Python dependencies.

## 🚀 How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## ⚠️ Disclaimer
This project is developed for educational and research purposes only. It is not intended to replace professional medical diagnosis.

## 👨‍💻 Author
**Sreemanth Thannieru**

GitHub: [Sreemanth2105](https://github.com/Sreemanth2105)
