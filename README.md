# ♻️ Waste Classification using Computer Vision

## 📌 Overview

This project is an end-to-end **image classification system** that identifies different types of waste using **Computer Vision and Deep Learning**.

The model classifies waste into 6 categories:

* Cardboard
* Glass
* Metal
* Paper
* Plastic
* Trash

The goal is to assist in **automated waste segregation**, which is critical for recycling and environmental sustainability.

---

## 🚀 Features

* 📷 Image classification using deep learning
* 🧠 Transfer Learning with MobileNetV2
* ⚡ Real-time prediction via Streamlit UI
* 📊 Confidence score for predictions
* 🖼️ Image upload and preview support

---

## 🧠 Model Details

* Architecture: **MobileNetV2 (Transfer Learning)**
* Framework: TensorFlow / Keras
* Input Size: 224 × 224
* Classes: 6
* Training Strategy:

  * Frozen base model
  * Custom classification head
  * Data augmentation applied

---

## 📊 Performance

* **Validation Accuracy:** ~82%
* Improved significantly from baseline CNN (~58%) using transfer learning

---

## 🛠️ Tech Stack

* Python
* TensorFlow / Keras
* NumPy
* OpenCV
* Streamlit

---

## 📁 Project Structure

```
waste-classification-cv/
│
├── app/
│   └── app.py
│
├── models/
│   └── waste_classifier.keras
│
├── src/
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ▶️ How to Run

### 1. Clone the repository

```
git clone https://github.com/ayushkp542-pixel/waste-classification-cv.git
cd waste-classification-cv
```

### 2. Create virtual environment (recommended)

```
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

### 4. Run the app

```
streamlit run app/app.py
```

---

## 🖼️ Demo

### App Interface
![UI](screenshots/ui.png)

### Prediction Example
![Prediction](screenshots/prediction.png)

## ⚠️ Notes

* Dataset used: TrashNet (public dataset)
* Dataset is not included in this repo due to size
* Model trained on CPU

---

## 🔮 Future Improvements

* Deploy the app online (Streamlit Cloud)
* Add confusion matrix & detailed metrics
* Improve dataset size for better accuracy
* Fine-tune pretrained model further

---

## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first.

---

## 📬 Contact

If you found this project useful or want to collaborate, feel free to connect.

---
