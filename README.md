#  Crop Recommendation System

A machine learning–based system that recommends the most suitable crop for cultivation using **Random Forest** and **K-Nearest Neighbors (KNN)** algorithms.  
The model analyzes soil nutrients and environmental factors to help farmers make data-driven decisions, reduce risks, and improve agricultural productivity.

---

## Features
- Predicts the best crop based on:
  - Nitrogen (N), Phosphorus (P), Potassium (K)
  - Soil pH level
  - Rainfall
  - Temperature & Humidity
- Implements **Random Forest** for robust and accurate predictions.
- Uses **KNN** for similarity-based crop recommendations.
- Supports sustainable and smart farming practices.

---

##  Tech Stack
- **Python 3**
- **Scikit-learn**
- **Pandas, NumPy**
- **Matplotlib / Seaborn** (for data visualization)
- **VS Code**

---

##  Project Structure
crop-recommendation-system/
├── crop_env/              # Virtual environment (don't push to GitHub)
├── .streamlit/
│   └── config.toml
├── data/
│   └── dataset_generator.py
├── models/
│   ├── train_models.py
│   └── model_utils.py
├── utils/
│   └── validation.py
├── saved_models/          # Created automatically (don't push to GitHub)
├── app.py
├── requirements.txt
├── .gitignore            # Add this file
└── README.md             # Optional

---

##  Installation & Setup
1. Clone the repository:

   git clone https://github.com/Navadeep9252/Crop-Recommendations-Using-Random-forest-and-KNN-algorithm
   cd crop-recommendation-system

python -m venv crop_env
crop_env\Scripts\activate    # On Windows
source crop_env/bin/activate # On Mac/Linux
pip install -r requirements.txt


# Algorithms

Random Forest: Ensemble learning with multiple decision trees for robust, high-accuracy predictions.

K-Nearest Neighbors (KNN): Classifies crops based on similarity with past conditions using distance metrics.

# Future Enhancements

Build a web or mobile interface for farmers.

Integrate real-time weather data APIs.

Add more advanced models (XGBoost, Neural Networks).

# Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you’d like to improve.

# License

This project is licensed under the MIT License.

👨‍💻 Author

karukonda Navadeep reddy

GitHub: Navadeep9252
