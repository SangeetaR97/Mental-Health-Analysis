# 🧠 Mental Health Analysis

A Data Analytics and Machine Learning project that analyzes mental health-related text and classifies statements into different categories using TF-IDF and Machine Learning.

## 📌 Project Workflow

```text
Raw Data
   ↓
Data Cleaning
   ↓
Pandas Data Processing
   ↓
EDA
   ↓
Data Visualization
   ↓
TF-IDF Feature Extraction
   ↓
Machine Learning
   ↓
Analysis
   ↓
Results
```

## 📊 Dataset

**File:** `Combined Data.csv`

| Column      | Description            |
| ----------- | ---------------------- |
| `statement` | Text statement         |
| `status`    | Mental health category |

The dataset is cleaned by handling missing values, removing duplicates and preprocessing text.

## 🔍 Exploratory Data Analysis

EDA is performed to understand:

* Dataset structure and data quality
* Mental health category distribution
* Missing and duplicate values
* Class imbalance
* Text patterns and frequently occurring words

## 📈 Data Visualization

The project uses:

* Bar charts for category distribution
* Word clouds for frequently occurring terms
* Confusion matrix for model evaluation
* Performance visualizations

**Libraries:** Matplotlib, Seaborn, Numpy, Pandas, WordCloud

## 🔤 TF-IDF Feature Extraction

TF-IDF is used to convert text statements into numerical features that can be processed by the Machine Learning model.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df["statement"])
```

## 🤖 Machine Learning

The processed TF-IDF features are used to train a classification model.

The project uses:

* Train-test split
* Label Encoding
* Class-weighted training
* Model prediction

### Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

## 🖥️ Streamlit Application

The trained model is integrated into a Streamlit application.

```text
User Input
    ↓
Text Cleaning
    ↓
TF-IDF Transformation
    ↓
ML Model
    ↓
Prediction
    ↓
Recommendation
```

Run the application:

```bash
streamlit run mental_health_app.py
```

## 🛠️ Technologies

* Python
* Pandas
* NumPy
* Scikit-learn
* TF-IDF
* NLTK
* Matplotlib
* Seaborn
* WordCloud
* Streamlit

## 📁 Project Structure

```text
Mental-Health-Analysis/
│
├── Combined Data.csv
├── mental_health_app.py
├── model_training.py
├── mental_health_model.pkl
├── tfidf_vectorizer.pkl
├── label_encoder.pkl
├── requirements.txt
└── README.md
```

## ⚙️ Installation

```bash
git clone https://github.com/SangeetaR97/Mental-Health-Analysis.git

cd Mental-Health-Analysis

pip install -r requirements.txt
```

Run the application:

```bash
streamlit run mental_health_app.py
```

## 👩‍💻 Author

**Sangeeta H Reddi**

GitHub: https://github.com/SangeetaR97/Mental-Health-Analysis
