# Fake News Detection System Using NLP and Machine Learning

**This is a machine learning prediction, not fact verification.**

    fake_news_detection/
        backend/    Flask API, model training, SQLite
        frontend/   index.html, style.css, script.js

## 1. Installation

Install Python 3.10 or newer, then open a terminal in this folder.

    cd backend
    python -m venv venv
    venv\Scripts\activate          (Windows)
    source venv/bin/activate       (Mac/Linux)
    pip install -r requirements.txt
    python -m nltk.downloader stopwords

## 2. Dataset setup

1. Download the "Fake and Real News Dataset" from
   https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
2. Copy `Fake.csv` and `True.csv` into `backend/dataset/`.

## 3. Train, then run (inside `backend/`)

    python train_model.py
    python app.py

Open **http://127.0.0.1:5000** in your browser. Flask serves the frontend and the
API together, so do not open `index.html` by double-clicking it.

## 4. API testing with Postman

Import `backend/postman_collection.json`.

| Method | Path              | Purpose          |
|--------|-------------------|------------------|
| POST   | /api/analyze      | Analyse news     |
| GET    | /api/history      | All past results |
| GET    | /api/history/<id> | One result       |
| DELETE | /api/history/<id> | Delete a result  |
| GET    | /api/health       | Health check     |
| GET    | /api/model-info   | Model metrics    |

POST body (raw JSON): `{"news_text": "Your headline or article"}`

## 5. How it works

The text is cleaned (`preprocess.py`), turned into TF-IDF numbers, and classified
by Logistic Regression (`predict.py`). Results are saved in SQLite (`database.py`).

## 6. Limitations (useful for your viva)

- The model learns writing style and topics from this dataset. It does not check facts.
- The data is mostly English, US political news from around 2016-2017.
- Test scores on this dataset are usually very high. Real-world accuracy will be much lower.
- "Reuters" is removed so the model cannot use it as a shortcut.
- Short headlines are less reliable than full articles.
- Stopword removal also removes words like "not", which can change meaning.
