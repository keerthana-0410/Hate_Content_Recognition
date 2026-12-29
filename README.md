# Hate Content Recognition Using Machine Learning

## Project Overview

Social media platforms such as Twitter allow users to share their opinions, thoughts, and ideas. However, the spread of hate speech and offensive content can negatively affect individuals and society.

The main objective of this project is to develop a machine-learning-based system that identifies hate speech and offensive language in tweets. The project explores classification algorithms such as **Naive Bayes and Random Forest**, along with sentiment analysis using **VADER (Valence Aware Dictionary and sEntiment Reasoner)**.

The system classifies tweets into three categories:

- **0 – Hate Speech:** Content classified as hate speech.
- **1 – Offensive Language:** Content containing offensive language.
- **2 – Neither:** Content that is neither hate speech nor offensive language.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- NLTK
- TF-IDF Vectorization
- Random Forest
- Naive Bayes
- VADER Sentiment Analysis
- Streamlit

## Features

- Tweet text preprocessing and cleaning.
- Text classification using machine-learning algorithms.
- TF-IDF feature extraction.
- Sentiment analysis using VADER.
- Interactive web application for classifying user-input tweets.
- Displays the predicted category and model confidence scores.

## Project Structure

```text
Hate_Content_Recognition/
│
├── app.py
├── train_model.py
├── preprocessing.py
├── requirements.txt
├── hatecontent.ipynb
├── SYSTEM ARCHITECTURE.docx
├── hate (1).csv
│
└── artifacts/
    ├── model.pkl
    └── tfidf_vectorizer.pkl
```

## Run the Application Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/keerthana-0410/Hate_Content_Recognition.git
   ```

2. Navigate to the project folder:

   ```bash
   cd Hate_Content_Recognition
   ```

3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Ensure that the trained model files are available inside the `artifacts` folder.

5. Run the Streamlit application:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL displayed in the terminal to use the application.

## Model Training

To train the model again, place the dataset in the project folder with the filename `hate.csv`. Ensure it contains the required `tweet` and `class` columns.

Run:

```bash
python train_model.py
```

The trained model and TF-IDF vectorizer will be saved in the `artifacts` folder.

## Deployment

The Streamlit application can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/).

1. Sign in using your GitHub account.
2. Select the `Hate_Content_Recognition` repository.
3. Select the `main` branch.
4. Set `app.py` as the main application file.
5. Click Deploy.

## Live Application

Try the deployed application here:

https://hatecontentrecognition-fvpbhs4xm6jttbs9xknz3c.streamlit.app/

## Note

This project is intended for educational purposes. Machine-learning predictions may not always be accurate and should not be treated as definitive judgments about individuals or content.
