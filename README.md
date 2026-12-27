# Movie Review Sentiment Analysis

A machine learning project that classifies IMDb movie reviews as **positive** or **negative** using Natural Language Processing (NLP) and traditional machine learning algorithms.

## Project Overview

This project uses the IMDb 50K Movie Reviews dataset to build and compare text-classification models. Since machine learning algorithms generally require numerical input, review text is converted into numerical features using text vectorization techniques such as Bag of Words and TF-IDF.

**Problem type:** Binary text classification  
**Classes:** Positive (1) and Negative (0)  
**Dataset:** IMDb 50K Movie Reviews

## Objectives

- Explore and understand a real-world text dataset.
- Clean and preprocess raw movie reviews.
- Learn core NLP concepts, including tokenization, stopwords, n-grams, Bag of Words, and TF-IDF.
- Train and compare traditional machine learning classifiers.
- Evaluate models using appropriate classification metrics.
- Build a reusable prediction pipeline for new reviews.

## Dataset

Kaggle dataset link:

[IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)


## Technologies and Libraries

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- NLTK (optional, for learning and additional text preprocessing)
- Scikit-learn
- Joblib


## Project Workflow

1. **Data loading and inspection** — load the CSV and inspect its shape, columns, data types, missing values, duplicates, and target distribution.
2. **Exploratory Data Analysis** — examine class balance and review-length patterns; visualize useful findings.
3. **Text cleaning** — handle HTML entities, HTML tags, URLs, and extra whitespace while preserving potentially useful sentiment information.
4. **Data preparation** — remove or investigate duplicate records, encode the target labels, and split the data into training and test sets using stratification.
5. **Text vectorization** — fit a `TfidfVectorizer` on the training text and transform the test text using the fitted vectorizer.
6. **Model training** — train and compare:
   - Logistic Regression
   - Multinomial Naive Bayes
   - Linear Support Vector Machine (`LinearSVC`)
7. **Evaluation** — compare accuracy, precision, recall, F1-score, confusion matrices, and ROC-AUC where suitable.
8. **Hyperparameter tuning** — use cross-validation on the training data to tune selected parameters.
9. **Prediction** — test the final pipeline on new, unseen movie reviews.
10. **Model saving** — save the fitted preprocessing-and-classification pipeline with Joblib.

## Suggested Repository Structure

Movie-Review-Sentiment-Analysis/
    dataset/
        IMDB Dataset.csv
    notebooks/
        sentiment_analysis.ipynb
    models/
        sentiment_analysis_model.pkl
    README.md
    requirements.txt



## Future Improvements

- Compare Bag of Words and TF-IDF features.
- Experiment with unigram, bigram, and trigram features.
- Compare preprocessing choices, including stemming and lemmatization.
- Tune model hyperparameters using `GridSearchCV`.
- Explore word embeddings and transformer-based models in a later NLP project.

## Author

**Mehedi Hasan**

- GitHub: [mehedihasan-tech1](https://github.com/mehedihasan-tech1)
- LinkedIn: [Mehedi Hasan](https://www.linkedin.com/in/mehedi-hasan-918b54430/)


