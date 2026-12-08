# Databricks notebook source
# MAGIC %md
# MAGIC Model_Training

# COMMAND ----------

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

# COMMAND ----------

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

# COMMAND ----------

df = (
    spark.table(
        "amazon_food_reviews.reviews.silver_reviews"
    )
    .select("clean_text", "sentiment")
    .sample(fraction=0.1, seed=42)
    .limit(50000)
    .toPandas()
)

display(df.head())

# COMMAND ----------

X = df["clean_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# COMMAND ----------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

model.fit(X_train, y_train)

# COMMAND ----------

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test, predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("Accuracy:", accuracy)
print("Macro F1:", macro_f1)

print(
    classification_report(
        y_test, predictions
    )
)

# COMMAND ----------

from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

tfidf = lambda: TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)

candidates = {
    "logreg": Pipeline([
        ("tfidf", tfidf()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ]),
    "linear_svm": Pipeline([
        ("tfidf", tfidf()),
        # Calibrated so it gives probabilities, which the app needs
        ("clf", CalibratedClassifierCV(
            LinearSVC(class_weight="balanced"), cv=3))
    ]),
}

results = {}
for name, pipe in candidates.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results[name] = {
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
    }

for name, scores in results.items():
    print(name, scores)

# COMMAND ----------

from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

nb_model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)),
    ("clf", MultinomialNB(alpha=0.1))
])

nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)

print("Naive Bayes accuracy:", accuracy_score(y_test, nb_pred))
print("Naive Bayes macro F1:", f1_score(y_test, nb_pred, average="macro"))