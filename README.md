# databricks-sentiment-intelligence
End-to-end NLP sentiment analysis platform using Databricks, MLflow, FastAPI, Streamlit and Delta Lake

databricks-sentiment-intelligence/

🚀 Databricks Sentiment Intelligence

An end-to-end NLP-powered customer sentiment analysis platform built using Databricks, PySpark, Delta Lake, MLflow, FastAPI and Streamlit.

The project demonstrates the complete machine learning lifecycle, from data ingestion and preprocessing to model training, deployment and interactive customer feedback analytics.

🎯 Project Objectives

- Automate customer feedback classification.
- Identify positive, negative and neutral sentiments.
- Enable real-time sentiment prediction through REST APIs.
- Process multiple customer reviews through batch inference.
- Visualise customer sentiment distributions.
- Demonstrate cloud-native ML deployment and MLOps.

🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Engineering | PySpark, Delta Lake |
| Cloud Platform | Databricks |
| Data Architecture | Medallion Architecture |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, Text Preprocessing |
| MLOps | MLflow, Unity Catalog |
| Model Deployment | Databricks Model Serving |
| Backend | FastAPI, REST API |
| Frontend | Streamlit |
| Authentication | OAuth 2.0 M2M |
| Version Control | Git, GitHub |

🏗️ System Architecture

Customer Reviews → Bronze Layer → Silver Layer → NLP Preprocessing → Model Training → MLflow Registry → Databricks Model Serving → FastAPI → Streamlit

The data pipeline uses Medallion Architecture principles to separate raw data, cleaned datasets and planned business-ready analytics.

✨ Key Features

Real-Time Sentiment Prediction

- Accepts customer reviews through an interactive interface.
- Classifies text into positive, negative or neutral sentiment.
- Displays prediction confidence and class probabilities.
- Connects to the deployed machine learning model through FastAPI.

Batch Sentiment Analysis

- Supports uploading customer review datasets.
- Validates and preprocesses input records.
- Processes reviews in batches.
- Displays predictions in an interactive table.
- Supports downloading prediction results as CSV.

Sentiment Analytics

- Customer sentiment distribution.
- Positive, negative and neutral review counts.
- Prediction confidence analysis.
- Interactive data visualisation.

MLOps and Deployment

- MLflow experiment tracking.
- Model registration and version management.
- Databricks Model Serving.
- FastAPI backend deployment.
- Streamlit application deployment.
- OAuth-based application authentication.

📂 Project Structure

```
databricks-sentiment-intelligence/
├── notebooks/
├── fastapi_app/
├── streamlit_app/
├── data/
├── images/
├── .gitignore
└── README.md
```

📸 Application Screenshots

Home Page

![Home Page](HOME-PAGE.PNG)

Real-Time Prediction Positive

![Real-Time Prediction](REALTIMEPOSITIVE1.PNG)
![Real-Time Prediction](REALTIMEPOSITIVE2.PNG)

Real-Time Prediction Negative
![Real-Time Prediction](REALTIMENEGATIVE1.PNG)
![Real-Time Prediction](REALTIMENEGATIVE2.PNG)

Batch Prediction

![Batch Prediction](BATCH_PREDICTION.PNG)

Sentiment Analytics

![Sentiment Analytics](SENTIMENT_ANALYTICS1.PNG)
![Sentiment Analytics](SENTIMENT_ANALYTICS2.PNG)

MLflow Experiments

!MLflow Experiments

Model Serving

!Model Serving

🔄 Machine Learning Workflow

- Ingest customer review datasets.
- Store raw records in Bronze Delta tables.
- Clean and validate data in the Silver layer.
- Perform exploratory data analysis.
- Transform text into numerical features.
- Train and evaluate sentiment classification models.
- Register the selected model using MLflow.
- Deploy the model using Databricks Model Serving.
- Expose predictions through FastAPI.
- Visualise predictions through Streamlit.

⚙️ Deployment

- Import the notebooks into a Databricks workspace.
- Configure the required catalog, schema and storage resources.
- Execute the data preparation and model training notebooks.
- Register the trained model in Unity Catalog.
- Configure a Databricks Model Serving endpoint.
- Deploy the FastAPI application using Databricks Apps.
- Configure application permissions and OAuth authentication.
- Deploy the Streamlit application.
- Validate real-time and batch inference.

🧪 Model Evaluation

Model evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Actual evaluation metrics should be obtained from the labelled test dataset and MLflow experiment runs.

🚧 Known Limitations

- Batch and real-time inference consistency requires validation.
- Prediction confidence does not guarantee prediction correctness.
- Compute and inference capacity depend on the Databricks workspace configuration.

🔮 Future Enhancements

- Multi-model comparison using Logistic Regression, SVM, VADER and DistilBERT.
- Ensemble learning.
- Gold layer for persistent prediction history and business analytics.
- Aspect-based sentiment analysis.
- Automated model retraining.
- Model drift and data drift monitoring.
- CI/CD using GitHub Actions.
- Historical customer intelligence dashboards.

👨‍💻 Author

HEMANTH KUMAR REDDY BOGATHI

Data Science | AI/ML | Data Engineering | Cloud Computing
