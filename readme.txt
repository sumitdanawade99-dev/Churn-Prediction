# ?? Telco Customer Churn Prediction

## ?? Project Overview

Telco Customer Churn Prediction is a Machine Learning project that predicts whether a telecom customer is likely to leave the company or continue using its services.

This project uses **Logistic Regression** to predict customer churn based on customer information such as tenure, monthly charges, total charges, and contract type.

The trained machine learning model is deployed using **FastAPI** and connected to a **Streamlit** frontend for easy user interaction.

## ?? Project Objectives

- Predict whether a customer will leave the telecom company.
- Estimate the probability of customer churn.
- Understand customer behaviour using Machine Learning.
- Provide real-time predictions through an API.
- Build an interactive user interface.

## ??? Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Logistic Regression | Prediction algorithm |
| Joblib | Model saving and loading |
| FastAPI | Backend API |
| Swagger UI | API documentation |
| Streamlit | Frontend interface |
| Docker | API containerization |

## ?? Project Structure

```text
Churn-Prediction/
¦
+-- main.py                 # FastAPI backend
+-- train.py                # Model training
+-- streamlit1.py           # Streamlit frontend
+-- telco-churn.joblib      # Saved ML model
+-- requirements.txt        # Dependencies
+-- Dockerfile              # Docker configuration
+-- .gitignore
+-- README.md
```

## ?? Dataset

This project uses the Telco Customer Churn dataset.

Dataset features used:

- **tenure:** Number of months the customer has stayed.
- **MonthlyCharges:** Monthly amount paid by the customer.
- **TotalCharges:** Total amount paid by the customer.
- **Contract:** Customer contract type.

Target variable:

- **Churn:** Yes or No.

## ?? Machine Learning Workflow

1. Load the customer churn dataset.
2. Clean and preprocess the data.
3. Handle missing values.
4. Apply StandardScaler to numerical features.
5. Apply OneHotEncoder to categorical features.
6. Split the dataset into training and testing data.
7. Train the Logistic Regression model.
8. Evaluate the model using:
   - Accuracy
   - Precision
   - Recall
   - F1 Score
   - Confusion Matrix
9. Save the trained model using Joblib.

## ?? Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sumitdanawade99-dev/Churn-Prediction.git
```

### 2. Open Project Folder

```bash
cd Churn-Prediction
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the Machine Learning Model (Optional)

If you want to retrain the model, place the dataset file `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the project folder.

Run:

```bash
python train.py
```

This generates the saved model:

```text
telco-churn.joblib
```

The repository already includes a trained model, so retraining is not necessary for normal execution.

## ?? Running the Application

The application has two parts: FastAPI backend and Streamlit frontend.

### Step 1: Start FastAPI Backend

Open the first terminal:

```bash
uvicorn main:app --reload
```

API URL:

```text
http://127.0.0.1:8000
```

### Step 2: Swagger API Documentation

Open the following URL in your browser:

```text
http://127.0.0.1:8000/docs
```

Swagger UI allows you to test the API endpoints.

### Step 3: Start Streamlit Frontend

Open a second terminal:

```bash
streamlit run streamlit1.py
```

The Streamlit application will open in your browser.

## ?? API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API status |
| POST | `/predict` | Predict customer churn |

### Example API Request

**POST /predict**

```json
{
  "tenure": 2,
  "MonthlyCharges": 70.5,
  "TotalCharges": 141.0,
  "Contract": "Month-to-month"
}
```

### Example API Response

```json
{
  "prediction": "Yes",
  "churn_probability": 0.75
}
```

*The response values above are illustrative.*

## ?? Docker Support

Build the Docker image:

```bash
docker build -t churn-prediction .
```

Run the API container:

```bash
docker run -p 8000:8000 churn-prediction
```

The Dockerfile currently runs the FastAPI backend.

## ? Key Features

- Machine Learning-based churn prediction.
- Logistic Regression classification.
- Customer churn probability estimation.
- FastAPI backend integration.
- Swagger UI API testing.
- Interactive Streamlit frontend.
- Saved model using Joblib.
- Docker support for backend deployment.

## ?? Future Enhancements

- Improve model performance.
- Add more Machine Learning algorithms.
- Include additional customer features.
- Add visual analytics and dashboards.
- Deploy the application to a cloud platform.

## ????? Author

**Sumit Danawade**

GitHub: [@sumitdanawade99-dev](https://github.com/sumitdanawade99-dev)

Project: [Churn Prediction](https://github.com/sumitdanawade99-dev/Churn-Prediction)

---

? If you find this project useful, consider giving it a star!