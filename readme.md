# Predictive Maintenance ML

A Machine Learning-based project that classifies machine failure using operating conditions.

## About the Project

This project uses machine learning to identify machine failure based on operating parameters.

It includes a Streamlit web application where users can enter machine details and get a failure prediction.

## Dataset

- AI4I 2020 Predictive Maintenance Dataset
- Source: UCI Machine Learning Repository
- 10,000 records
- Synthetic industrial dataset

## Features Used

- Machine Type
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

## ML Models

- Logistic Regression
- Decision Tree
- Random Forest

Model evaluation includes Precision, Recall, F1-score, Accuracy and Confusion Matrix.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Run the Project

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app/app.py
```

## Project Structure

```text
Predictive_Maintenance_ML/
├── app/
│   └── app.py
├── models/
│   └── predictive_maintenance_model.pkl
├── notebooks/
│   └── 01_Data_Exploration.ipynb
├── data/
├── requirements.txt
├── .gitignore
└── README.md
```

## Future Improvements

- Improve model performance.
- Integrate real-world sensor data.
- Explore real-time monitoring.

## Author 
Pushpala Dedeepya