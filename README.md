# Student Performance Prediction System

A machine learning project that predicts whether a student is at risk of failing,
using attendance (absences), study time, previous grades and socio-economic factors.
Developed as an internship project.

## Objective
Identify students at risk of failing so that institutions can take preventive action.

## Tech Stack
Python, Pandas, Scikit-learn, Streamlit, Excel

## Dataset
UCI Student Performance dataset (Mathematics course), 395 records, 33 columns.
Pass/Fail target: final grade G3 >= 10 is Pass, otherwise Fail.

Source: Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5TG7T

## Features Used
absences, studytime, G1, G2, failures, Medu, Fedu, famsup, internet, address, higher

## Models and Results
Data split: 80:20 (79 test records, stratified)

| Model | Accuracy | Precision (Fail) | Recall (Fail) | F1-score (Fail) |
|---|---|---|---|---|
| Logistic Regression | 82.28% | 0.67 | 0.92 | 0.77 |
| Decision Tree | 87.34% | 0.74 | 0.96 | 0.83 |
| Random Forest | 88.61% | 0.79 | 0.88 | 0.84 |

Best model: Random Forest. Students predicted as at-risk are exported to `at_risk_students.xlsx`.

## Graphs

![Confusion Matrix](confusion_matrix.png)
![Feature Importance](feature_importance.png)
![Model Comparison](model_comparison.png)
## Project Files
- `main_real.py`: trains the models, saves results and graphs
- `app_real.py`: Streamlit web app for predicting at-risk students
- `student-mat.csv`: dataset
- `at_risk_students.xlsx`: list of students predicted as at-risk
- `output/`: - `confusion_matrix.png`, `feature_importance.png`, `model_comparison.png`, `results.txt`: graphs and results
- `requirements.txt`: required libraries

## How to Run
1. Install libraries:
   `python -m pip install -r requirements.txt`
2. Train the models:
   `python main_real.py`
3. Run the web app:
   `python -m streamlit run app_real.py`

## Outcome
Helps institutions identify struggling students early and plan timely interventions
such as extra classes and mentoring.

## Author
<unga peru># student-performance-prediction
