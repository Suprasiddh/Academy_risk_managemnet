# Academy Risk Management

This project focuses on identifying students who are "at-risk" based on their academic performance and attendance records. Using various machine learning algorithms, the model predicts the likelihood of a student falling into an at-risk category, allowing for early intervention and support.

## Project Overview

The core of this repository is a Jupyter Notebook (`Untitled8.ipynb`) that outlines a complete Data Science and Machine Learning workflow:
1.  **Data Loading & Exploration:** Analyzing the `Student_performance_data _.csv` dataset.
2.  **Exploratory Data Analysis (EDA):** Visualizing key features like GPA distributions and absences against the target variable.
3.  **Preprocessing & Feature Engineering:** Encoding categorical variables, handling class imbalance using SMOTE, and scaling features.
4.  **Model Training:** Training multiple classification models, including Logistic Regression, Random Forest, and XGBoost.
5.  **Evaluation & Visualisation:** Comparing models using ROC-AUC scores, plotting ROC curves, and generating Confusion Matrices.
6.  **Feature Importance:** Utilizing SHAP (SHapley Additive exPlanations) to understand which features drive the model's predictions.
7.  **Inference:** A risk scoring function that takes new student data and categorizes them into `LOW risk`, `MEDIUM risk`, or `HIGH risk`.

## Tech Stack

The project relies on the following Python libraries:
*   **Data Manipulation & Analysis:** `pandas`, `numpy`
*   **Machine Learning:** `scikit-learn`, `xgboost`, `imbalanced-learn`
*   **Model Explainability:** `shap`
*   **Data Visualization:** `matplotlib`, `seaborn`

## Getting Started

### Prerequisites

To run the notebook, you need Python installed along with the required dependencies. You can install them using `pip`:

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn shap matplotlib seaborn
```

### Running the Project

1.  Clone the repository:
    ```bash
    git clone https://github.com/Suprasiddh/Academy_risk_managemnet.git
    cd Academy_risk_managemnet
    ```
2.  Ensure the dataset `Student_performance_data _.csv` is in the root directory.
3.  Open the Jupyter Notebook:
    ```bash
    jupyter notebook Academy_risk_management.ipynb
    ```

## Model Performance

Based on the initial evaluations, the models perform exceptionally well on the dataset. The **Random Forest** and **XGBoost** classifiers both achieved an impressive ROC-AUC score of **1.000** on the test set.

## Risk Scoring Function

The notebook includes a built-in `predict_risk` function. You can pass a dictionary of student features to receive a calculated probability and a designated risk category.

```python
sample_student = {
    "Age": 19, "Gender": 1, "Ethnicity": 0,
    "ParentalEducation": 2, "StudyTimeWeekly": 10.0,
    "Absences": 5, "Tutoring": 0, "ParentalSupport": 3,
    "Extracurricular": 0, "Sports": 0, "Music": 1,
    "Volunteering": 0, "GPA": 2.5, "GradeClass": 2.0
}

result = predict_risk(sample_student)
# Example Output: {'risk_probability': 0.01, 'category': 'LOW risk'}
```