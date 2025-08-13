# MLOps Initiation with MLflow

## Project Overview

This project serves as an introduction to MLOps principles using MLflow, focusing on experiment tracking, model management, and deployment. It demonstrates how to build a machine learning model for credit card fraud detection, track experiments with MLflow, and serve the model for inference. The project has been refactored from a series of Jupyter notebooks into a structured and professional format, suitable for showcasing MLOps and Data Science skills.

## Tech Stack

*   **Python**: The core language for scripting and modeling.
*   **MLflow**: For experiment tracking, model management, and serving.
*   **Scikit-learn**: For building and evaluating the machine learning model.
*   **Pandas**: For data manipulation and analysis.
*   **Matplotlib & Seaborn**: For data visualization.

## Repository Structure

The repository is organized as follows:

```
.
├── data/
│   ├── creditcard.csv
│   ├── amount_over_time.png
│   ├── input_records.json
│   └── input.json
├── notebooks/
│   ├── data_analysis.ipynb
│   ├── local_model_serving.ipynb
│   └── mlflow_intro.ipynb
├── scripts/
│   ├── data_analysis.py
│   ├── local_model_serving.py
│   └── mlflow_intro.py
├── app.py
├── building_model.py
├── requirements.txt
└── README.md
```

*   **`data/`**: Contains the dataset and other data-related files.
*   **`notebooks/`**: Contains the original Jupyter notebooks.
*   **`scripts/`**: Contains the Python scripts converted from the notebooks.
*   **`app.py`**: A Flask application for serving the model.
*   **`building_model.py`**: A script for training the model.
*   **`requirements.txt`**: A list of required Python packages.

## Installation

To set up the project, clone the repository and install the required dependencies.

```bash
git clone https://github.com/your-username/mlops-initiation-with-mlflow.git
cd mlops-initiation-with-mlflow
pip install -r requirements.txt
```

## Usage

1.  **Train the model**: Run the `building_model.py` script to train the fraud detection model.

    ```bash
    python building_model.py
    ```

2.  **Track experiments with MLflow**: Use the MLflow UI to track and compare experiments.

    ```bash
    mlflow ui
    ```

3.  **Serve the model**: Use the `app.py` script to serve the trained model with Flask.

    ```bash
    python app.py
    ```

## Onboarding for New Developers

*   **Familiarize yourself with MLflow**: The [official MLflow documentation](https://www.mlflow.org/docs/latest/index.html) is a great starting point.
*   **Understand the codebase**: Review the scripts in the `scripts/` directory to understand the project's workflow.

## Future Improvements

*   **Containerization**: Use Docker to containerize the application for easier deployment.
*   **CI/CD Pipeline**: Implement a CI/CD pipeline to automate testing and deployment.
*   **Add Unit Tests**: To ensure the reliability of the code.
