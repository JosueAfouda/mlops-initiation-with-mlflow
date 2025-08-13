# %% 
# Importation des librairies
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, RocCurveDisplay, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature

# %% 
data_path = "data/creditcard.csv"
df = pd.read_csv(data_path)
df = df.drop("Time", axis=1)
df.head()

# %% 
normal = df[df.Class == 0]
anomaly = df[df.Class == 1]

print(f"Normal: {normal.shape}")
print(f"Anomaly: {anomaly.shape}")

# %% 
# Séparation des données en train, validation et test
seed = 2025
X = df.drop(columns=['Class'])
y = df.Class
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.4, 
    random_state=seed, 
    stratify=y
)

X_test, X_validate, y_test, y_validate = train_test_split(
    X_test, y_test,
    test_size=0.5, 
    random_state=seed, 
    stratify=y_test
)

print("X_train shape, y_train shape :", X_train.shape, y_train.shape)
print("X_validate shape, y_validate shape :", X_validate.shape, y_validate.shape)
print("X_test shape, y_test shape :", X_test.shape, y_test.shape)

print("Class distribution in train set :", y_train.value_counts(normalize=True))
print("Class distribution in validate set :", y_validate.value_counts(normalize=True))
print("Class distribution in test set :", y_test.value_counts(normalize=True))

# %% 
# # Entraînement et Evaluation avec MLFlow

# %% 
def train(sk_model, X_train, y_train):
    sk_model = sk_model.fit(X_train, y_train)
    train_acc = sk_model.score(X_train, y_train)
    mlflow.log_metric("train_acc", train_acc)
    print(f"Train Accuracy: {train_acc:.3%}")

# %% 
def evaluate(sk_model, x_test, y_test):
    eval_acc = sk_model.score(x_test, y_test)

    preds = sk_model.predict(x_test)
    auc_score = roc_auc_score(y_test, preds)

    mlflow.log_metric("eval_acc", eval_acc)
    mlflow.log_metric("auc_score", auc_score)

    print(f"Auc Score: {auc_score:.3%}")
    print(f"Eval Accuracy: {eval_acc:.3%}")

    RocCurveDisplay.from_estimator(
        sk_model,
        x_test,
        y_test
    )
    plt.savefig("sklearn_roc_plot.png")
    plt.show()
    plt.clf()

    conf_matrix = confusion_matrix(y_test, preds)
    ax = sns.heatmap(conf_matrix, annot=True,fmt='g')
    ax.invert_xaxis()
    ax.invert_yaxis()
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title("Confusion Matrix")
    plt.savefig("sklearn_conf_matrix.png")
    
    mlflow.log_artifact("sklearn_roc_plot.png")
    mlflow.log_artifact("sklearn_conf_matrix.png")

# %% 
sk_model = RandomForestClassifier(
    random_state=seed,
    class_weight='balanced',
    n_jobs=-1
)

mlflow.set_experiment("scikit_learn_experiment")

# Exemple : une ligne du jeu d'entraînement
input_example = X_train.iloc[:1] #optionnel

with mlflow.start_run():
    train(sk_model, X_train, y_train)
    signature = infer_signature(X_train, sk_model.predict(X_train)) #optionnel
    evaluate(sk_model, X_validate, y_validate)
    mlflow.sklearn.log_model(
        sk_model, 
        "rf_default_model", 
        input_example=input_example, # optionnel
        signature=signature # optionnel
    )
    print("Model run: ", mlflow.active_run().info.run_id)
mlflow.end_run()

# %% 
# Chargement d'un modèle enregistré (charger un modèle à partir d’une exécution MLFlow spécifique.)
model_uri = 'runs:/1d8d2cd505cf46649b0fa742dfaf31f8/rf_default_model'
loaded_model = mlflow.sklearn.load_model(model_uri)
loaded_model

# %% 
type(loaded_model)

# %% 
loaded_model.score(X_validate, y_validate)

# %% 
# # Le code ci-dessous permet de valider le fonctionnement de l'inférence du modèle sur les données d'entrée d'exemple et les dépendances du modèle enregistrées, avant de le déployer sur un point de terminaison.

# %% 
model_uri = 'runs:/1d8d2cd505cf46649b0fa742dfaf31f8/rf_default_model'

# Replace INPUT_EXAMPLE with your own input example to the model
# A valid input example is a data instance suitable for pyfunc prediction
input_example = X_train.iloc[:1]
input_data = input_example

# Verify the model with the provided input data using the logged dependencies.
# For more details, refer to:
# https://mlflow.org/docs/latest/models.html#validate-models-before-deployment
mlflow.models.predict(
    model_uri=model_uri,
    input_data=input_data,
    env_manager="uv", # Installer préalablement uv avec pip install uv dans le terminal
)

# %% 
# # Le code ci-dessous est un exemple de comment utiliser un modèle MLflow pour réaliser des prédictions :

# %% 
logged_model = 'runs:/1d8d2cd505cf46649b0fa742dfaf31f8/rf_default_model'

# Load model as a PyFuncModel.
loaded_model = mlflow.pyfunc.load_model(logged_model)

# Predict on a Pandas DataFrame.
import pandas as pd
predictions = loaded_model.predict(X_validate)
predictions

# %% 
# # Intégration de MLflow dans la validation avec de modèle avec Réglage d'hyperparamètres

# %% 

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, confusion_matrix, RocCurveDisplay

# Définir l'espace de recherche
param_distributions = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None]
}

# Configuration CV
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Modèle de base
base_model = RandomForestClassifier(
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

# Recherche aléatoire
search = RandomizedSearchCV(
    estimator=base_model,
    param_distributions=param_distributions,
    scoring='recall',  # pour privilégier la détection de la classe 1
    n_iter=7,
    cv=cv_strategy,
    verbose=1,
    random_state=42,
    n_jobs=-1
)

# Lancer l'expérience MLflow
mlflow.set_experiment("RandomForest_Tuning")

with mlflow.start_run():
    # Fit la recherche
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    
    # Log des hyperparamètres
    mlflow.log_params(search.best_params_)

    # Évaluation sur la validation
    y_pred = best_model.predict(X_validate)
    y_proba = best_model.predict_proba(X_validate)[:, 1]

    acc = accuracy_score(y_validate, y_pred)
    recall = recall_score(y_validate, y_pred)
    auc = roc_auc_score(y_validate, y_proba)

    mlflow.log_metric("val_accuracy", acc)
    mlflow.log_metric("val_recall", recall)
    mlflow.log_metric("val_auc", auc)

    # Signature et input example
    input_example = X_train.iloc[:1]
    signature = infer_signature(X_train, best_model.predict(X_train))

    mlflow.sklearn.log_model(
        best_model,
        "best_rf_model",
        input_example=input_example,
        signature=signature
    )

    # Courbe ROC
    RocCurveDisplay.from_estimator(best_model, X_validate, y_validate)
    plt.title("ROC Curve")
    plt.savefig("roc_curve.png")
    mlflow.log_artifact("roc_curve.png")
    plt.clf()

    # Matrice de confusion
    conf_matrix = confusion_matrix(y_validate, y_pred)
    sns.heatmap(conf_matrix, annot=True, fmt='g')
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.savefig("conf_matrix.png")
    mlflow.log_artifact("conf_matrix.png")
    plt.clf()

    print("MLflow run ID:", mlflow.active_run().info.run_id)

mlflow.end_run()

# %% 
from sklearn.model_selection import ParameterSampler
import os

# Paramètres à explorer
param_distributions = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None]
}

# Génère 20 combinaisons aléatoires
param_list = list(ParameterSampler(param_distributions, n_iter=5, random_state=42))

# Dossier pour les artefacts
os.makedirs("artifacts", exist_ok=True)

# MLflow
mlflow.set_experiment("RF_Tuning_Manual")

for i, params in enumerate(param_list):
    with mlflow.start_run(run_name=f"run_{i+1}"):
        # Définir le modèle
        model = RandomForestClassifier(
            random_state=42,
            class_weight='balanced',
            n_jobs=-1,
            **params
        )
        
        # Entraînement
        model.fit(X_train, y_train)

        # Prédictions
        y_pred = model.predict(X_validate)
        y_proba = model.predict_proba(X_validate)[:, 1]

        # Métriques
        acc = accuracy_score(y_validate, y_pred)
        recall = recall_score(y_validate, y_pred)
        auc = roc_auc_score(y_validate, y_proba)

        # Log des hyperparams et métriques
        mlflow.log_params(params)
        mlflow.log_metric("val_accuracy", acc)
        mlflow.log_metric("val_recall", recall)
        mlflow.log_metric("val_auc", auc)

        # Input example et signature
        input_example = X_train.iloc[:1]
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(model, "model", input_example=input_example, signature=signature)

        # ROC
        RocCurveDisplay.from_estimator(model, X_validate, y_validate)
        roc_path = f"artifacts/roc_curve_{i+1}.png"
        plt.title("ROC Curve")
        plt.savefig(roc_path)
        mlflow.log_artifact(roc_path)
        plt.clf()

        # Confusion matrix
        conf_matrix = confusion_matrix(y_validate, y_pred)
        sns.heatmap(conf_matrix, annot=True, fmt='g')
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix")
        conf_path = f"artifacts/conf_matrix_{i+1}.png"
        plt.savefig(conf_path)
        mlflow.log_artifact(conf_path)
        plt.clf()

        print(f"Logged run {i+1}/{len(param_list)} - AUC: {auc:.3f} - Recall: {recall:.3f}")

# %% 
