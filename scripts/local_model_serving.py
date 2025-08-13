# %% 
# # Pour servir le modèle :

# %% 
# (.venv) vant@MOOVE15:~/Documents/learning/mlops-initiation-with-mlflow$ mlflow models serve --model-uri runs:/1d8d2cd505cf46649b0fa742dfaf31f8/rf_default_model -p 1235 --no-conda

# %% 
import pandas as pd
import mlflow
import mlflow.sklearn
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
import numpy as np
import subprocess
import json

# %% 
import pandas as pd
import numpy as np
import json

# %% 
# Charger les données
df = pd.read_csv("data/creditcard.csv")
X = df.drop(["Time", "Class"], axis=1)

# %% 
# Construire le JSON d'entrée (80 premières lignes)
input_data = X.iloc[:80].to_json(orient="split")

# %% 
# Transformer en dict imbriqué
payload = {"dataframe_split": json.loads(input_data)}

# %% 
print(type(payload))
payload

# %% 
# Envoyer la requête
import requests
response = requests.post(
    url="http://127.0.0.1:1235/invocations",
    headers={"Content-Type": "application/json"},
    json=payload
)

# %% 
# Afficher la réponse
print(response.status_code)
print(response.json())

# %% 
# # Tester un modèle MLflow avec curl

# %% 
# 1. Créer un fichier JSON d'entrée (ex : input.json)
input_data = X.iloc[:2].to_json(orient="split")  # exemple avec 2 lignes

with open("input.json", "w") as f:
    json.dump({"dataframe_split": json.loads(input_data)}, f)

# %% 
# # 2. Appeler le modèle avec curl (a exécuter dans le terminal dans la racine du projet)
# curl -X POST http://127.0.0.1:1235/invocations -H "Content-Type: application/json" -d @input.json

# %% 
# # ou au lieu de taper la commande curl dans le terminal, on peut utiliser subprocess :

# %% 
import subprocess

# Définir les paramètres
url = "http://127.0.0.1:1235/invocations"
headers = "Content-Type: application/json"
input_file = "input.json"

# Construire la commande curl
command = [
    "curl",
    "-X", "POST",
    url,
    "-H", headers,
    "-d", f"@{input_file}"
]

# Exécuter la commande
result = subprocess.run(command, capture_output=True, text=True)

# Afficher la réponse
print("Statut HTTP:", result.returncode)
print("Réponse:")
print(result.stdout)

# En cas d'erreur
if result.stderr:
    print("Erreur:")
    print(result.stderr)

# %% 
# # Exemple avec dataframe_records aussi (plus lisible à l’œil nu) 

# %% 
# ## 1. Génère un fichier input_records.json depuis Python

# %% 
# Prendre 2 lignes et convertir au format records
input_data = X.iloc[:2].to_dict(orient="records")

# Envelopper dans le bon champ
payload = {"dataframe_records": input_data}

# Sauvegarder dans un fichier
with open("input_records.json", "w") as f:
    json.dump(payload, f, indent=2)

# %% 
# ## 2. Appeler le modèle avec curl

# %% 
# # (a exécuter dans le terminal dans la racine du projet)
# curl -X POST http://127.0.0.1:1235/invocations -H "Content-Type: application/json" -d @input_records.json

# %% 
# # Tu peux aussi éditer le fichier input_records.json à la main si tu veux tester des valeurs précises.

# %% 
# # Faire des prédictions sur une pandas.DataFrame avec un modèle MLflow

# %% 
import pandas as pd
import requests
import json

# Charger les données
df = pd.read_csv("data/creditcard.csv")
X = df.drop(["Time", "Class"], axis=1).iloc[:2]  # Exemple sur 2 lignes

# Convertir la DataFrame au format dict (records)
data_dict = {"dataframe_records": X.to_dict(orient="records")}

# Envoyer la requête POST à l'API MLflow
response = requests.post(
    url="http://127.0.0.1:1235/invocations",
    headers={"Content-Type": "application/json"},
    data=json.dumps(data_dict)
)

# Afficher les prédictions
print("Statut:", response.status_code)
print("Prédictions:", response.json())

# %% 
# # Wrapper Python réutilisable pour faire des prédictions avec une pandas.DataFrame via un modèle MLflow déployé en local (ou distant)

# %% 
import pandas as pd
import requests
import json

def predict_local(df: pd.DataFrame, url: str = "http://127.0.0.1:1235/invocations"):
    """
    Envoie une DataFrame à un modèle MLflow déployé et retourne les prédictions.

    Args:
        df (pd.DataFrame): Les données d'entrée à prédire.
        url (str): L'URL du endpoint MLflow. Par défaut, localhost:1235.

    Returns:
        list: Les prédictions du modèle.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("L'entrée doit être une DataFrame pandas.")

    payload = {"dataframe_records": df.to_dict(orient="records")}

    headers = {"Content-Type": "application/json"}
    response = requests.post(url, headers=headers, data=json.dumps(payload))

    if response.status_code != 200:
        raise Exception(f"Erreur {response.status_code}: {response.text}")

    return response.json()

# %% 
df = pd.read_csv("data/creditcard.csv").drop(["Time", "Class"], axis=1)
X_sample = df.iloc[:5]

preds = predict_local(X_sample)
print("Prédictions :", preds)

# %% 
# # Tester le Conteneur Docker du modèle MLflow

# %% 
# # Pour build une image du modèle MLflow :
# # 
# # ***mlflow models build-docker -m runs:/1d8d2cd505cf46649b0fa742dfaf31f8/rf_default_model -n mlflow_model_img***
# # 
# # *docker images* 
# # 
# # Pour créer et exécuter le conteneur :
# # 
# # ***docker run -d -p 5001:8080 --name mlflow_model_container mlflow_model_img***
# # 
# # *docker ps*
# # 
# # N.B : Je n'ai pas eu besoin de créer un Dockerfile
# # 
# # On peut maintenant tester le conteneur avec le code Python ci-dessous :

# %% 
import pandas as pd
import json
import requests

# Charger les données
df = pd.read_csv("data/creditcard.csv")
X = df.drop(["Time", "Class"], axis=1)

# Préparer un échantillon de 10 lignes
data_sample = X.head(10)

# Formater en JSON selon le protocole MLflow (orient="split")
payload = {
    "dataframe_split": data_sample.to_dict(orient="split")
}

# Envoyer la requête POST à l'API MLflow dans Docker
url = "http://127.0.0.1:5001/invocations" 
headers = {"Content-Type": "application/json"}

response = requests.post(url, json=payload, headers=headers)

# Afficher les résultats
if response.status_code == 200:
    predictions = response.json()
    print("Prédictions :", predictions)
else:
    print("Erreur :", response.status_code)
    print("Détails :", response.text)

# %% 
type(predictions)

# %% 
predictions

# %% 
data_sample.columns

# %% 
data_sample.info()

# %% 
data_sample.to_csv("features_sample.csv", index=False)
