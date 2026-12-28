# 🍎 Fruits & Vegetables Classifier

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.19-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-3.17-E6522C?style=for-the-badge&logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-13.4-F46800?style=for-the-badge&logo=grafana&logoColor=white)

Reconnaître un fruit ou un légume à partir d'une photo, avec un modèle versionné, surveillé et réentraînable.

## Le besoin

Dans un supermarché, la pesée des produits frais repose souvent sur la saisie d'un code ou la recherche dans de longs menus. Cela ralentit le passage en caisse et crée des erreurs. Ce projet identifie le produit à partir d'une simple image et propose les trois réponses les plus probables.

## Architecture

```mermaid
flowchart LR
    U([Utilisateur]) --> S[Interface<br/>Streamlit] --> A[API<br/>FastAPI]
    A -- métriques --> P[Prometheus] --> G[Grafana]
    P -- alertes --> M[Alertmanager] --> R([Responsable])
    R -- 1. lance --> T[Entraînement<br/>TensorFlow]
    T -- version candidate --> F[(MLflow)]
    R -- 2. valide --> F
    F -- version en production --> A
```

| Rôle | Outil | Adresse |
|---|---|---|
| Interface | Streamlit | http://localhost:8501 |
| API et sa documentation | FastAPI | http://localhost:8000/docs |
| Expériences et versions des modèles | MLflow | http://localhost:5000 |
| Tableau de bord | Grafana (compte `admin`) | http://localhost:3000 |
| Métriques | Prometheus | http://localhost:9090 |
| Alertes | Alertmanager | http://localhost:9093 |

## Démarrage

**Prérequis :** Docker avec Docker Compose, environ 4 Go de mémoire pour Docker et 15 Go d'espace disque.

**1. Récupérer le projet et construire les images**

```bash
git clone https://github.com/Schaphath/Classifaction-Images-Project-Tuto.git
cd Classifaction-Images-Project-Tuto
docker compose --profile train build
```

**2. Entraîner le premier modèle.** Les images (2,1 Go) sont téléchargées automatiquement la première fois.

```bash
docker compose run --rm trainer
```

**3. Valider le modèle et le mettre en production**

```bash
docker compose run --rm trainer src/promote.py --approved-by "Votre nom"
```

**4. Démarrer l'application**

```bash
docker compose up -d
```

Le premier démarrage peut prendre plusieurs minutes, le temps de charger TensorFlow. Pour tout arrêter : `docker compose down`. N'ajoutez pas `-v` : cette option efface aussi le registre MLflow et l'historique des métriques.

## Données

Le jeu [Fruits and Vegetables Image Recognition](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition) (Kaggle) contient 3 825 images réparties en 36 classes.

Une grande partie des images de validation et de test y figure aussi dans l'entraînement. Pour évaluer le modèle sur des images qu'il n'a jamais vues, `src/prepare_data.py` retire ces doublons :

| Jeu | Images fournies | Images utilisées |
|---|---|---|
| Entraînement | 3 115 | 2 313 |
| Validation | 351 | 257 (tirées de l'entraînement) |
| Test | 359 | 359 |

<details>
<summary>Les 36 classes</summary>

apple, banana, beetroot, bell pepper, cabbage, capsicum, carrot, cauliflower, chilli pepper, corn, cucumber, eggplant, garlic, ginger, grapes, jalepeno, kiwi, lemon, lettuce, mango, onion, orange, paprika, pear, peas, pineapple, pomegranate, potato, raddish, soy beans, spinach, sweetcorn, sweetpotato, tomato, turnip, watermelon

</details>

## Modèle

Le modèle s'appuie sur **MobileNetV2**, un réseau léger déjà entraîné sur ImageNet. Seule sa dernière couche apprend les 36 classes, ce qui convient à un petit jeu de données et s'entraîne sans carte graphique.

| Mesure | Score |
|---|---|
| Bonne réponse, test (359 images) | **86 %** |
| Bonne réponse dans le top 3, test | **95 %** |
| Bonne réponse, validation (257 images) | 80 % |

**Limites connues**

- Certaines classes désignent presque le même produit : `corn` / `sweetcorn`, `bell pepper` / `capsicum` / `paprika`.
- Les images viennent du Web. Le modèle n'a pas encore été évalué sur de vraies photos de caisse.

## Réentraîner le modèle

Le réentraînement est automatisé, mais **une personne le lance et une personne valide la mise en production**.

1. **Décider.** Une alerte `ConfianceFaible` ou de nouvelles images peuvent le justifier. Les nouvelles images s'ajoutent dans `Fruits_Vegetables/train/<classe>/`.
2. **Lancer** `docker compose run --rm trainer`. Le modèle obtenu est comparé à celui en service sur les mêmes images de test. Il devient candidat s'il fait au moins aussi bien et atteint 75 % ; sinon, il est rejeté.
3. **Examiner** les scores par classe de la version candidate dans MLflow.
4. **Valider** `docker compose run --rm trainer src/promote.py --approved-by "Votre nom"`. Le nom et la date sont enregistrés, et l'API charge la nouvelle version sans interruption, en moins d'une minute.

**Revenir à une version précédente :**

```bash
docker compose run --rm trainer src/promote.py --approved-by "Votre nom" --version 1
```

## Surveillance et alertes

Le tableau de bord Grafana montre l'état de l'API, les erreurs, la latence, la version du modèle, sa confiance et les classes prédites.

| Alerte | Condition |
|---|---|
| `ApiIndisponible` | L'API ne répond plus depuis 5 minutes |
| `TauxErreurEleve` | Plus de 5 % d'erreurs serveur |
| `LatenceElevee` | Plus de 5 % des requêtes dépassent 2 secondes |
| `ConfianceFaible` | Confiance moyenne sous 70 % sur une heure, avec au moins 20 prédictions |
| `RechargementModeleEchoue` | Le dernier modèle publié est illisible ; l'ancien reste en service |

**Recevoir les alertes sur Slack :** créez un [webhook entrant](https://api.slack.com/messaging/webhooks), copiez son adresse dans `monitoring/alertmanager/slack_webhook` (ignoré par Git). Sans ce fichier, les alertes restent visibles dans Alertmanager.

**Mot de passe Grafana :** copiez `.env.example` en `.env` et modifiez-le avant le premier démarrage.

MLflow, Grafana, Prometheus et Alertmanager ne sont accessibles que depuis la machine qui les héberge. Pour une mise en ligne, placez l'API et l'interface derrière un proxy HTTPS avec authentification.

## Tests

```bash
pip install -r requirements-dev.txt    # Python 3.11
ruff check . && pytest                 # code
bash tests/check_monitoring.sh         # configurations et règles d'alerte
bash tests/smoke_docker.sh             # application complète, images déjà construites
```

GitHub Actions lance ces vérifications à chaque pull request et à chaque push sur `main`. Le modèle n'étant pas dans Git, la CI utilise un modèle factice : elle contrôle le fonctionnement, pas la précision.

## Organisation

```
Api/          API de prédiction et images Docker (API, entraînement)
Interface/    Interface Streamlit
src/          Données, entraînement, évaluation, mise en production
monitoring/   Prometheus, Alertmanager, Grafana
tests/        Tests du code, des alertes et de l'application
NoteBooks/    Prototype exploratoire, sur les données brutes
```

*Author : @Madiba*
