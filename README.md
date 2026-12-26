

# 🍎 Fruits & Vegetables Classifier

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.42-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)

---

## Présentation du projet 

### Le Défi
Dans un supermarché, la pesée et la caisse des produits frais (fruits et légumes) reposent souvent sur la saisie manuelle d'un code ou la recherche dans de longs menus. Cela peut ralentir le passage en caisse et générer des erreurs. L'objectif de ce projet est de simplifier et d'accélérer ce processus en développant une application intelligente capable de reconnaître instantanément un fruit à partir d'une simple image (photo prise par une caméra à la caisse ou sur la balance).

### Les Données
Nous utilisons le jeu public [Fruits and Vegetables Image Recognition](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition) (Kaggle) : 36 classes et environ 100 images par classe.

Dans ce jeu, presque toutes les images de validation et de test sont aussi dans l'entraînement. `src/prepare_data.py` retire ces doublons pour que l'évaluation porte sur des images jamais vues :

| Jeu | Images d'origine | Après nettoyage |
|---|---|---|
| Entraînement | 3 115 | 2 313 |
| Validation | 351 | 257 (tirées de l'entraînement) |
| Test | 359 | 359 |

### La Technologie
Nous construisons un modèle de vision par ordinateur basé sur le Deep Learning (apprentissage profond), une technologie d'intelligence artificielle particulièrement performante pour l'analyse d'images.

Les Outils : Pour concevoir et entraîner cette IA, nous utilisons TensorFlow et Keras, deux des technologies open-source les plus reconnues et robustes du marché.

### Du Laboratoire au déploiement
Le modèle est intégré dans une application concrète, "packagée" de manière moderne (via un conteneur Docker), prête à être déployée sur le Cloud. Cela permettrait à n'importe quel système de caisse ou application mobile de l'utiliser en temps réel.

### Résultats

Mesurés sur les 359 images de test, absentes de l'entraînement :

| Modèle | Bonne réponse | Bonne réponse dans le top 3 |
|---|---|---|
| Réseau du notebook, entraîné de zéro | 28 % | 60 % |
| **MobileNetV2 préentraîné (en service)** | **86 %** | **95 %** |

Sur la validation (257 images), MobileNetV2 atteint 80 %. Une partie des erreurs vient de classes presque identiques : `corn` / `sweetcorn` et `bell pepper` / `capsicum` / `paprika`.

Le notebook affiche 96 % en validation, mais ses images de validation étaient aussi dans l'entraînement : ce score ne reflète pas les performances réelles.

---

### Fonctionnalités de l'application

L'utilisateur charge une image (JPG, PNG, WEBP, BMP), l'interface communique avec l'API et affiche dynamiquement :
- ✅ La **classe prédite** principale avec son score de confiance.
- 📊 Un **Top 3** des prédictions les plus probables sous forme de barres de progression.

### Les 36 classes reconnues :
> apple, banana, beetroot, bell pepper, cabbage, capsicum, carrot, cauliflower, chilli pepper, corn, cucumber, eggplant, garlic, ginger, grapes, jalepeno, kiwi, lemon, lettuce, mango, onion, orange, paprika, pear, peas, pineapple, pomegranate, potato, raddish, soy beans, spinach, sweetcorn, sweetpotato, tomato, turnip, watermelon

---

### Stack Technique

| Rôle | Composant | Technologie |
|---|---|---|
| **IA & Core** | Framework de Deep Learning | TensorFlow 2.18 / Keras 3 |
| **Backend** | Serveur d'API REST | FastAPI & Uvicorn |
| **Frontend** | Interface Utilisateur | Streamlit |
| **DevOps** | Conteneurisation & Orchestration | Docker & Docker Compose |

---

### Lancement rapide avec Docker Compose

**Prérequis** : Docker et Docker Compose installés sur votre machine.

**1. Cloner le projet**

- git clone [https://github.com/Schaphath/Classifaction-Images-Project-Tuto.git](https://github.com/Schaphath/Classifaction-Images-Project-Tuto.git)

- cd Classifaction-Images-Project-Tuto


**2. Ajouter le modèle**

Le modèle entraîné n'est pas versionné dans Git. Placez-le ici avant de démarrer (sans lui, l'API ne démarre pas) :

- `Models_Save/Image_classify.keras`

Pour le produire, voir « Réentraîner le modèle » ci-dessous.

**3. Construire et lancer les conteneurs**

- docker compose up -d --build

Le premier démarrage peut prendre plusieurs minutes, le temps de charger TensorFlow.

---

**4. Ouvrir l'application**

- Rendez-vous sur : [http://localhost:8501](http://localhost:8501)

**Arrêter les conteneurs**

- docker compose down

---

### Réentraîner le modèle

1. Télécharger le jeu Kaggle et l'extraire dans `Fruits_Vegetables/` (sous-dossiers `train`, `validation` et `test`).
2. Installer les dépendances avec Python 3.11 : `pip install -r requirements.txt`
3. Préparer les images : `python src/prepare_data.py`
4. Entraîner et évaluer : `python src/train.py` (MobileNetV2) ou `python src/train.py --model cnn` (réseau du notebook)

Le modèle et ses mesures (`metrics.json`) sont écrits dans `Models_Save/`. Le modèle en place n'est remplacé que si le nouveau est au moins aussi précis sur la validation.

---

*Author : @Madiba*