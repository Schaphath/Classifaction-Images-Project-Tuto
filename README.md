

# 🍎 Fruits & Vegetables Classifier

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-2.18-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.42-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)

---

## Présentation du projet 

### Le Défi
Dans un supermarché, la pesée et la caisse des produits frais (fruits et légumes) reposent souvent sur la saisie manuelle d'un code ou la recherche dans de longs menus. Cela peut ralentir le passage en caisse et générer des erreurs. L'objectif de ce projet est de simplifier et d'accélérer ce processus en développant une application intelligente capable de reconnaître instantanément un fruit à partir d'une simple image (photo prise par une caméra à la caisse ou sur la balance).

### Les Données
Pour apprendre à l'ordinateur à "voir" et à différencier les produits, nous utilisons une base de données contenant plusieurs milliers d'images de chaque fruit commercialisé dans le supermarché. Ces images intègrent différentes conditions (variations de lumière, angles de vue, maturité du fruit) pour garantir la fiabilité de l'application sur le terrain.

### La Technologie
Nous construisons un modèle de vision par ordinateur basé sur le Deep Learning (apprentissage profond), une technologie d'intelligence artificielle particulièrement performante pour l'analyse d'images.

Les Outils : Pour concevoir et entraîner cette IA, nous utilisons TensorFlow et Keras, deux des technologies open-source les plus reconnues et robustes du marché.

### Du Laboratoire au déploiement
Une fois que l'IA a appris à identifier les fruits avec un excellent taux de précision, le projet ne s'arrête pas là : Le modèle est intégré dans une application concrète, "packagée" de manière moderne (via un conteneur Docker), puis déployée sur le Cloud. Cela permet à n'importe quel système de caisse ou application mobile de l'utiliser en temps réel.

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
| **IA & Core** | Framework de Deep Learning | TensorFlow 2.15 / Keras |
| **Backend** | Serveur d'API REST | FastAPI & Uvicorn |
| **Frontend** | Interface Utilisateur | Streamlit |
| **DevOps** | Conteneurisation & Orchestration | Docker & Docker Compose |

---

### Lancement rapide avec Docker Compose

**Prérequis** : Docker et Docker Compose installés sur votre machine.

**1. Cloner le projet**

- git clone [https://github.com/Schaphath/Images-Classification-Tensorflow-Keras-Tuto.git](https://github.com/Schaphath/Images-Classification-Tensorflow-Keras-Tuto.git)

- cd Images-Classification-Tensorflow-Keras-Tuto


**2. Build l'image Docker**

- docker build -t fruits-vegetables-classifier .


**3. Lancer le conteneur**

- docker-compose up -d
---

**4. Ouvrir l'application**

- Rendez-vous sur : [http://localhost:8501](http://localhost:8501)

**Arrêter le conteneur**

- docker-compose down

---

*Author : @Madiba*