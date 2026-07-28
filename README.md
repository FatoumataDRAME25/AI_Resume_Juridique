# AI_Resume_Juridique

## Présentation

**AI_Resume_Juridique** est une API REST développée avec **FastAPI** qui utilise un modèle d'intelligence artificielle de **Hugging Face** pour générer automatiquement des résumés de documents juridiques.

L'application permet de réduire des textes longs (contrats, conditions générales, rapports ou autres documents juridiques) en un résumé clair et synthétique afin de faciliter leur lecture et leur compréhension.

---

## Fonctionnalités

* Génération automatique de résumés à partir d'un texte.
* API REST développée avec FastAPI.
* Intégration d'un modèle de résumé Hugging Face.
* Gestion des paramètres de génération (`max_length`).
* Validation des données avec Pydantic.
* Documentation interactive avec Swagger UI.

---

## Technologies utilisées

* Python 3
* FastAPI
* Uvicorn
* Hugging Face Transformers
* PyTorch
* Pydantic

---

## Modèle utilisé

Le projet utilise le modèle :

* **facebook/bart-large-cnn**

Ce modèle est intégré via le pipeline **Transformers** pour générer automatiquement des résumés.

---

## Installation

```bash
git clone https://github.com/votre-utilisateur/AI_Resume_Juridique.git

cd AI_Resume_Juridique

python -m venv .env

source .env/bin/activate

pip install -r requirements.txt
```

---

## Lancer l'application

```bash
uvicorn app.main:app --reload
```

L'API est disponible à l'adresse :

```
http://127.0.0.1:8000
```

Documentation Swagger :

```
http://127.0.0.1:8000/docs
```

---

## Exemple de requête

```json
{
  "text": "Votre document juridique...",
  "max_length": 100
}
```

## Exemple de réponse

```json
{
  "summary": "Résumé généré automatiquement."
}
```

---

## Structure du projet

```text
AI_Resume_Juridique/
│
├── app/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   └── ...
│
├── requirements.txt
├── README.md
└── .env
```

---

## Améliorations futures

* Gestion automatique des documents très longs (chunking).
* Import de fichiers PDF.
* Support de modèles multilingues.
* Déploiement sur un serveur cloud.

---

## Auteur

**Aissata Sow, Assane Ndong Fall et Fatoumata Drame**

Projet réalisé dans le cadre d'une formation en Développement Web & IA.