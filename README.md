# Walmart Sales Prediction

Prédiction des ventes hebdomadaires des magasins Walmart à partir de variables économiques.
Module : **Analyse prédictive de données structurées par l'IA** — Certification Bac+4

---

## Structure

```
walmart_project/
├── data/
│   └── Walmart_Store_sales.csv
├── walmart_sales.ipynb
├── walmart_sales.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Objectif

Construire un modèle capable d'estimer les ventes hebdomadaires par store à partir de variables économiques (température, prix du carburant, CPI, chômage) et de features temporelles extraites de la date.

---

## Dataset

- **Source :** Kaggle / Jedha — Walmart Store Sales
- **Taille :** ~6 435 observations, 20 stores
- **Variable cible :** `Weekly_Sales` (en dollars)
- **Features :** Temperature, Fuel_Price, CPI, Unemployment, Store, Holiday_Flag, Date

---

## Pipeline

### Part 1 — EDA & Preprocessing
- Analyse exploratoire avec visualisations Plotly (distributions, scatter vs cible, corrélations)
- Suppression des lignes sans `Weekly_Sales` (pas d'imputation sur la cible)
- Extraction de features depuis `Date` : Year, Month, Day, DayOfWeek
- Suppression des outliers (±3σ) sur les variables numériques
- Pipeline sklearn : `OneHotEncoder` (Store, Holiday_Flag) + `StandardScaler` (numériques)

### Part 2 — Régression Linéaire (baseline)
- Entraînement sur 80% des données, évaluation sur 20%
- Métriques : R², MAE, RMSE
- Analyse des coefficients pour identifier les features importantes

### Part 3 — Régularisation
- Ridge et Lasso avec `GridSearchCV` (CV=5) pour optimiser `alpha`
- Comparaison Train R² / Test R² pour détecter l'overfitting

---

## Résultats

| Modèle | Train R² | Test R² | Test MAE |
|--------|----------|---------|----------|
| Régression Linéaire | 0.987 | 0.931 | 127 770 $ |
| Ridge (α=0.1) | 0.982 | 0.937 | 117 536 $ |
| **Lasso (α=1000)** | **0.984** | **0.944** | **114 353 $** |

**Conclusion :** Lasso obtient le meilleur Test R² grâce à la sélection automatique de features. La variable `Store` est le prédicteur dominant (facteur ×7 entre le store le plus faible et le plus fort).

---

## Installation

```bash
# Créer et activer l'environnement virtuel
python3 -m venv walmart
source walmart/bin/activate

# Installer les dépendances
pip install --upgrade pip
pip install -r requirements.txt

# Enregistrer le kernel Jupyter
python -m ipykernel install --user --name=walmart-env --display-name "Python (walmart)"

# Lancer le notebook
jupyter notebook walmart_sales.ipynb
```

> Placer le CSV dans le dossier `data/` avant d'exécuter.

---

## Dépendances principales

| Package | Version |
|---------|---------|
| pandas | 3.0.2 |
| numpy | 2.4.4 |
| scikit-learn | 1.8.0 |
| plotly | 6.7.0 |
| jupyter | 1.1.1 |