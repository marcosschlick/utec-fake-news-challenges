# UTEC Fake News Challenges

Solutions for two machine learning challenges from the UTEC AI Challenge platform, both focused on binary fake news classification evaluated by macro F1-score.

## Challenges

### Challenge 1: FN - Fake News (`challenge-1/`)

Predict whether political statements are true or false (`Etiqueta`) from statement text and speaker history.

- Dataset: `df_data.csv` (train) and `test_data.csv` (test), with statement text (`Declaracion`), topic, speaker metadata, and prior true/false statement counts (`Cantidad Verdadera`, `Cantidad Falsa`).
- Feature engineering: builds `Total_Declaraciones`, `Ratio_Verdadero`, and a Laplace-smoothed `Credibilidad` score from each speaker's past record.
- Model: `ColumnTransformer` combining TF-IDF (`max_features=1000`, unigrams and bigrams) with `StandardScaler` on numeric features, followed by a `RandomForestClassifier` tuned with 3-fold `GridSearchCV`.
- Output: writes predictions to `challenge-1/dataset/test_data_con_etiqueta.csv`.

### Challenge 2: IA Transparente (`challenge-2/`)

Detect fake news (`prediccion`) and explain why individual predictions were made.

- Dataset: `df_train.csv` and `df_test.csv` containing statements, keywords, related tweets, and majority labels.
- Feature engineering: adds length and word count for statements, tweet length, hashtag and mention flags, and keyword counts.
- Model: `ColumnTransformer` combining TF-IDF (`max_features=5000`, unigrams and bigrams) with `StandardScaler`, followed by a two-layer `MLPClassifier` (`100, 50` units with `early_stopping=True`).
- Explainability: uses `shap.KernelExplainer` on 100 test samples (with 100 training samples as background) to extract the top 5 features influencing each prediction.
- Outputs: writes `test_data_con_prediccion.csv` and `explicaciones_shap_muestra.csv` inside `challenge-2/dataset/`.

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── challenge-1/
│   ├── requirements.txt
│   ├── dataset/
│   │   ├── df_data.csv
│   │   └── test_data.csv
│   └── src/
│       └── script.ipynb
└── challenge-2/
    ├── requirements.txt
    └── src/
        └── script.ipynb
```

The Challenge 1 datasets (~1 MB total) are included in the repository. The Challenge 2 CSV files (`df_train.csv` and `df_test.csv`, ~42 MB combined) are ignored by Git; place them in `challenge-2/dataset/` before running the second notebook.

## How to Run

Each challenge has its own `requirements.txt`. From either `challenge-1/` or `challenge-2/`:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook src/script.ipynb
```

On Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook src/script.ipynb
```

Run the notebook cells in order to train the model and generate the prediction CSV files.
