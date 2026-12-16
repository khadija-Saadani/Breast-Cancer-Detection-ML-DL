# Breast Cancer Detection — ML & DL

An educational Streamlit application that demonstrates breast-tumor classification with several traditional machine-learning and deep-learning models. It includes an interactive predictor, a model-comparison dashboard, and a small feature-importance view.

> **Important:** This project is for education and demonstration only. It is not a medical device and must not be used to diagnose cancer, guide treatment, or replace advice from a qualified healthcare professional. A model's displayed probability is not a patient's clinical risk.

## Demo

[Open the live Streamlit app](https://breast-cancer-detection-ml-dl-theqp9nrnvfwcvetnjohds.streamlit.app/)

<video src="https://github.com/user-attachments/assets/9cc20583-a3d5-4186-81c8-c2f411f3576f" controls width="100%"></video>

## What the app does

The app loads pre-trained models and presents three tabs:

### 1. Predictor

- Choose a model and enter eight measurements: mean radius, mean texture, mean perimeter, mean area, mean smoothness, mean concavity, mean concave points, and worst radius.
- The other 22 input features are filled with their stored dataset averages.
- The selected model returns a score displayed as the **model-estimated probability of malignant**.
- A decision-threshold slider (default `0.50`) determines whether the app labels the result `MALIGNANT` or `BENIGN`. Changing the threshold changes the label, not the underlying model score.
- The DNN models use the saved feature scaler before prediction.

### 2. Model comparison

- Shows a test-set leaderboard for the saved predictions at a fixed threshold of `0.50`: accuracy, precision, recall, F1, ROC AUC, and average precision (AP).
- Plots ROC and precision–recall curves for the saved test-set predictions.
- Displays a confusion matrix for a selected model. Its threshold can be adjusted independently.

### 3. Explainability

- Shows the five largest Random Forest feature importances.
- Shows the five Logistic Regression coefficients with the greatest absolute magnitude.
- Lists features that appear in both groups.

These are model-specific summaries, not causal explanations.

## Models and files

The app expects the following files under `models/`:

| File | Purpose |
| --- | --- |
| `logreg.joblib` | Logistic Regression pipeline |
| `svm.joblib` | SVM model |
| `knn.joblib` | K-Nearest Neighbors model |
| `dt.joblib` | Decision Tree model |
| `rf.joblib` | Random Forest model |
| `xgb.json` | XGBoost model loaded with `XGBClassifier.load_model` |
| `mlp.keras` | DNN model named `DNN_MLP` in the app |
| `dnn_reg.keras` | DNN model named `DNN_Reg` in the app |
| `scaler_dnn.joblib` | Feature scaler used by the DNN models |
| `extras.joblib` | Feature names, feature averages, labels, and saved test-set predictions |
| `xgb.joblib` | Additional serialized XGBoost artifact; the app currently loads `xgb.json` instead |

Keep the `models/` folder beside `app.py` and preserve these filenames. The app loads the models when it starts and caches them for the Streamlit session.

## Requirements

- Python installed in a version compatible with the packages in `requirements.txt`, especially `tensorflow-cpu==2.21.0`.
- The packages listed in `requirements.txt`.
- All model files listed above.

## Run locally

Open a terminal in the project folder and create a virtual environment:

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL in the terminal (usually `http://localhost:8501`). Open that URL in a browser. Stop the app with `Ctrl+C` in the terminal.

## Project structure

```text
.
├── app.py
├── requirements.txt
└── models/
    ├── dnn_reg.keras
    ├── dt.joblib
    ├── extras.joblib
    ├── knn.joblib
    ├── logreg.joblib
    ├── mlp.keras
    ├── rf.joblib
    ├── scaler_dnn.joblib
    ├── svm.joblib
    ├── xgb.joblib
    └── xgb.json
```

## Data, evaluation, and limitations

The app describes itself as an educational demo based on the Breast Cancer Wisconsin dataset. It uses pre-trained artifacts; this repository does not include a training script or a separate raw dataset. The leaderboard and plots are calculated from test labels and predictions stored in `models/extras.joblib`, rather than training models when the app launches.

The predictor only asks the user to enter eight measurements and substitutes saved averages for the remaining features. This makes the interface easier to explore, but it does not represent a complete clinical assessment. Model performance on a stored test set does not guarantee performance on new patients, other populations, or data collected using different equipment or processes. The models and their outputs should not be used for healthcare decisions.

