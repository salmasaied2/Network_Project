# NetGuard: Network Traffic Anomaly Detection

Streamlit app for the team project (5 models + 1 hybrid). The live detector uses XGBoost
trained on CIC-IDS2017 + CSE-CIC-IDS2018.

## Files
| File | Source |
|---|---|
| `app.py`, `requirements.txt`, `.streamlit/config.toml` | this package |
| `results.csv` | all model results, taken from the notebook outputs |
| `model.json`, `preprocess.json`, `demo_2017.csv`, `demo_2018.csv` | created by the export cell in Colab |

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy (Streamlit Community Cloud)
1. Upload all files above to a GitHub repository.
2. On https://share.streamlit.io choose **Create app**, pick the repository and set the main file to `app.py`.
3. Under Advanced settings choose Python 3.13, then **Deploy**.
