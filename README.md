# Salary Prediction — Kazakhstan Job Market (hh.kz)

Streamlit web app for the KBTU Data Mining final project. Enter a vacancy (title, city, role,
experience, skills, …) and get the expected monthly salary in KZT with a calibrated 80% range.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model
Download `0000.parquet` from the Hugging Face dataset
`chagatai-htr/headhunter-kazakhstan-all-regions`, then:
```bash
pip install pyarrow
python train.py path/to/0000.parquet   # writes model/model.joblib
```

The deployed model is the notebook's round-2 gradient boosting without the
sentence-embedding features (so it runs without PyTorch on free hosting).

### Work schedule features
hh.kz has no separate field for the work pattern or shift hours, so `features.extract_schedule`
pulls them from the vacancy text: work pattern (5/2, 2/2, 6/1, 1/3, rotation), shift start hour,
shift length and a night-shift flag. In the app these are entered directly.
