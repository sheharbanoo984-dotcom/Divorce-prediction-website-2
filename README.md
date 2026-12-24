# Relationship Assessment Prediction Demo (Streamlit)

A beginner-friendly Streamlit website using the two files supplied:
- `divorce_prediction_model.pkl` — trained Random Forest model
- `reference.tsv` — 54 question/statement descriptions

## Run on your computer

1. Install Python 3.10 or 3.11.
2. Extract this ZIP folder.
3. Open a terminal/Command Prompt inside the extracted folder.
4. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. Streamlit will show a local URL (usually http://localhost:8501). Open it in your browser.

## Deploy with GitHub + Streamlit Community Cloud

1. Create a new GitHub repository.
2. Upload `app.py`, `requirements.txt`, `reference.tsv`, and `divorce_prediction_model.pkl`.
3. Open Streamlit Community Cloud and sign in with GitHub.
4. Choose **New app**, select your repository and branch, and set the main file path to `app.py`.
5. Deploy.

Keep the model and reference file in the repository root beside `app.py`.

## Important notes

- The reference file has 54 statements and is pipe-delimited (`|`) although its extension is `.tsv`.
- The model expects 54 features named `Q1` through `Q54`.
- The interface uses a 0–4 answer scale. The uploaded reference file does not specify the scoring range, so verify it against the original dataset/data dictionary before using the app for anything beyond a classroom demo.
- The uploaded model contains numeric classes `0` and `1`, but the supplied files do not include a class-label mapping. The app therefore displays numeric classes and does not claim which one means divorced or not divorced.
- This is an educational ML demonstration, not a clinical assessment or a basis for personal decisions.
- The model was serialized with scikit-learn 1.6.1, so `requirements.txt` pins that version for compatibility.

## Project files

```text
divorce_prediction_streamlit/
├── app.py
├── divorce_prediction_model.pkl
├── reference.tsv
├── requirements.txt
├── README.md
└── .gitignore
```
