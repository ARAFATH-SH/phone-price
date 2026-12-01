# Phone Price Class Predictor (BDT) — Flask website

## Folder structure
```
phone_price_app/
├── app.py                      # Flask backend: loads model, validates input, predicts
├── requirements.txt            # Python libraries
├── model/
│   └── phone_price_model.joblib   # copy here from the notebook folder
├── templates/
│   └── index.html              # the single page (form + result)
└── static/
    └── style.css               # page styling
```

## Run locally
1. Run the notebook first. It creates `phone_price_model.joblib`.
2. Copy that file into `phone_price_app/model/`.
3. Open a terminal in `phone_price_app/` and create a virtual environment (optional but recommended):
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv venv` then `source venv/bin/activate`
4. Set the scikit-learn version in `requirements.txt` to match the notebook, then:
   `pip install -r requirements.txt`
5. Start the app: `python app.py`
6. Open http://127.0.0.1:5000 in your browser.
7. Click **Fill sample phone** → **Predict**.

## Common errors
- `FileNotFoundError ... phone_price_model.joblib` → the model file is not in the `model/` folder.
- Warning/error about scikit-learn version when loading → install the same version used in the notebook.
- `Address already in use` → another app uses port 5000; change to `app.run(debug=True, port=5001)`.
