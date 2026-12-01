"""
Phone Price Class Predictor (Bangladesh, BDT) - single page Flask website

Flow: user enters specs + picks brand/chipset -> POST / -> one-row DataFrame
      -> pipeline.predict() -> page shows class name and its taka range.

The saved pipeline already contains the imputer, scaler and one-hot encoder,
so we do NOT preprocess the input here (doing it twice would break predictions).
"""
import os

import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# 1. Load the model bundle ONCE at startup (faster than loading per request)
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'phone_price_model.joblib')
bundle = joblib.load(MODEL_PATH)
pipeline = bundle['pipeline']                 # imputer + scaler + one-hot + model
NUM_FEATURES = bundle['num_features']         # numeric column names (training order)
CAT_FEATURES = bundle['cat_features']         # ['brand', 'chipset']
FEATURES = NUM_FEATURES + CAT_FEATURES        # exact column order used in training
CLASS_NAMES = bundle['class_names']           # ['Budget', 'Mid-range', ...]
CLASS_RANGES = bundle['class_ranges']         # ['৳9,000 – ৳28,000', ...]
CHOICES = {'brand': bundle['brands'], 'chipset': bundle['chipsets']}   # dropdown options
RANGES = bundle['num_ranges']                 # (min, max) of each numeric feature in the data

# ---------------------------------------------------------------------------
# 2. Labels, units, step and a sample phone for the numeric inputs.
#    min/max come from the dataset (RANGES), so the form only accepts values
#    the model has seen. Inputs far outside them would make predictions unreliable.
# ---------------------------------------------------------------------------
NUM_FIELDS = {
    'ram_gb':       {'label': 'RAM',                    'unit': 'GB',     'step': 1,    'sample': 8},
    'storage_gb':   {'label': 'Storage',                'unit': 'GB',     'step': 1,    'sample': 256},
    'front_cam_mp': {'label': 'Front camera',           'unit': 'MP',     'step': 1,    'sample': 32},
    'back_cam_mp':  {'label': 'Main back camera',       'unit': 'MP',     'step': 1,    'sample': 50},
    'n_back_cams':  {'label': 'Number of back cameras', 'unit': '',       'step': 1,    'sample': 3},
    'battery_mah':  {'label': 'Battery',                'unit': 'mAh',    'step': 1,    'sample': 5000},
    'screen_in':    {'label': 'Screen size',            'unit': 'inches', 'step': 0.01, 'sample': 6.7},
    'weight_g':     {'label': 'Weight',                 'unit': 'g',      'step': 1,    'sample': 190},
    'launch_year':  {'label': 'Launch year',            'unit': '',       'step': 1,    'sample': 2024},
}
for name, f in NUM_FIELDS.items():
    f['min'], f['max'] = RANGES[name]

CAT_FIELDS = {
    'brand':   {'label': 'Brand',         'sample': 'Samsung'},
    'chipset': {'label': 'Chipset maker', 'sample': 'Qualcomm'},
}

assert set(NUM_FIELDS) == set(NUM_FEATURES) and set(CAT_FIELDS) == set(CAT_FEATURES)


def clean(x):
    """Show 8.0 as 8 in the form (keeps 6.7 as 6.7)."""
    return int(x) if isinstance(x, float) and x.is_integer() else x


def read_and_validate(form):
    """Convert form text to numbers, check ranges and dropdown values. Returns (values, errors)."""
    values, errors = {}, []
    for name, f in NUM_FIELDS.items():
        raw = form.get(name, '').strip()
        if raw == '':
            errors.append(f"{f['label']} is required.")
            continue
        try:
            value = float(raw)                       # form data always arrives as text
        except ValueError:
            errors.append(f"{f['label']} must be a number.")
            continue
        if not f['min'] <= value <= f['max']:
            errors.append(f"{f['label']} must be between {clean(f['min'])} and {clean(f['max'])}.")
        values[name] = clean(value)
    for name, f in CAT_FIELDS.items():
        value = form.get(name, '')
        if value not in CHOICES[name]:               # only accept options the model knows
            errors.append(f"Please choose a {f['label'].lower()}.")
        values[name] = value
    return values, errors


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction, errors, values = None, [], {}

    if request.method == 'POST':                     # user clicked Predict
        values, errors = read_and_validate(request.form)
        if not errors:
            # One-row DataFrame with the SAME column names/order as training
            row = pd.DataFrame([[values[c] for c in FEATURES]], columns=FEATURES)
            class_id = int(pipeline.predict(row)[0])         # pipeline preprocesses internally
            prediction = {'id': class_id, 'name': CLASS_NAMES[class_id],
                          'range': CLASS_RANGES[class_id]}

    return render_template('index.html', num_fields=NUM_FIELDS, cat_fields=CAT_FIELDS,
                           choices=CHOICES, values=values, prediction=prediction, errors=errors,
                           all_classes=list(zip(CLASS_NAMES, CLASS_RANGES)),
                           model_name=bundle['model_name'], rate=bundle['inr_to_bdt'], clean=clean)


if __name__ == '__main__':
    app.run(debug=True)      # debug=True only for local development
