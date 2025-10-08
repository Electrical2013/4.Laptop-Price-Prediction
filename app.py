# app.py
from flask import Flask, request, jsonify, render_template, redirect, url_for, flash
import pandas as pd
import numpy as np
import os, sys
import traceback

# try joblib first, then pickle
def load_model(path='pipe.pkl'):
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)

# ---------- Helper functions that replicate notebook preprocessing ----------
def parse_screen_resolution(screen_res):
    """
    Input examples:
      - '1920x1080'
      - '1920x1080 Touchscreen'
      - '1366x768 IPS'
    Returns: touchscreen (0/1), ips (0/1), ppi (float)
    If Inches is provided separately, prefer it; otherwise ppi=None.
    """
    s = str(screen_res) if screen_res is not None else ''
    touchscreen = 1 if 'Touchscreen' in s or 'touch' in s.lower() else 0
    ips = 1 if 'IPS' in s or 'ips' in s.lower() else 0

    # Try to extract resolution numbers
    import re
    m = re.search(r'(\d+)\s*[xX]\s*(\d+)', s)
    if m:
        x_res = int(m.group(1))
        y_res = int(m.group(2))
    else:
        x_res = np.nan
        y_res = np.nan

    return touchscreen, ips, x_res, y_res

def compute_ppi(x_res, y_res, inches):
    try:
        x = float(x_res)
        y = float(y_res)
        inches = float(inches)
        if np.isfinite(x) and np.isfinite(y) and inches > 0:
            return np.sqrt(x**2 + y**2) / inches
    except Exception:
        pass
    return np.nan

def parse_memory(mem_str):
    """
    Accept strings like:
      '256GB SSD', '1TB HDD', '256GB SSD + 1TB HDD', '128GB SSD + 128GB SSD'
    Return dictionary with HDD, SSD, Hybrid, Flash (in GB).
    This mirrors the notebook's Memory parsing approach.
    """
    if mem_str is None:
        mem_str = ''
    s = str(mem_str).upper()
    s = s.replace(' ', '')
    # convert TB to GB, e.g. 1TB -> 1000GB (the notebook used 1000 or 1024? original code used 1000/just replacements)
    # To be compatible, convert 'TB' -> '000' (as in your notebook transformation suggestion)
    s = s.replace('TB', '000GB')  # e.g. 1TB -> 1000GB
    parts = s.split('+')
    hdd = 0
    ssd = 0
    hybrid = 0
    flash = 0
    for p in parts:
        if 'HDD' in p:
            try:
                num = int(p.replace('HDD','').replace('GB',''))
                hdd += num
            except:
                pass
        elif 'SSD' in p:
            try:
                num = int(p.replace('SSD','').replace('GB',''))
                ssd += num
            except:
                pass
        elif 'HYBRID' in p:
            try:
                num = int(p.replace('HYBRID','').replace('GB',''))
                hybrid += num
            except:
                pass
        elif 'FLASH' in p:
            try:
                num = int(p.replace('FLASH','').replace('GB',''))
                flash += num
            except:
                pass
        else:
            # if only a number + unit present, assume SSD by default
            try:
                if 'GB' in p:
                    num = int(p.replace('GB',''))
                    ssd += num
            except:
                pass
    return {'HDD': hdd, 'SSD': ssd, 'Hybrid': hybrid, 'Flash_Storage': flash}

def derive_cpu_brand(cpu_str):
    s = str(cpu_str)
    s_low = s.lower()
    if 'intel' in s_low:
        if 'i7' in s_low: return 'Intel Core i7'
        if 'i5' in s_low: return 'Intel Core i5'
        if 'i3' in s_low: return 'Intel Core i3'
        return 'Other Intel Processor'
    if 'amd' in s_low:
        if 'ryzen' in s_low: return 'AMD Ryzen'
        return 'AMD Processor'
    return 'Other Processor'

def derive_gpu_brand(gpu_str):
    s = str(gpu_str).strip()
    parts = s.split()
    if len(parts) == 0:
        return 'Unknown'
    # Standardize brand capitalization (to match training data)
    brand = parts[0].capitalize()
    # The original notebook dropped ARM GPUs
    if brand.lower() == 'arm':
        return 'Unknown'
    return brand

def simplify_os(opstr):
    s = str(opstr)
    if 'Windows' in s:
        return 'Windows'
    if 'Mac' in s or 'macOS' in s or 'Mac OS X' in s:
        return 'Mac'
    return 'Others/No OS/Linux'

# ---------- End helpers ----------

# Config: if your notebook trained on log1p(target) set to True
USE_LOG_TARGET = True  # set to True, as notebook trained on np.log1p(Price)

# Load model/pipeline
MODEL_PATHS = ['pipe.pkl', 'model_pipeline.joblib', 'pipe.joblib']
model = None
for p in MODEL_PATHS:
    if os.path.exists(p):
        try:
            model = load_model(p)
            print("Loaded model from", p)
            MODEL_PATH = p
            break
        except Exception as e:
            print("Failed to load", p, e)
if model is None:
    print("Warning: No pipeline model file found in the working directory. Place 'pipe.pkl' or 'model_pipeline.joblib' next to app.py.")
    MODEL_PATH = None

# Create Flask app
app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET', 'replace-with-secure-key')

def preprocess_input_json(payload):
    """
    payload: dict with keys (some optional)
      - Company (str)
      - TypeName (str)
      - Inches (float)  # optional but recommended
      - ScreenResolution (str) or x_res & y_res optional
      - Cpu (str)
      - Ram (int or '8GB')
      - Memory (str)
      - Gpu (str)
      - OpSys (str)
      - Weight (float or '1.37kg')
    Returns: pandas.DataFrame with columns expected by the training pipeline:
      ['Company','TypeName','Ram','Weight','Touchscreen','Ips','ppi','Cpu brand','HDD','SSD','Hybrid','Flash_Storage','Gpu brand','os']
    """
    # default missing payload keys
    df_in = {}
    # direct mappings
    df_in['Company'] = payload.get('Company', '')
    df_in['TypeName'] = payload.get('TypeName', '')
    ram = payload.get('Ram', None)
    if ram is None:
        df_in['Ram'] = np.nan
    else:
        # accept '8GB' or number
        try:
            df_in['Ram'] = int(str(ram).upper().replace('GB',''))
        except:
            df_in['Ram'] = np.nan

    weight = payload.get('Weight', None)
    if weight is None:
        df_in['Weight'] = np.nan
    else:
        try:
            df_in['Weight'] = float(str(weight).lower().replace('kg',''))
        except:
            df_in['Weight'] = np.nan

    # Screen resolution parsing
    screen = payload.get('ScreenResolution', '')
    inches = payload.get('Inches', None)
    touch, ips, x_res, y_res = parse_screen_resolution(screen)
    # If inches provided and resolution exists, compute ppi
    if inches is None:
        # maybe inches included as string inside payload
        try:
            inches = float(payload.get('Inches', np.nan))
        except:
            inches = np.nan
    ppi = compute_ppi(x_res, y_res, inches) if (not np.isnan(x_res) and not np.isnan(y_res) and inches not in (None, np.nan)) else np.nan

    df_in['Touchscreen'] = touch
    df_in['Ips'] = ips
    df_in['ppi'] = ppi

    # CPU / GPU / OS
    df_in['Cpu brand'] = derive_cpu_brand(payload.get('Cpu',''))
    mem = payload.get('Memory', '')
    mem_parsed = parse_memory(mem)
    df_in['HDD'] = mem_parsed.get('HDD', 0)
    df_in['SSD'] = mem_parsed.get('SSD', 0)
    df_in['Hybrid'] = mem_parsed.get('Hybrid', 0)
    df_in['Flash_Storage'] = mem_parsed.get('Flash_Storage', 0)
    df_in['Gpu brand'] = derive_gpu_brand(payload.get('Gpu',''))
    df_in['os'] = simplify_os(payload.get('OpSys',''))

    # Build DataFrame with the same column order used in the notebook (as observed)
    cols = ['Company','TypeName','Ram','Weight','Touchscreen','Ips','ppi',
            'Cpu brand','HDD','SSD','Hybrid','Flash_Storage','Gpu brand','os']
    df_ready = pd.DataFrame([{c: df_in.get(c, np.nan) for c in cols}])
    return df_ready

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_form():
    try:
        form = request.form.to_dict()
        # For fields provided via form, they are strings. Convert Ram/Weight/Inches if present
        payload = {}
        # copy known keys
        for k in ['Company','TypeName','ScreenResolution','Inches','Cpu','Ram','Memory','Gpu','OpSys','Weight']:
            if k in form:
                payload[k] = form[k]
        df_ready = preprocess_input_json(payload)

        if model is None:
            flash("Model file not found on server. Place 'pipe.pkl' or 'model_pipeline.joblib' in the app directory.", "danger")
            return redirect(url_for('home'))

        # Predict
        y_pred = model.predict(df_ready)
        # if model was trained on log1p, inverse transform:
        if USE_LOG_TARGET:
            price = float(np.expm1(y_pred[0]))
        else:
            price = float(y_pred[0])

        # Format price nicely
        return render_template('index.html', prediction_text=f"Predicted Price: {price:,.2f}", input_values=form)
    except Exception as e:
        traceback.print_exc()
        flash("Error during prediction: " + str(e), "danger")
        return redirect(url_for('home'))

@app.route('/api/predict', methods=['POST'])
def predict_api():
    """
    JSON API:
    POST JSON with payload example:
    {
      "Company": "Dell",
      "TypeName": "Notebook",
      "Inches": 15.6,
      "ScreenResolution": "1920x1080",
      "Cpu": "Intel Core i7 8550U",
      "Ram": "8GB",
      "Memory": "256GB SSD + 1TB HDD",
      "Gpu": "NVIDIA GeForce GTX 1050",
      "OpSys": "Windows 10",
      "Weight": "2.2kg"
    }
    """
    try:
        payload = request.get_json(force=True)
        df_ready = preprocess_input_json(payload)
        if model is None:
            return jsonify({"success": False, "error": "Model file not found on server."}), 500
        pred = model.predict(df_ready)
        if USE_LOG_TARGET:
            pred_price = float(np.expm1(pred[0]))
        else:
            pred_price = float(pred[0])
        return jsonify({"success": True, "predicted_price": pred_price, "input": payload})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == '__main__':
    # Flask dev server
    app.run(host='0.0.0.0', port=5000, debug=True)
