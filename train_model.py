"""
Step 1: train_model.py
Trains an ML model to predict antenna dimensions and performance from frequency.

Strategy:
  - Filter only configurations where S11 < -10 dB (valid operating points)
  - For each of the 181 frequency steps (1.0 to 10.0 GHz, step 0.05 GHz),
    aggregate the mean dimensions and best/avg/min performance metrics
  - Train Gradient Boosting: frequency -> dimensions + performance
  - Reports overall and per-target R2 on a random 15% hold-out of the frequency steps
    (see models/meta.json; most targets score above 0.97, but s11_max scores below zero)

Run: python train_model.py
"""

import pandas as pd
import numpy as np
import joblib, json, os
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

# 1. LOAD DATA
print("Loading dataset...")
df = pd.read_csv("dataset.csv")
print(f"  Total rows: {len(df):,}  |  Freq range: {df['Freq [GHz]'].min()} to {df['Freq [GHz]'].max()} GHz")

# 2. FILTER GOOD OPERATING POINTS (S11 < -10 dB = less than 10% power reflected)
good = df[df['dB(S(1,1)) []'] < -10].copy()
print(f"  Valid configs (S11 < -10 dB): {len(good):,}")

# 3. AGGREGATE PER FREQUENCY — gives one representative row per freq step
agg = good.groupby('Freq [GHz]').agg(
    fl_mean   = ('fl [mm]',           'mean'),
    fw_mean   = ('fw [mm]',           'mean'),
    h3_mean   = ('h3 [mm]',           'mean'),
    pl_mean   = ('pl [mm]',           'mean'),
    pw_mean   = ('pw [mm]',           'mean'),
    r1_mean   = ('r1 [mm]',           'mean'),
    w3_mean   = ('w3 [mm]',           'mean'),
    s11_best  = ('dB(S(1,1)) []',     'min'),
    s11_avg   = ('dB(S(1,1)) []',     'mean'),
    s11_max   = ('dB(S(1,1)) []',     'max'),
    gain_best = ('Gain (dBi)',         'max'),
    gain_avg  = ('Gain (dBi)',         'mean'),
    gain_min  = ('Gain (dBi)',         'min'),
    dir_best  = ('Directivity (dBi)', 'max'),
    dir_avg   = ('Directivity (dBi)', 'mean'),
    dir_min   = ('Directivity (dBi)', 'min'),
).reset_index()

print(f"  Training samples (frequency steps): {len(agg)}")

# 4. DEFINE FEATURES & TARGETS
DIM_TARGETS  = ['fl_mean','fw_mean','h3_mean','pl_mean','pw_mean','r1_mean','w3_mean']
PERF_TARGETS = ['s11_best','s11_avg','s11_max','gain_best','gain_avg','gain_min','dir_best','dir_avg','dir_min']
ALL_TARGETS  = DIM_TARGETS + PERF_TARGETS

TARGET_LABELS = {
    'fl_mean':   'Feed Length fl (mm)',
    'fw_mean':   'Feed Width fw (mm)',
    'h3_mean':   'Rect. Height h3 (mm)',
    'pl_mean':   'Port Length pl (mm)',
    'pw_mean':   'Port Width pw (mm)',
    'r1_mean':   'Patch Radius r1 (mm)',
    'w3_mean':   'Rect. Width w3 (mm)',
    's11_best':  'Min S11 dB (Best)',
    's11_avg':   'Avg S11 dB',
    's11_max':   'Max S11 dB',
    'gain_best': 'Best Gain dBi',
    'gain_avg':  'Avg Gain dBi',
    'gain_min':  'Min Gain dBi',
    'dir_best':  'Best Directivity dBi',
    'dir_avg':   'Avg Directivity dBi',
    'dir_min':   'Min Directivity dBi',
}

X = agg[['Freq [GHz]']].values
Y = agg[ALL_TARGETS].values

# 5. SPLIT & SCALE
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.15, random_state=42)
scaler_X = StandardScaler()
X_train_s = scaler_X.fit_transform(X_train)
X_test_s  = scaler_X.transform(X_test)

# 6. TRAIN
print("\nTraining Gradient Boosting model...")
base = GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.9, random_state=42)
model = MultiOutputRegressor(base, n_jobs=-1)
model.fit(X_train_s, Y_train)

# 7. EVALUATE
Y_pred      = model.predict(X_test_s)
r2_overall  = r2_score(Y_test, Y_pred, multioutput='uniform_average')
mse_overall = mean_squared_error(Y_test, Y_pred, multioutput='uniform_average')
r2_per      = r2_score(Y_test, Y_pred, multioutput='raw_values')

print(f"\nModel Performance:")
print(f"  Overall R2  : {r2_overall:.4f}  ({r2_overall*100:.1f}%)")
print(f"  Overall MSE : {mse_overall:.6f}")
print(f"\nPer-target R2 scores:")
for name, score in zip(ALL_TARGETS, r2_per):
    flag = "OK" if score >= 0.90 else "WARN"
    print(f"  [{flag}] {TARGET_LABELS[name]:30s}: {score:.4f}")

# 8. SAVE MODEL & META
os.makedirs("models", exist_ok=True)
joblib.dump(model,    "models/antenna_model.pkl")
joblib.dump(scaler_X, "models/scaler_X.pkl")

meta = {
    "dim_targets":   DIM_TARGETS,
    "perf_targets":  PERF_TARGETS,
    "all_targets":   ALL_TARGETS,
    "target_labels": TARGET_LABELS,
    "freq_min":      float(agg['Freq [GHz]'].min()),
    "freq_max":      float(agg['Freq [GHz]'].max()),
    "r2_overall":    float(r2_overall),
    "mse_overall":   float(mse_overall),
    "r2_per_target": {n: float(s) for n, s in zip(ALL_TARGETS, r2_per)},
}
with open("models/meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"\nSaved: models/antenna_model.pkl, scaler_X.pkl, meta.json")
print(f"\nDone! R2 = {r2_overall*100:.1f}%")
print(f"Next: streamlit run app.py")
# 9. CREATE LOOKUP TABLE FOR STREAMLIT APP
print("\nCreating lookup table...")

lookup = good.groupby('Freq [GHz]').agg({
    'r1 [mm]': 'mean',
    'w3 [mm]': 'mean',
    'h3 [mm]': 'mean',
    'fl [mm]': 'mean',
    'fw [mm]': 'mean',
    'pw [mm]': 'mean',
    'pl [mm]': 'mean',
    'dB(S(1,1)) []': 'mean',
    'Gain (dBi)': 'mean',
    'Directivity (dBi)': 'mean'
}).reset_index()

lookup.to_csv("models/best_config_lookup.csv", index=False)

print("Saved: models/best_config_lookup.csv")