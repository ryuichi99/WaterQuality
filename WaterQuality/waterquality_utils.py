"""Modul bersama untuk notebook dan aplikasi WaterQuality."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
TARGET = "Potability"

# Ambang pedoman (pendekatan kasar untuk fitur turunan; verifikasi sumber di laporan).
# Format: nama -> (kondisi lolos/aman min, maks, keterangan)
GUIDELINES = {
    "ph": (6.5, 8.5, "pH idealnya 6,5-8,5"),
    "Turbidity": (None, 5.0, "Kekeruhan sebaiknya di bawah 5 NTU"),
    "Sulfate": (None, 250.0, "Sulfat sebaiknya di bawah 250 mg/L"),
    "Chloramines": (None, 4.0, "Kloramin sebaiknya di bawah 4 mg/L"),
    "Trihalomethanes": (None, 80.0, "THM sebaiknya di bawah 80 ug/L"),
    "Solids": (None, 1000.0, "Zat padat terlarut sebaiknya di bawah 1000 mg/L"),
}

INFO_COLS = ("ph", "Turbidity", "Trihalomethanes")  # hanya info, tidak masuk model

def violations(row, cols=INFO_COLS):
    """Daftar parameter yang di luar rentang pedoman (NaN dianggap tidak diketahui)."""
    out = []
    for col in cols:
        lo, hi, note = GUIDELINES[col]
        v = row.get(col)
        if v is None or pd.isna(v):
            continue
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            out.append(col)
    return out

class GuidelineFeatures(BaseEstimator, TransformerMixin):
    """Menambah fitur: jumlah parameter di luar pedoman (n_out_of_range)."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = pd.DataFrame(X).copy()
        n = np.zeros(len(X))
        for col, (lo, hi, _) in GUIDELINES.items():
            v = X[col]
            bad = pd.Series(False, index=X.index)
            if lo is not None:
                bad |= v < lo
            if hi is not None:
                bad |= v > hi
            n += bad.fillna(False).to_numpy()
        X["n_out_of_range"] = n
        return X


def explain_occlusion(model, row, medians):
    """Penjelasan per sampel: perubahan probabilitas kelas 1 bila satu fitur diganti nilai median data latih.
    Nilai positif = fitur itu mendorong ke kelas 1; negatif = mendorong ke kelas 0."""
    row = pd.DataFrame([row])[FEATURES]
    p_full = model.predict_proba(row)[0, 1]
    out = {}
    for f in FEATURES:
        alt = row.copy()
        alt[f] = medians[f]
        out[f] = p_full - model.predict_proba(alt)[0, 1]
    return p_full, out

def out_of_training_range(row, lo, hi):
    """Fitur yang nilainya di luar rentang min-maks data latih."""
    return [f for f in FEATURES if pd.notna(row[f]) and (row[f] < lo[f] or row[f] > hi[f])]

UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.40, 0.60
