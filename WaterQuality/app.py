import joblib, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from waterquality_utils import *

st.set_page_config(page_title="WaterQuality", page_icon="💧", layout="wide")

@st.cache_resource
def load():
    return joblib.load("model.joblib")
art = load()
model, med, lo, hi = art["model"], art["medians"], art["lo"], art["hi"]

LABEL = {"ph": "pH", "Hardness": "Kesadahan (Hardness)", "Solids": "Zat padat terlarut (Solids)",
         "Chloramines": "Kloramin", "Sulfate": "Sulfat", "Conductivity": "Daya hantar listrik",
         "Organic_carbon": "Karbon organik", "Trihalomethanes": "Trihalometana", "Turbidity": "Kekeruhan (Turbidity)"}
OPTIONAL = ["ph", "Sulfate", "Trihalomethanes"]  # kolom yang di dataset memang sering kosong

# Contoh sampel (nilai tipikal dari data latih; bukan data nyata seseorang)
EXAMPLES = {"Nilai tipikal (median data latih)": dict(med),
            "pH rendah, kekeruhan tinggi": {**med, "ph": 5.2, "Turbidity": 5.8}}

st.title(" WaterQuality")
st.caption("Klasifikasi kondisi sampel air berdasarkan pola pada dataset Water Potability.")
st.warning("**Bukan alat uji laboratorium dan bukan sertifikasi kelayakan minum.** Hasil hanya menunjukkan "
           "kemiripan dengan pola label pada dataset. Untuk keputusan minum air, gunakan uji laboratorium resmi.")

with st.sidebar:
    st.header("Input parameter")
    ex = st.selectbox("Isi cepat dengan contoh", list(EXAMPLES))
    base = EXAMPLES[ex]
    vals = {}
    for f in FEATURES:
        step = 0.1 if f in ("ph", "Chloramines", "Organic_carbon", "Turbidity") else 1.0
        if f in OPTIONAL:
            unknown = st.checkbox(f"{LABEL[f]}: tidak diketahui", key=f"u_{f}_{ex}")
            if unknown:
                vals[f] = float("nan"); continue
        vals[f] = st.number_input(LABEL[f], value=float(round(base[f], 2)), step=step, key=f"{f}_{ex}",
                                  help=f"Rentang data latih: {lo[f]:.1f} sampai {hi[f]:.1f}")
    go = st.button("Klasifikasikan", type="primary", use_container_width=True)

if not go:
    st.info("Isi parameter di panel kiri lalu tekan **Klasifikasikan**. Parameter yang tidak diketahui "
            "(pH, Sulfat, Trihalometana) boleh dikosongkan; model mengisinya dengan median data latih.")
    st.stop()

row = pd.Series(vals)
p, contrib = explain_occlusion(model, row, med)
if UNCERTAIN_LOW <= p <= UNCERTAIN_HIGH:
    status, fn = "🟡 Tidak yakin", st.warning
    msg = "Model tidak cukup yakin. Pada data uji, prediksi di zona ini jauh kurang andal. Jangan jadikan dasar keputusan."
elif p > UNCERTAIN_HIGH:
    status, fn = "🟢 Mirip pola berlabel 'layak' (kelas 1)", st.success
    msg = "Pola parameter mirip sampel yang di dataset berlabel layak. Ini bukan jaminan air aman."
else:
    status, fn = "🔴 Mirip pola berlabel 'tidak layak' (kelas 0)", st.error
    msg = "Pola parameter mirip sampel yang di dataset berlabel tidak layak. Ini bukan diagnosis; lakukan uji laboratorium."

c1, c2 = st.columns([1, 1.4])
with c1:
    st.subheader("Hasil")
    fn(f"**{status}**")
    st.metric("Probabilitas kelas 1 (menurut label)", f"{p:.0%}")
    st.progress(float(p))
    st.write(msg)
    m = art["metrics"]
    st.caption(f"Kinerja model pada data uji: akurasi {m['Akurasi']:.0%} (baseline mayoritas {art['baseline']['Akurasi']:.0%}), "
               f"F1 kelas 1 {m['F1']:.2f}. Model hanya sedikit lebih baik daripada menebak kelas mayoritas.")

with c2:
    st.subheader("Mengapa hasilnya begitu?")
    s = pd.Series(contrib).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh([LABEL[i] for i in s.index], s.values, color=["#c0392b" if v < 0 else "#27ae60" for v in s.values])
    ax.axvline(0, color="#444", lw=.8); ax.set_xlabel("Pengaruh pada probabilitas kelas 1 (poin)")
    st.pyplot(fig)
    top = pd.Series(contrib).abs().sort_values(ascending=False).index[:2]
    st.write("Faktor paling berpengaruh: " + ", ".join(
        f"**{LABEL[t]}** ({'mendorong ke kelas 1' if contrib[t] > 0 else 'mendorong ke kelas 0'})" for t in top) + ".")
    st.caption("Cara hitung: tiap parameter diganti nilai median data latih, lalu dilihat perubahan probabilitas. "
               "Ini penjelasan perkiraan, bukan hubungan sebab-akibat.")

st.divider()
oor = out_of_training_range(row, lo, hi)
if oor:
    st.warning(" Di luar rentang data latih: " + ", ".join(LABEL[f] for f in oor) +
               ". Model belum pernah melihat nilai seperti ini, jadi hasilnya kurang bisa dipercaya.")
if row.isna().any():
    st.info("Parameter tidak diketahui diisi median data latih: " + ", ".join(LABEL[f] for f in row.index[row.isna()]) +
            ". Pada data uji, sampel dengan banyak nilai kosong lebih sering salah.")
v = violations(row)
with st.expander("Perbandingan dengan nilai pedoman umum (informasi saja, tidak memengaruhi model)"):
    if v:
        for f in v: st.write(f"• **{LABEL[f]}** di luar rentang: {GUIDELINES[f][2]}")
    else:
        st.write("Parameter yang dicek (pH, kekeruhan, trihalometana) berada dalam rentang pedoman umum.")
    st.caption("Ambang bersifat umum dan perlu diverifikasi terhadap standar yang berlaku.")

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #f4f9fc 0%, #e8f4f8 100%);
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border-radius: 16px !important;
        border: 1px solid #d6eaf8 !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.04) !important;
        padding: 0.5rem;
    }

    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #d6eaf8;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0077b6, #0096c7);
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1rem;
        font-weight: 600;
        letter-spacing: 0.3px;
        transition: all 0.25s ease;
        box-shadow: 0 4px 12px rgba(0, 119, 182, 0.25);
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0, 119, 182, 0.35);
    }

    div[data-testid="stMetric"] {
        background-color: #f0f8ff;
        padding: 1rem;
        border-radius: 12px;
        border-left: 5px solid #0077b6;
    }
    div[data-testid="stMetricValue"] {
        color: #023e8a;
        font-weight: 700;
    }

    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00b4d8, #0077b6);
        border-radius: 10px;
    }

    div[data-testid="stExpander"] {
        background-color: #ffffff;
        border-radius: 12px;
        border: 1px solid #d6eaf8;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
    }
</style>
""", unsafe_allow_html=True)
