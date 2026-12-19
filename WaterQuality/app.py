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

PARAM_DESCRIPTIONS = {
    "ph": "Tingkat keasaman atau kebasaan air; nilai netral umumnya berada di sekitar 6,5–8,5.",
    "Hardness": "Kandungan mineral kalsium dan magnesium terlarut dalam air.",
    "Solids": "Total padatan terlarut (TDS) termasuk garam, mineral, dan logam terlarut.",
    "Chloramines": "Senyawa disinfektan hasil reaksi klorin dan amonia pada pengolahan air.",
    "Sulfate": "Ion sulfat alami atau industri; kadar tinggi dapat memengaruhi rasa dan pencernaan.",
    "Conductivity": "Kemampuan air menghantarkan arus listrik yang berkaitan dengan ion terlarut.",
    "Organic_carbon": "Jumlah karbon dari senyawa organik terlarut maupun tersuspensi.",
    "Trihalomethanes": "Produk sampingan disinfeksi yang terbentuk saat klorin bereaksi dengan bahan organik.",
    "Turbidity": "Tingkat kekeruhan akibat partikel tersuspensi yang menyebarkan cahaya.",
}


def format_persen(nilai, desimal=1):
    try:
        return f"{float(nilai) * 100:.{desimal}f}%"
    except (TypeError, ValueError):
        return "-"


def format_angka(nilai, desimal=2):
    try:
        if pd.isna(nilai):
            return "Kosong (median)"
        return f"{float(nilai):.{desimal}f}"
    except (TypeError, ValueError):
        return "-"


def klasifikasi_rentang_fitur(seri_input, batas_bawah, batas_atas):
    ringkasan = []
    for fitur in FEATURES:
        nilai = seri_input.get(fitur, float("nan"))
        lo_val = batas_bawah.get(fitur, float("nan"))
        hi_val = batas_atas.get(fitur, float("nan"))

        if pd.isna(nilai):
            status_posisi = "Diisi median"
        elif pd.notna(lo_val) and pd.notna(hi_val):
            if nilai < lo_val:
                status_posisi = "Di bawah rentang latih"
            elif nilai > hi_val:
                status_posisi = "Di atas rentang latih"
            else:
                status_posisi = "Dalam rentang latih"
        else:
            status_posisi = "Tidak terukur"

        ringkasan.append({
            "Parameter": LABEL.get(fitur, fitur),
            "Nilai Input": format_angka(nilai, 2),
            "Min Latih": format_angka(lo_val, 2),
            "Max Latih": format_angka(hi_val, 2),
            "Status Rentang": status_posisi,
        })
    return pd.DataFrame(ringkasan)


def susun_tabel_kontribusi(kontribusi_dict, seri_input, median_seri):
    baris = []
    for fitur, dampak in kontribusi_dict.items():
        nilai_asli = seri_input.get(fitur, float("nan"))
        nilai_med = median_seri.get(fitur, float("nan"))
        selisih = (
            float(nilai_asli) - float(nilai_med)
            if pd.notna(nilai_asli) and pd.notna(nilai_med)
            else float("nan")
        )
        baris.append({
            "Parameter": LABEL.get(fitur, fitur),
            "Nilai Input": format_angka(nilai_asli, 2),
            "Median Latih": format_angka(nilai_med, 2),
            "Selisih vs Median": format_angka(selisih, 2),
            "Dampak Probabilitas": round(float(dampak), 4),
            "Arah Pengaruh": "Naikkan kelas 1" if dampak > 0 else ("Turunkan kelas 1" if dampak < 0 else "Netral"),
        })
    df = pd.DataFrame(baris)
    if not df.empty:
        df = df.reindex(df["Dampak Probabilitas"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return df


def render_ringkasan_parameter(seri_input, batas_bawah, batas_atas):
    st.subheader("Ringkasan Nilai & Posisi terhadap Data Latih")
    df_ringkas = klasifikasi_rentang_fitur(seri_input, batas_bawah, batas_atas)
    st.dataframe(df_ringkas, use_container_width=True, hide_index=True)

    jumlah_kosong = int(seri_input.isna().sum())
    jumlah_luar = sum(1 for x in df_ringkas["Status Rentang"] if "rentang latih" in x and "Dalam" not in x)

    k1, k2, k3 = st.columns(3)
    k1.metric("Jumlah Fitur Terisi", f"{len(FEATURES) - jumlah_kosong}/{len(FEATURES)}")
    k2.metric("Fitur Kosong (Imputasi)", str(jumlah_kosong))
    k3.metric("Di Luar Rentang Latih", str(jumlah_luar))


def render_detail_kontribusi(kontribusi_dict, seri_input, median_seri):
    with st.expander("Tabel Rincian Kontribusi Tiap Parameter"):
        df_kontribusi = susun_tabel_kontribusi(kontribusi_dict, seri_input, median_seri)
        st.dataframe(df_kontribusi, use_container_width=True, hide_index=True)
        st.caption(
            "Nilai 'Dampak Probabilitas' menunjukkan perubahan probabilitas kelas 1 "
            "saat parameter diganti dengan nilai median pada data latih."
        )


def render_kamus_parameter():
    with st.expander("Referensi Singkat Parameter Kualitas Air"):
        for kode_fitur in FEATURES:
            nama_label = LABEL.get(kode_fitur, kode_fitur)
            deskripsi = PARAM_DESCRIPTIONS.get(kode_fitur, "Parameter uji pada dataset.")
            st.markdown(f"**{nama_label}** — {deskripsi}")


if "go" in locals() and go:
    st.divider()
    render_ringkasan_parameter(row, lo, hi)
    render_detail_kontribusi(contrib, row, med)
    render_kamus_parameter()
