"""Dashboard Streamlit - UAS Machine Learning, Dewi Lestari."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import classification_report, roc_curve

from ml import FEATURES, NUMERIC, CATEGORICAL, load_data, fit_models

st.set_page_config(page_title="Heart Disease Cleveland | UAS Dewi Lestari",
                   page_icon="♥", layout="wide")
st.markdown("""
<style>
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: #53243a !important;
    font-weight: 700 !important;
    font-size: 24px !important;
    white-space: normal !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: #452839 !important;
}
[data-testid="stAppViewContainer"] {background:#fff9fb;}
[data-testid="stHeader"] {background:rgba(255,249,251,.95);}
[data-testid="stSidebar"] {background:#fce9ee;}
[data-testid="stSidebar"] * {color:#54233a;}
[data-testid="stMetric"] {background:#ffffff;border:1px solid #efdce5;
border-radius:14px;padding:16px;box-shadow:0 2px 10px #84506a0a;}
h1,h2,h3 {color:#53243a !important;letter-spacing:-.025em;}
[data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p {color:#5b4650;}
.hero {background:#f3dce5;border:1px solid #e6becf;border-radius:20px;
padding:26px 30px;margin-bottom:20px;}
.hero h1 {font-size:36px;margin:0;padding:0;}
.hero p {font-size:16px;margin:8px 0 0;color:#6b4257;}
.smalltag {font-size:12px;color:#80435e;letter-spacing:.11em;font-weight:700;}
</style>
""", unsafe_allow_html=True)

LABELS = {0: "0 · Tidak ada penyakit", 1: "1 · Ada penyakit"}
PALETTE = ["#e5a7bf", "#914561"]
sns.set_theme(style="whitegrid", font_scale=0.95)
plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
                     "axes.spines.top": False, "axes.spines.right": False})

@st.cache_data
def get_raw():
    return load_data()

@st.cache_resource
def get_results(test_size):
    return fit_models(load_data(), test_size=test_size)


def show_plot(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def pct(value):
    return f"{value * 100:.2f}%"


try:
    raw = get_raw()
except (OSError, ValueError) as exc:
    st.error(f"Dataset tidak dapat dimuat: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("## Main menu")
    st.caption("UAS Machine Learning • Dewi Lestari • 241011402604")
    page = st.radio("Navigasi", ["Beranda", "Dataset & EDA", "Preprocessing",
                               "Evaluasi Model", "Simulasi Prediksi"],
                    label_visibility="collapsed")
    st.divider()
    ratio = st.select_slider("Persentase data uji", options=[0.20, 0.25, 0.30],
                             value=0.20, format_func=pct)
    st.caption("Stratified split • random state 42")
    st.divider()
    st.markdown("[Sumber dataset UCI](https://doi.org/10.24432/C52P4X)")
    st.caption("Aplikasi akademik, bukan alat diagnosis medis.")

res = get_results(ratio)
df = res["data"]
metrics = res["metrics"]
best = res["best"]
n_train, n_test = len(res["y_train"]), len(res["y_test"])

if page == "Beranda":
    st.markdown("""
    <div class="hero"><div class="smalltag">UAS MACHINE LEARNING</div>
    <h1>Heart Disease Classification</h1>
    <p>Eksplorasi data, evaluasi model dan simulasi klasifikasi Heart Disease Cleveland.</p>
    </div>""", unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    a.metric("Data asli", len(raw), help="Jumlah observasi dari Cleveland.")
    b.metric("Fitur", len(FEATURES))
    c.metric("Kelas target", "2")
    d.metric("Model terpilih", best)
    st.subheader("Tujuan proyek")
    st.write("Membangun aplikasi machine learning untuk membedakan label ada dan tidak adanya penyakit jantung pada dataset Cleveland. Proyek mencakup eksplorasi data, pembersihan, pelatihan, evaluasi, dan simulasi hasil model.")
    left,right = st.columns([1.1, 1])
    with left:
        st.subheader("Distribusi label")
        counts = df["target"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(["Tidak ada", "Ada"], counts.values, color=PALETTE, width=.55)
        for i,v in enumerate(counts.values):
            ax.text(i, v+3, str(v), ha="center", fontweight="bold")
        ax.set_ylim(0, max(counts.values)*1.20)
        ax.set_ylabel("Jumlah observasi")
        show_plot(fig)
    with right:
        st.subheader("Ringkasan performa")
        st.metric("F1 validasi silang (data latih)", pct(metrics.loc[best,"CV F1"]))
        st.metric("Akurasi pada data uji", pct(metrics.loc[best,"Accuracy"]))
        st.caption(f"Model dipilih dari rata-rata F1 pada 5-fold CV data latih: {best}.")
        st.markdown("**Identitas proyek**\n\nNama: Dewi Lestari\n\nNIM: 241011402604\n\nDataset: Heart Disease (Cleveland)\n\nTugas: klasifikasi biner")
    st.info("Gunakan menu di sebelah kiri untuk melihat tahapan proyek secara lengkap.")

elif page == "Dataset & EDA":
    st.title("Dataset & Exploratory Data Analysis")
    st.write("Memahami struktur, kualitas, distribusi, dan pola data sebelum pemodelan.")
    a,b,c,d = st.columns(4)
    a.metric("Observasi", len(raw))
    b.metric("Kolom awal", raw.shape[1])
    c.metric("Nilai kosong", int(raw.isna().sum().sum()))
    d.metric("Duplikat persis", int(raw.duplicated().sum()))
    st.caption("Dataset asli memiliki 13 fitur dan label num (0–4). Analisis klasifikasi menggunakan target biner.")
    t1,t2,t3,t4 = st.tabs(["Pratinjau", "Kualitas data", "Distribusi", "Korelasi"])
    with t1:
        st.dataframe(raw, use_container_width=True, hide_index=True)
        st.download_button("Unduh dataset CSV", raw.to_csv(index=False).encode(),
                           "heart.csv","text/csv")
        st.subheader("Statistik deskriptif fitur numerik")
        st.dataframe(raw[NUMERIC].describe().T.round(2), use_container_width=True)
        st.caption("Statistik mengabaikan nilai yang kosong; kode kategorikal tidak ditafsirkan sebagai besaran kontinu.")
    with t2:
        miss = pd.DataFrame({"Tipe data": raw.dtypes.astype(str),
                             "Nilai kosong": raw.isna().sum(),
                             "Persentase kosong (%)": raw.isna().mean()*100,
                             "Nilai unik": raw.nunique()})
        st.dataframe(miss.round(2), use_container_width=True)
        st.write("Nilai kosong terdapat pada: " + (", ".join(miss.index[miss["Nilai kosong"]>0]) or "tidak ada") + ". Nilai hilang ditangani dengan imputasi di dalam pipeline.")
    with t3:
        feature = st.selectbox("Pilih fitur numerik", NUMERIC)
        fig, ax = plt.subplots(figsize=(9, 4))
        for label in [0,1]:
            ax.hist(df.loc[df.target.eq(label),feature].dropna(), bins=14, alpha=.65,
                    color=PALETTE[label], label=LABELS[label])
        ax.legend(); ax.set_xlabel(feature); ax.set_ylabel("Frekuensi")
        show_plot(fig)
        cat = st.selectbox("Pilih fitur kategorikal", CATEGORICAL)
        tab = pd.crosstab(df[cat], df["target"]).reindex(columns=[0,1],fill_value=0)
        tab.columns = ["Tidak ada penyakit","Ada penyakit"]
        st.bar_chart(tab, color=PALETTE)
        st.caption("Distribusi menunjukkan karakteristik sampel, bukan hubungan sebab-akibat.")
    with t4:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(df[NUMERIC+["target"]].corr(), cmap="RdPu", center=0,
                    vmin=-1, vmax=1, annot=True, fmt=".2f", ax=ax, square=True)
        show_plot(fig)
        st.caption("Korelasi Pearson fitur numerik dengan target biner. Kode kategori nominal tidak dimasukkan agar tidak menyesatkan.")

elif page == "Preprocessing":
    st.title("Data Preprocessing")
    st.write("Dataset disiapkan melalui tahapan berikut agar proses pembelajaran model konsisten.")
    st.markdown("""
    1. **Pembersihan:** nilai tanda tanya dibaca sebagai nilai kosong, dan duplikasi persis dihapus.
    2. **Klasifikasi biner:** num 0 menjadi target 0; num 1 hingga 4 menjadi target 1.
    3. **Split:** data dibagi secara stratifikasi sehingga proporsi kedua kelas terjaga.
    4. **Imputasi:** median untuk numerik, modus untuk kategorikal.
    5. **Transformasi fitur:** StandardScaler untuk numerik dan OneHotEncoder untuk kategori.
    6. **Pelatihan:** seluruh transformasi ditaruh dalam pipeline sehingga tidak terjadi kebocoran statistik data uji ke pelatihan.
    """)
    a,b,c = st.columns(3)
    a.metric("Data setelah deduplikasi", len(df))
    b.metric("Data latih", n_train)
    c.metric("Data uji", n_test)
    st.subheader("Komposisi target setelah pembagian")
    split_table = pd.DataFrame({
        "Latih":res["y_train"].value_counts(),
        "Uji":res["y_test"].value_counts()
    }).reindex([0,1]).fillna(0).astype(int)
    split_table.index = [LABELS[0],LABELS[1]]
    st.dataframe(split_table, use_container_width=True)
    st.subheader("Hasil pembentukan target")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)
    st.caption("Tampilan ini masih menyimpan nilai kosong; imputasi dan encoding dilakukan di pipeline setelah split, hanya dengan data latih.")

elif page == "Evaluasi Model":
    st.title("Evaluasi Model")
    st.write("Membandingkan Logistic Regression, Decision Tree, Random Forest, dan baseline mayoritas pada pembagian data yang sama.")
    st.success(f"Model rekomendasi berdasarkan F1 CV data latih: {best}.")
    st.subheader("Perbandingan validasi silang")
    st.dataframe(metrics[["CV F1","CV F1 SD","CV Accuracy"]].round(4),
                 use_container_width=True)
    st.caption("5-fold StratifiedKFold pada data latih. Model dipilih dari rata-rata F1 tertinggi di antara model kandidat, bukan dari data uji.")
    st.subheader("Performa pada data uji")
    cols = ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]
    st.dataframe(metrics[cols].round(4), use_container_width=True)
    st.bar_chart(metrics[cols], color=["#e6a5c0","#bd668d","#9e456c","#753552","#d68ca9"])
    selected = st.selectbox("Model untuk dianalisis", list(res["models"]),
                            index=list(res["models"]).index(best))
    row = metrics.loc[selected]
    for col,key in zip(st.columns(5),cols):
        col.metric(key,pct(row[key]))
    left,right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        cm = res["outputs"][selected]["cm"]
        fig,ax = plt.subplots(figsize=(5,4))
        sns.heatmap(cm,annot=True,fmt="d",cmap="RdPu",cbar=False,ax=ax,
                    xticklabels=["0","1"],yticklabels=["0","1"])
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
        show_plot(fig)
        tn,fp,fn,tp = cm.ravel()
        st.caption(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    with right:
        st.subheader("Kurva ROC")
        fig, ax = plt.subplots(figsize=(5,4))
        for name, output in res["outputs"].items():
            fpr,tpr,_ = roc_curve(res["y_test"],output["prob"])
            ax.plot(fpr,tpr,label=f"{name} ({metrics.loc[name,'ROC-AUC']:.2f})",
                    linewidth=2 if name==selected else 1)
        ax.plot([0,1],[0,1],"--",color="#999999")
        ax.set(xlabel="False positive rate", ylabel="True positive rate",
               xlim=(0,1),ylim=(0,1.05))
        ax.legend(fontsize=7,loc="lower right")
        show_plot(fig)
    st.subheader("Classification report")
    report = classification_report(res["y_test"],res["outputs"][selected]["pred"],
                  labels=[0,1],target_names=["Tidak ada (0)","Ada (1)"],
                  output_dict=True,zero_division=0)
    st.dataframe(pd.DataFrame(report).T.round(3),use_container_width=True)
    st.write("Accuracy mengukur proporsi prediksi benar. Precision adalah ketepatan prediksi positif; recall mengukur proporsi label positif yang berhasil ditemukan; F1 menyeimbangkan keduanya; ROC-AUC menilai kemampuan model membedakan kelas.")
    st.warning("Dataset relatif kecil; hasil hanya evaluasi eksperimen ini dan bukan bukti validasi klinis atau kemampuan generalisasi pada populasi lain.")

else:
    st.title("Simulasi Prediksi")
    st.write("Uji model dengan kombinasi fitur contoh. Angka awal berasal dari satu observasi dataset dan dapat diubah; jangan memasukkan identitas atau data pasien nyata.")
    candidates = [name for name in res["models"] if name != "Baseline (mayoritas)"]
    name = st.selectbox("Pilih model", candidates, index=candidates.index(best))
    st.caption("Nilai 0 dan 1 adalah label dalam dataset penelitian, bukan hasil diagnosis.")
    with st.form("prediction"):
        left,middle,right = st.columns(3)
        with left:
            age = st.number_input("Usia (tahun)", 29, 77, 63)
            sex = st.selectbox("Jenis kelamin (kode dataset)", [0,1], index=1,
                               format_func=lambda v: {0:"0 - Perempuan",1:"1 - Laki-laki"}[v])
            cp = st.selectbox("Tipe nyeri dada (cp)", [1,2,3,4],format_func=lambda v:
                              {1:"1 - Typical angina",2:"2 - Atypical angina",3:"3 - Non-anginal pain",4:"4 - Asymptomatic"}[v])
            trestbps = st.number_input("Tekanan darah saat istirahat (mmHg)",94,200,145)
            chol = st.number_input("Kolesterol (mg/dL)",126,564,233)
        with middle:
            fbs = st.selectbox("Gula darah puasa >120 mg/dL (fbs)",[0,1],index=1,
                               format_func=lambda v: {0:"0 - Tidak",1:"1 - Ya"}[v])
            restecg = st.selectbox("Hasil ECG istirahat (restecg)",[0,1,2],index=2,
                                  format_func=lambda v:{0:"0 - Normal",1:"1 - Abnormalitas ST-T",2:"2 - Hipertrofi ventrikel kiri"}[v])
            thalach = st.number_input("Denyut jantung maksimum (bpm)",71,202,150)
            exang = st.selectbox("Angina karena aktivitas (exang)",[0,1],
                                 format_func=lambda v:{0:"0 - Tidak",1:"1 - Ya"}[v])
        with right:
            oldpeak = st.number_input("Oldpeak (depresi ST)",0.0,6.2,2.3,step=.1)
            slope = st.selectbox("Kemiringan segmen ST",[1,2,3],index=2,
                                 format_func=lambda v:{1:"1 - Naik",2:"2 - Datar",3:"3 - Turun"}[v])
            ca = st.selectbox("Jumlah pembuluh utama (ca)",[0,1,2,3])
            thal = st.selectbox("Hasil pemeriksaan thal",[3,6,7],index=1,
                                format_func=lambda v:{3:"3 - Normal",6:"6 - Fixed defect",7:"7 - Reversible defect"}[v])
        submitted = st.form_submit_button("Jalankan simulasi",type="primary",use_container_width=True)
    if submitted:
        vals = [age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]
        sample = pd.DataFrame([vals],columns=FEATURES)
        model = res["models"][name]
        prediction = int(model.predict(sample)[0])
        probability = float(model.predict_proba(sample)[0,1])
        st.subheader("Hasil simulasi model")
        c1,c2 = st.columns(2)
        c1.metric("Label prediksi",LABELS[prediction])
        c2.metric("Skor model kelas 1",pct(probability))
        st.progress(min(max(probability,0.0),1.0))
        st.caption("Skor probabilitas keluaran model, belum dikalibrasi dan bukan peluang klinis seseorang mengalami penyakit. Hasil bukan diagnosis medis.")
        with st.expander("Lihat fitur yang diproses"):
            st.dataframe(sample,use_container_width=True,hide_index=True)
    st.info("Batas input mengikuti rentang dataset. Aplikasi ini untuk pembelajaran machine learning, bukan konsultasi medis.")

st.divider()
st.caption("Dewi Lestari · UAS Machine Learning | Data: Janosi, Steinbrunn, Pfisterer & Detrano (1989), UCI ML Repository, CC BY 4.0.")
