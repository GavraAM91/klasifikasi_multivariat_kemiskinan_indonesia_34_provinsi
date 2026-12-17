# -*- coding: utf-8 -*-
"""
Klasifikasi Multivariat Tingkat Kemiskinan 34 Provinsi di Indonesia
Analisis Diskriminan (LDA/QDA), Regresi Logistik, Naive Bayes, dan GMM.

Aplikasi Streamlit hasil konversi dari notebook Colab "UAS Analisis Data Multivariat".
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from matplotlib.patches import Ellipse
from scipy import stats
from scipy.stats import chi2
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Konfigurasi halaman
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Klasifikasi Kemiskinan 34 Provinsi",
    page_icon="📊",
    layout="wide",
)

DEFAULT_CSV = Path(__file__).parent / "data" / "master_data_34provinsi_2024.csv"
NASIONAL_DEFAULT = 9.03  # rata-rata nasional BPS 2024

CAND = ["X1b_PengangguranPer1000Penduduk", "X2_PartisipasiSekolah16_18",
        "X3_AngkaHarapanHidup", "X4_IPM", "log_X5_PengeluaranPerKapita",
        "X6_AksesAirBersih", "X7_AksesListrik", "X9_RasioGini"]

# X4_IPM dikeluarkan karena VIF tinggi (kolinear dgn pengeluaran & kesehatan)
FITUR = ["X1b_PengangguranPer1000Penduduk", "X2_PartisipasiSekolah16_18",
         "X3_AngkaHarapanHidup", "log_X5_PengeluaranPerKapita",
         "X6_AksesAirBersih", "X7_AksesListrik", "X9_RasioGini", "X10_JawaBali"]

REQUIRED_COLS = ["Provinsi", "Y_PersentaseMiskin", "X1b_PengangguranPer1000Penduduk",
                 "X2_PartisipasiSekolah16_18", "X3_AngkaHarapanHidup", "X4_IPM",
                 "X5_PengeluaranPerKapita", "X6_AksesAirBersih", "X7_AksesListrik",
                 "X8_JumlahPenduduk_000", "X9_RasioGini", "X10_KlasifikasiWilayah"]

MODEL_NAMES = ["LDA", "QDA", "Regresi Logistik", "Naive Bayes", "GMM"]


# ----------------------------------------------------------------------------
# Model GMM (klasifikasi via pemetaan klaster -> label mayoritas)
# ----------------------------------------------------------------------------
class ModelGMM(BaseEstimator, ClassifierMixin):
    def __init__(self, n_components=2, random_state=42):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y):
        self.gmm = GaussianMixture(n_components=self.n_components,
                                   random_state=self.random_state)
        self.gmm.fit(X)
        cluster = self.gmm.predict(X)
        self.classes_ = np.unique(y)
        self.mapping_ = {}
        for c in np.unique(cluster):
            self.mapping_[c] = np.bincount(y[cluster == c]).argmax()
        return self

    def predict(self, X):
        cluster = self.gmm.predict(X)
        return np.array([self.mapping_[c] for c in cluster])

    def predict_proba(self, X):
        proba_cluster = self.gmm.predict_proba(X)
        proba_kelas = np.zeros((X.shape[0], 2))
        for c, label in self.mapping_.items():
            proba_kelas[:, label] += proba_cluster[:, c]
        return proba_kelas


def create_model(nama):
    clf = {"LDA": LinearDiscriminantAnalysis(),
           "QDA": QuadraticDiscriminantAnalysis(reg_param=0.1),
           "Regresi Logistik": LogisticRegression(max_iter=2000),
           "Naive Bayes": GaussianNB(),
           "GMM": ModelGMM()}[nama]
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


# ----------------------------------------------------------------------------
# Fungsi statistik
# ----------------------------------------------------------------------------
def winsorize_iqr(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return s.clip(q1 - k * iqr, q3 + k * iqr)


def box_m(X, y):
    """Uji Box's M dengan regularisasi kecil pada matriks kovarians."""
    g = np.unique(y)
    n = len(y)
    k = len(g)
    p = X.shape[1]
    reg = 1e-6 * np.eye(p)
    Ss = [np.cov(X[y == c], rowvar=False) + reg for c in g]
    ns = [(y == c).sum() for c in g]
    Sp = sum((ni - 1) * Si for ni, Si in zip(ns, Ss)) / (n - k)
    M = (n - k) * np.log(np.linalg.det(Sp)) - sum(
        (ni - 1) * np.log(np.linalg.det(Si)) for ni, Si in zip(ns, Ss))
    c = ((2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))) * (
        sum(1 / (ni - 1) for ni in ns) - 1 / (n - k))
    chi = M * (1 - c)
    dfree = p * (p + 1) * (k - 1) / 2
    return {"chi2": chi, "df": dfree, "p": stats.chi2.sf(chi, dfree)}


def mardia(X):
    """Uji normalitas multivariat Mardia (skewness & kurtosis)."""
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = np.cov(X, rowvar=False)
    D = Xc @ np.linalg.pinv(S) @ Xc.T
    b1 = (D ** 3).sum() / n**2
    b2 = np.mean(np.diag(D) ** 2)
    chi_skew = n * b1 / 6
    df_skew = p * (p + 1) * (p + 2) / 6
    z_kurt = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    return {"skewness": b1, "p_skew": stats.chi2.sf(chi_skew, df_skew),
            "kurtosis": b2, "p_kurt": 2 * stats.norm.sf(abs(z_kurt))}


# ----------------------------------------------------------------------------
# Pipeline data (di-cache)
# ----------------------------------------------------------------------------
def outlier_iqr_table(df_raw):
    rows = []
    for col in df_raw.select_dtypes(include="number").columns:
        q1, q3 = df_raw[col].quantile(0.25), df_raw[col].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        sub = df_raw[(df_raw[col] < lo) | (df_raw[col] > hi)]
        rows.append({"Variabel": col, "Jumlah pencilan": len(sub),
                     "Provinsi": ", ".join(sub["Provinsi"].astype(str)) if len(sub) else "-"})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def preprocess(df_raw, nasional):
    df = df_raw.copy()
    df["y"] = (df["Y_PersentaseMiskin"] > nasional).astype(int)
    df["log_X5_PengeluaranPerKapita"] = np.log(df["X5_PengeluaranPerKapita"])
    df["X10_JawaBali"] = (df["X10_KlasifikasiWilayah"] == "Jawa-Bali").astype(int)

    # Mahalanobis (sebelum winsorizing, sesuai notebook)
    X_num = df[CAND].values
    mean_vec = X_num.mean(axis=0)
    inv_cov = np.linalg.pinv(np.cov(X_num, rowvar=False))
    diff = X_num - mean_vec
    mahal = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    ambang = chi2.ppf(0.975, df=len(CAND))
    df["mahalanobis_d2"] = mahal
    out_mv = df.loc[df["mahalanobis_d2"] > ambang, ["Provinsi", "mahalanobis_d2"]]

    # Winsorizing variabel dengan pencilan univariat (target tidak di-winsorize)
    tab_out = outlier_iqr_table(df_raw)
    kolom_outlier = tab_out.loc[tab_out["Jumlah pencilan"] > 0, "Variabel"].tolist()
    kolom_outlier = [c for c in kolom_outlier if c != "Y_PersentaseMiskin"]
    for c in kolom_outlier:
        df[c] = winsorize_iqr(df[c])

    # VIF
    Zc = add_constant(StandardScaler().fit_transform(df[CAND]))
    vif_all = pd.DataFrame({"Variabel": CAND,
                            "VIF": [variance_inflation_factor(Zc, i + 1) for i in range(len(CAND))]}).round(2)
    Zf = add_constant(StandardScaler().fit_transform(df[FITUR]))
    vif_final = pd.DataFrame({"Variabel": FITUR,
                              "VIF": [variance_inflation_factor(Zf, i + 1) for i in range(len(FITUR))]}).round(2)

    return {"df": df, "tab_out": tab_out, "mahal": mahal, "ambang": ambang,
            "out_mv": out_mv, "kolom_outlier": kolom_outlier,
            "vif_all": vif_all, "vif_final": vif_final}


@st.cache_data(show_spinner=False)
def run_loo(X, y):
    loo = LeaveOneOut()
    pred, prob = {}, {}
    for nama in MODEL_NAMES:
        model = create_model(nama)
        pred[nama] = cross_val_predict(model, X, y, cv=loo)
        prob[nama] = cross_val_predict(model, X, y, cv=loo, method="predict_proba")[:, 1]
    rows = []
    for nama in MODEL_NAMES:
        p, pr = pred[nama], prob[nama]
        rows.append({"Model": nama,
                     "Akurasi": accuracy_score(y, p),
                     "Presisi": precision_score(y, p, zero_division=0),
                     "Recall": recall_score(y, p, zero_division=0),
                     "F1": f1_score(y, p, zero_division=0),
                     "AUC": roc_auc_score(y, pr)})
    tabel = pd.DataFrame(rows).sort_values("Akurasi", ascending=False).round(3).reset_index(drop=True)
    tabel.index += 1
    return pred, prob, tabel


@st.cache_resource(show_spinner=False)
def fit_full_model(nama, X, y):
    return create_model(nama).fit(X, y)


# ----------------------------------------------------------------------------
# Pemuatan data
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ Pengaturan")
uploaded = st.sidebar.file_uploader("Upload dataset CSV", type=["csv"],
                                    help="Gunakan master_data_34provinsi_2024.csv")
nasional = st.sidebar.number_input("Rata-rata nasional kemiskinan (%)",
                                   value=NASIONAL_DEFAULT, step=0.01, format="%.2f",
                                   help="Ambang pelabelan: kemiskinan > nilai ini = kelas Tinggi (y=1).")

df_raw = None
if uploaded is not None:
    df_raw = pd.read_csv(uploaded)
    st.sidebar.success("Memakai file yang diupload.")
elif DEFAULT_CSV.exists():
    df_raw = pd.read_csv(DEFAULT_CSV)
    st.sidebar.info("Memakai dataset bawaan repo.")

st.title("📊 Klasifikasi Multivariat Tingkat Kemiskinan 34 Provinsi di Indonesia")
st.caption("Analisis Diskriminan, Regresi Logistik, Naive Bayes, dan Gaussian Mixture Model "
           "· Data BPS 2024 · Validasi Leave-One-Out")

if df_raw is None:
    st.warning("Dataset belum tersedia. Upload file **master_data_34provinsi_2024.csv** "
               "lewat sidebar, atau taruh file tersebut di folder `data/` pada repo.")
    st.stop()

missing_cols = [c for c in REQUIRED_COLS if c not in df_raw.columns]
if missing_cols:
    st.error("Kolom wajib tidak ditemukan di dataset: " + ", ".join(missing_cols))
    st.stop()

try:
    res = preprocess(df_raw, float(nasional))
except Exception as e:
    st.error(f"Gagal melakukan preprocessing: {e}")
    st.stop()

df = res["df"]
if df["y"].nunique() < 2:
    st.error("Ambang nasional menghasilkan hanya satu kelas. Ubah nilai rata-rata nasional di sidebar.")
    st.stop()

X = df[FITUR].values
y = df["y"].values
kolom_angka = df_raw.select_dtypes(include="number").columns

tab_eda, tab_pre, tab_asumsi, tab_model, tab_pred = st.tabs(
    ["🔎 EDA", "🧹 Preprocessing", "📐 Uji Asumsi", "🤖 Model & Evaluasi", "🎯 Prediksi"])

# ----------------------------------------------------------------------------
# TAB EDA
# ----------------------------------------------------------------------------
with tab_eda:
    st.subheader("Data")
    st.dataframe(df_raw, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", df_raw.shape[0])
    c2.metric("Jumlah kolom", df_raw.shape[1])
    c3.metric("Total nilai kosong", int(df_raw.isna().sum().sum()))
    miss = df_raw.isna().sum()
    if miss.sum() > 0:
        st.write("Kolom yang kosong:")
        st.dataframe(miss[miss > 0].rename("Jumlah kosong"))

    st.subheader("Statistik Deskriptif")
    st.dataframe(df_raw.describe().T.round(2), width="stretch")

    st.subheader("Deteksi Outlier Univariat (IQR)")
    st.dataframe(res["tab_out"], width="stretch", hide_index=True)

    st.subheader("Boxplot Variabel Numerik")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, col in zip(axes, ["X5_PengeluaranPerKapita", "X8_JumlahPenduduk_000", "X7_AksesListrik"]):
        sns.boxplot(y=df_raw[col], ax=ax, color="#d6e6f5")
        ax.set_title(col)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Distribusi (Histogram)")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    sns.histplot(df_raw["Y_PersentaseMiskin"], bins=12, kde=True, ax=axes[0], color="#1f4e79")
    axes[0].axvline(nasional, ls="--", color="grey")
    axes[0].set_title(f"Persentase Miskin (Nasional = {nasional:.2f}%)")
    sns.histplot(np.log(df_raw["X5_PengeluaranPerKapita"]), bins=12, kde=True, ax=axes[1], color="#2e86c1")
    axes[1].set_title("Log Pengeluaran per Kapita")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Korelasi Variabel Numerik")
    fig = plt.figure(figsize=(9, 7))
    sns.heatmap(df_raw[kolom_angka].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, annot_kws={"size": 7})
    plt.title("Korelasi Variabel Numerik")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ----------------------------------------------------------------------------
# TAB PREPROCESSING
# ----------------------------------------------------------------------------
with tab_pre:
    st.subheader("Pelabelan Target")
    n1 = int(df["y"].sum())
    n0 = int((1 - df["y"]).sum())
    c1, c2 = st.columns(2)
    c1.metric("Kemiskinan Tinggi (y=1)", n1)
    c2.metric("Kemiskinan Rendah (y=0)", n0)
    col_a, col_b = st.columns([1, 2])
    with col_a:
        fig = plt.figure(figsize=(4, 3))
        sns.countplot(x="y", data=df, color="#6baed6")
        plt.xticks([0, 1], ["Rendah", "Tinggi"])
        plt.title("Distribusi Kelas Target")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with col_b:
        st.dataframe(df[["Provinsi", "Y_PersentaseMiskin", "y"]], width="stretch", height=300)

    st.subheader("Outlier Multivariat (Jarak Mahalanobis)")
    st.write(f"Ambang χ² (0,975; df={len(CAND)}): **{res['ambang']:.3f}**")
    if len(res["out_mv"]):
        st.dataframe(res["out_mv"], width="stretch", hide_index=True)
    else:
        st.success("Tidak ada outlier multivariat.")

    st.subheader("Winsorizing Outlier Univariat")
    if res["kolom_outlier"]:
        st.write("Variabel yang di-winsorize:", ", ".join(res["kolom_outlier"]))
        n = len(res["kolom_outlier"])
        fig, axes = plt.subplots(1, n, figsize=(max(4 * n, 4), 4))
        axes = np.atleast_1d(axes)
        for ax, c in zip(axes, res["kolom_outlier"]):
            sns.boxplot(y=df[c], ax=ax, color="#aed6f1")
            ax.set_title(f"Sesudah: {c}", fontsize=9)
        plt.suptitle("Boxplot Setelah Winsorizing", y=1.02)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Tidak ada variabel yang perlu di-winsorize.")

    st.subheader("Seleksi Variabel dengan VIF")
    v1, v2 = st.columns(2)
    with v1:
        st.write("VIF kandidat awal")
        st.dataframe(res["vif_all"], hide_index=True, width="stretch")
    with v2:
        st.write("VIF fitur final (X4_IPM dikeluarkan)")
        st.dataframe(res["vif_final"], hide_index=True, width="stretch")
    st.write("Fitur final:", FITUR)
    st.write(f"Dimensi X: {X.shape} | Dimensi y: {y.shape}")

    st.subheader("PCA")
    Z_pca = StandardScaler().fit_transform(X)
    pca = PCA().fit(Z_pca)
    explained = pca.explained_variance_ratio_
    cum = np.cumsum(explained)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(range(1, len(explained) + 1), explained, color="#2e86c1")
    ax[0].set_title("Scree Plot")
    ax[0].set_xlabel("Komponen")
    ax[0].set_ylabel("Proporsi Varians")
    ax[1].plot(range(1, len(cum) + 1), cum, marker="o", color="#1f4e79")
    ax[1].axhline(0.8, ls="--", color="grey")
    ax[1].set_title("Kumulatif Varians Dijelaskan")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.write("Varians kumulatif per komponen:", np.round(cum, 3).tolist())

# ----------------------------------------------------------------------------
# TAB ASUMSI
# ----------------------------------------------------------------------------
with tab_asumsi:
    st.subheader("Uji Normalitas Shapiro-Wilk per Variabel")
    rows = []
    for c in FITUR:
        if df[c].nunique() > 2:
            w, p = stats.shapiro(df[c])
            rows.append({"Variabel": c, "W": round(w, 3), "p-value": round(p, 4),
                         "Keterangan": "tidak normal" if p < 0.05 else "normal"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Q-Q Plot Normalitas Multivariat")
    d2 = np.sort(res["mahal"])
    q = chi2.ppf((np.arange(1, len(d2) + 1) - 0.5) / len(d2), df=len(CAND))
    fig = plt.figure(figsize=(5, 5))
    plt.scatter(q, d2, color="#1f4e79")
    plt.plot([0, max(q)], [0, max(q)], "r--")
    plt.xlabel("Kuantil Chi-Square Teoritis")
    plt.ylabel("Jarak Mahalanobis² Terurut")
    plt.title("Q-Q Plot Normalitas Multivariat")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Uji Mardia & Box's M")
    m = mardia(X)
    b = box_m(X, y)
    c1, c2, c3 = st.columns(3)
    c1.metric("Mardia skewness", f"{m['skewness']:.3f}", f"p = {m['p_skew']:.4f}", delta_color="off")
    c2.metric("Mardia kurtosis", f"{m['kurtosis']:.3f}", f"p = {m['p_kurt']:.4f}", delta_color="off")
    c3.metric("Box's M (χ²)", f"{b['chi2']:.3f}", f"df={b['df']:.0f}, p = {b['p']:.4f}", delta_color="off")
    if b["p"] < 0.05:
        st.warning("Kovarians antarkelas TIDAK sama: asumsi LDA dilanggar. QDA atau GMM lebih sesuai.")
    else:
        st.success("Kovarians antarkelas sama: asumsi LDA terpenuhi.")

    # Visualisasi Box's M + PCA
    alpha = 0.05
    crit = chi2.ppf(1 - alpha, b["df"])
    ket = "HOMOGEN -> LDA" if b["p"] > 0.05 else "TIDAK HOMOGEN -> QDA"
    xg = np.linspace(0, max(crit * 1.6, b["chi2"] * 1.25, b["df"] + 10), 400)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.plot(xg, chi2.pdf(xg, b["df"]), color="#1f4e78", lw=2, label=f"Chi-Square (df={b['df']:.1f})")
    xr = xg[xg >= crit]
    ax.fill_between(xr, chi2.pdf(xr, b["df"]), color="#d9534f", alpha=0.25,
                    label=f"Daerah Tolak H0 (alpha={alpha}, kritis={crit:.2f})")
    ax.axvline(crit, color="#d9534f", ls="--", lw=1.5, label=f"Nilai Kritis = {crit:.2f}")
    ax.axvline(b["chi2"], color="#2ca02c", ls="-", lw=2, label=f"Box's M (chi2) = {b['chi2']:.2f}")
    ax.set_title(f"Box's M Test (p-value = {b['p']:.4f})\n{ket}", fontsize=11)
    ax.set_xlabel("Statistik Chi-Square")
    ax.set_ylabel("Densitas")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    Zp = PCA().fit_transform(StandardScaler().fit_transform(X))
    colors = {0: "#4c72b0", 1: "#dd8452"}
    labels_map = {0: "Rendah (y=0)", 1: "Tinggi (y=1)"}
    for k in np.unique(y):
        pts = Zp[y == k, :2]
        ax2.scatter(pts[:, 0], pts[:, 1], c=colors[k], label=labels_map[k],
                    alpha=0.8, edgecolor="white", s=55)
        mean_k = pts.mean(axis=0)
        ev, evec = np.linalg.eigh(np.cov(pts, rowvar=False))
        order = ev.argsort()[::-1]
        ev, evec = ev[order], evec[:, order]
        angle = np.degrees(np.arctan2(evec[1, 0], evec[0, 0]))
        w, h = 2 * 1.5 * np.sqrt(np.maximum(ev, 1e-8))
        ax2.add_patch(Ellipse(xy=mean_k, width=w, height=h, angle=angle,
                              edgecolor=colors[k], fc="none", lw=1.8, ls="--"))
    ax2.set_title("Sebaran PC1 vs PC2 & Elips Kovarians")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ----------------------------------------------------------------------------
# TAB MODEL & EVALUASI
# ----------------------------------------------------------------------------
with tab_model:
    with st.spinner("Menjalankan Leave-One-Out Cross Validation..."):
        hasil_pred, hasil_prob, tabel_eval = run_loo(X, y)

    st.subheader("Tabel Metrik (LOO-CV)")
    st.dataframe(tabel_eval, width="stretch")
    terbaik = tabel_eval.iloc[0]["Model"]
    st.success(f"Model terbaik (akurasi LOO): **{terbaik}**")

    st.subheader("Matriks Konfusi")
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6))
    for ax, nama in zip(axes, MODEL_NAMES):
        cm = confusion_matrix(y, hasil_pred[nama], labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Rendah", "Tinggi"], yticklabels=["Rendah", "Tinggi"])
        ax.set_title(nama)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader(f"Laporan Klasifikasi — {terbaik}")
    rep = classification_report(y, hasil_pred[terbaik], labels=[0, 1],
                                target_names=["Rendah (y=0)", "Tinggi (y=1)"],
                                zero_division=0, output_dict=True)
    st.dataframe(pd.DataFrame(rep).T.round(3), width="stretch")

    st.subheader("Kurva ROC (Leave-One-Out CV)")
    fig = plt.figure(figsize=(6, 5))
    for nama in MODEL_NAMES:
        fpr, tpr, _ = roc_curve(y, hasil_prob[nama])
        plt.plot(fpr, tpr, label=f"{nama} (AUC={roc_auc_score(y, hasil_prob[nama]):.3f})")
    plt.plot([0, 1], [0, 1], ls="--", color="grey")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Kurva ROC (Leave-One-Out CV)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Prediksi LOO per Provinsi")
    detail = df[["Provinsi", "Y_PersentaseMiskin"]].copy()
    detail["Aktual"] = np.where(y == 1, "Tinggi", "Rendah")
    for nama in MODEL_NAMES:
        detail[nama] = np.where(hasil_pred[nama] == 1, "Tinggi", "Rendah")
    st.dataframe(detail, width="stretch", hide_index=True)

# ----------------------------------------------------------------------------
# TAB PREDIKSI
# ----------------------------------------------------------------------------
with tab_pred:
    st.subheader("Prediksi Tingkat Kemiskinan untuk Data Baru")
    st.caption("Model dilatih pada seluruh data (setelah preprocessing). "
               "Masukkan nilai indikator; pengeluaran per kapita diisi dalam nilai asli (bukan log).")
    pilih = st.selectbox("Pilih model", MODEL_NAMES,
                         index=MODEL_NAMES.index(tabel_eval.iloc[0]["Model"]))

    def rng(col):
        s = df_raw[col]
        return float(s.min()), float(s.max()), float(s.mean())

    with st.form("form_prediksi"):
        c1, c2 = st.columns(2)
        inputs = {}
        specs = [("X1b_PengangguranPer1000Penduduk", "Pengangguran per 1000 penduduk"),
                 ("X2_PartisipasiSekolah16_18", "Partisipasi sekolah 16-18 th (%)"),
                 ("X3_AngkaHarapanHidup", "Angka harapan hidup (tahun)"),
                 ("X5_PengeluaranPerKapita", "Pengeluaran per kapita (nilai asli)"),
                 ("X6_AksesAirBersih", "Akses air bersih (%)"),
                 ("X7_AksesListrik", "Akses listrik (%)"),
                 ("X9_RasioGini", "Rasio Gini")]
        for i, (col, label) in enumerate(specs):
            lo, hi, mu = rng(col)
            pad = (hi - lo) * 0.25 if hi > lo else 1.0
            with (c1 if i % 2 == 0 else c2):
                inputs[col] = st.number_input(label, value=round(mu, 3),
                                              min_value=max(lo - pad, 1e-6) if col == "X5_PengeluaranPerKapita" else None,
                                              format="%.3f", help=f"Rentang data: {lo:.3f} – {hi:.3f}")
        with (c1 if len(specs) % 2 == 0 else c2):
            jb = st.selectbox("Wilayah", ["Jawa-Bali", "Luar Jawa-Bali"])
        submit = st.form_submit_button("Prediksi")

    if submit:
        row = [inputs["X1b_PengangguranPer1000Penduduk"], inputs["X2_PartisipasiSekolah16_18"],
               inputs["X3_AngkaHarapanHidup"], float(np.log(inputs["X5_PengeluaranPerKapita"])),
               inputs["X6_AksesAirBersih"], inputs["X7_AksesListrik"], inputs["X9_RasioGini"],
               1 if jb == "Jawa-Bali" else 0]
        model = fit_full_model(pilih, X, y)
        xnew = np.array(row, dtype=float).reshape(1, -1)
        pred = int(model.predict(xnew)[0])
        proba = model.predict_proba(xnew)[0]
        if pred == 1:
            st.error(f"Prediksi: **Kemiskinan TINGGI** (di atas {nasional:.2f}%)")
        else:
            st.success(f"Prediksi: **Kemiskinan RENDAH** (di bawah/sama dengan {nasional:.2f}%)")
        p1, p2 = st.columns(2)
        p1.metric("Probabilitas Rendah", f"{proba[0]:.1%}")
        p2.metric("Probabilitas Tinggi", f"{proba[1]:.1%}")

st.divider()
st.caption("Dibuat dari notebook UAS Analisis Data Multivariat.")
