# Klasifikasi Multivariat Tingkat Kemiskinan 34 Provinsi

Aplikasi Streamlit: EDA, preprocessing, uji asumsi, LDA/QDA/Regresi Logistik/Naive Bayes/GMM (LOO-CV), dan prediksi data baru.

## Struktur
```
app.py
requirements.txt
.streamlit/config.toml
data/master_data_34provinsi_2024.csv   <- taruh dataset di sini
```

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Upload folder ini ke repo GitHub (termasuk file CSV di `data/`).
2. Buka https://share.streamlit.io -> New app -> pilih repo, branch `main`, Main file path `app.py`.
3. Klik Deploy.
