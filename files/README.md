# Rekomendasi Properti Jakarta (Streamlit)

Versi deployment dari notebook `ProjectAkhir_Dataanalisis_Kelompok5.ipynb`.

## Isi folder
```
streamlit_app/
├── app.py              # aplikasi utama
├── requirements.txt    # dependensi
├── jakarta_house.csv   # <-- TARUH DI SINI (dari Kaggle, abiyyurasyiq/jakarta-house-price-dataset)
└── .streamlit/config.toml
```

## Jalankan di komputer sendiri
1. `pip install -r requirements.txt`
2. Taruh `jakarta_house.csv` satu folder dengan `app.py`.
3. `streamlit run app.py`  → buka http://localhost:8501

## Deploy gratis ke Streamlit Community Cloud
1. Buat repo GitHub baru, unggah `app.py`, `requirements.txt`, `.streamlit/config.toml`, dan `jakarta_house.csv`.
2. Buka https://share.streamlit.io lalu login dengan GitHub.
3. Klik **Create app**, pilih repo, branch `main`, dan *Main file path* = `app.py`.
4. Klik **Deploy**. Build pertama sekitar 2-5 menit.
5. Salin link `https://nama-app.streamlit.app` untuk laporan/presentasi.

Jika file CSV tidak ada di repo, aplikasi otomatis menampilkan tombol unggah file.
