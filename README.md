# prediksi-risiko-putus-sekolah

Prediksi risiko putus sekolah dengan LightGBM, kalibrasi probabilitas isotonic (Brier score), dan penjelasan SHAP.

## Struktur Proyek

```
prediksi-risiko-putus-sekolah/
├── .gitignore
├── requirements.txt
├── data/
│   ├── student_features.csv
├── models/
├── src/
│   ├── calibration.py
│   ├── explain_shap.py
│   ├── train_lightgbm.py
```

## Cara Menjalankan

```bash
pip install -r requirements.txt
python src/train_lightgbm.py
python src/calibration.py
python src/explain_shap.py
```

Model tersimpan di `models/lightgbm_dropout.txt`; grafik di `kalibrasi.png` dan `shap_dropout.png`.

## Catatan Data

Data di folder `data/` adalah data sintetis/contoh yang dihasilkan dengan seed tetap
agar proyek dapat dijalankan langsung. Ganti dengan data asli (BMKG, BPS, OpenStreetMap,
dsb.) dengan skema kolom yang sama.

## Lisensi

MIT
