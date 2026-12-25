# prediksi-risiko-putus-sekolah

![Language](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square)
![Category](https://img.shields.io/badge/Domain-Pendidikan-3B82F6?style=flat-square)
![Portfolio](https://img.shields.io/badge/Portfolio-Indonesia%20Applied%20Math-0F172A?style=flat-square)

Prediksi risiko putus sekolah dengan LightGBM, kalibrasi probabilitas isotonic (Brier score), dan penjelasan SHAP.

![Preview prediksi-risiko-putus-sekolah](assets/preview.png)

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

---

> Bagian dari portofolio **100 Proyek Matematika Terapan & Pemodelan Data Indonesia** oleh [@Anggass-piw](https://github.com/Anggass-piw).
