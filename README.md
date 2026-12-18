# 🔥 Tugas Akhir – Deteksi Kebakaran Berdasarkan Data Sensor IoT

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Google%20Colab-F37626?style=flat&logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-4B8BBE?style=flat)

Penelitian ini membandingkan kinerja **Logistic Regression**, **Decision Tree**, dan **Random Forest** dalam memprediksi status alarm kebakaran (`Fire Alarm`). Setiap model diuji dalam tiga kondisi: tanpa penanganan ketidakseimbangan kelas (baseline), dengan **SMOTE**, dan dengan **Gaussian Noise Injection (GNI)**.

## 📌 Ringkasan

Sistem deteksi kebakaran berbasis sensor IoT menghadapi satu tantangan klasik: data tidak seimbang. Pada dataset ini, kelas *kebakaran* justru menjadi **mayoritas**, sehingga model cenderung "terlalu rajin" memprediksi kebakaran dan memicu banyak **false alarm**. Penelitian ini menguji apakah penanganan imbalance (SMOTE dan GNI) mampu menekan false alarm tanpa mengorbankan kemampuan mendeteksi kebakaran sungguhan.

## 📊 Ikhtisar Dataset

| Properti | Nilai |
| --- | --- |
| Sumber | `smoke_detection_iot.csv` |
| Jumlah sampel | 62.630 |
| Fitur | 12 (suhu, kelembapan, TVOC, eCO₂, H₂, etanol, tekanan, partikulat PM & NC) |
| Target | `Fire Alarm` (0 = aman, 1 = kebakaran) |
| Distribusi kelas | Fire **71.46%** · No-Fire **28.54%** |
| Rasio imbalance | **2.50 : 1** (moderate) |
| Missing value | 0 |

> 💡 **Menariknya:** kelas *kebakaran* yang biasanya minoritas, di sini justru mayoritas. Artinya model lebih mudah "menebak kebakaran" daripada "aman" — sehingga penanganan imbalance difokuskan pada kelas minoritas (No-Fire).

## 🧪 Kondisi Eksperimen

| Kondisi | Penanganan | Tujuan |
| --- | --- | --- |
| **Baseline** | Tanpa penanganan imbalance | Menjadi titik acuan perbandingan |
| **SMOTE** | Oversampling sintetis kelas minoritas | Menyeimbangkan data dengan sampel buatan |
| **GNI** | Oversampling kelas minoritas dengan *Gaussian noise* (σ = 5%) | Menyeimbangkan data dengan perturbasi noise |

## 🤖 Model yang Dibandingkan

- **Logistic Regression** — model linear sebagai baseline sederhana.
- **Decision Tree** — model berbasis aturan yang mudah diinterpretasi.
- **Random Forest** — ensemble yang umumnya paling stabil dan akurat.

## 🏆 Hasil & Temuan Utama

Ringkasan performa dari 9 skenario (3 model × 3 kondisi):

| Skenario | Model | Kondisi | Accuracy | Bal. Acc. | Recall Fire | FPR | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LR-B | Logistic Regression | Baseline | 0.8957 | 0.8552 | 0.9495 | 0.2391 | 1282 | 678 |
| LR-S | Logistic Regression | SMOTE | 0.9032 | 0.9082 | 0.8967 | 0.0804 | 431 | 1387 |
| LR-G | Logistic Regression | GNI | 0.9021 | 0.9070 | 0.8956 | 0.0815 | 437 | 1402 |
| DT-B | Decision Tree | Baseline | 0.9932 | 0.9899 | 0.9975 | 0.0177 | 95 | 33 |
| DT-S | Decision Tree | SMOTE | 0.9821 | 0.9871 | 0.9753 | 0.0011 | 6 | 331 |
| DT-G | Decision Tree | GNI | 0.9623 | 0.9736 | 0.9473 | 0.0002 | 1 | 707 |
| RF-B | Random Forest | Baseline | 0.9997 | 0.9995 | 0.9999 | 0.0009 | 5 | 1 |
| RF-S | Random Forest | SMOTE | **0.9997** | **0.9996** | 0.9999 | 0.0007 | **4** | 1 |
| RF-G | Random Forest | GNI | 0.9997 | 0.9995 | 0.9999 | 0.0009 | 5 | 1 |

> FP = *false positive* (jumlah **false alarm**), FN = *false negative* (jumlah **kebakaran terlewat**).

**Poin penting:**
1. **Logistic Regression** — SMOTE & GNI menekan false alarm drastis (FPR turun dari `0.2391` ke `~0.08`), tapi diikuti naiknya kebakaran terlewat (FN).
2. **Decision Tree** — GNI menghasilkan **FPR terendah** (`0.0002`), tetapi FN-nya tinggi; FPR rendah saja belum cukup menentukan model terbaik.
3. **Random Forest** — sangat stabil di semua kondisi; SMOTE memberi perbaikan tipis (FP turun `5 → 4`, FN tetap `1`).
4. 🏅 **Model terbaik:** **RF-S (Random Forest + SMOTE)** — performa seimbang, FPR rendah, recall Fire `0.9999`, dan kebakaran terlewat minimal.
5. **Temuan utama:** penanganan imbalance bersifat *model-dependent*. Ia bisa menekan false alarm di sebagian model, tetapi bisa juga menambah kebakaran terlewat — sehingga evaluasi akhir harus mempertimbangkan **trade-off antara FPR dan recall Fire**.

## 🗂️ Urutan Notebook

| Tahap | File | Tujuan |
| --- | --- | --- |
| 1 | `01_EDA.ipynb` | Eksplorasi data, analisis fitur, dan distribusi kelas |
| 2 | `02_Baseline.ipynb` | Evaluasi model baseline (tanpa penanganan imbalance) |
| 3 | `03_SMOTE.ipynb` | Evaluasi model dengan SMOTE |
| 4 | `04_GaussianNoise.ipynb` | Evaluasi model dengan Gaussian Noise Injection (GNI) |
| 5 | `05_Comparison.ipynb` | Perbandingan hasil ketiga kondisi & tabel untuk paper |

## 🚀 Cara Menjalankan

1. Dataset `smoke_detection_iot.csv` sudah disertakan di folder ini.
2. Buka setiap notebook di [Google Colab](https://colab.research.google.com/) sesuai urutan tabel dan jalankan sel dari atas ke bawah.
3. Pada notebook tahap 1–4, unggah `smoke_detection_iot.csv` saat diminta. Setelah tahap 2, 3, dan 4, unduh masing-masing file hasil dari panel **Files** di Colab:
   - `results_baseline.csv` (dari `02_Baseline.ipynb`)
   - `results_smote.csv` (dari `03_SMOTE.ipynb`)
   - `results_gni.csv` (dari `04_GaussianNoise.ipynb`)
4. Pada tahap 5 (`05_Comparison.ipynb`), unggah `results_baseline.csv`, `results_smote.csv`, dan `results_gni.csv` sekaligus untuk menghasilkan tabel perbandingan kinerja model.

## 📁 File Hasil

Notebook `05_Comparison.ipynb` menghasilkan beberapa file pendukung untuk penulisan:

| File | Isi |
| --- | --- |
| `comparison_all_results.csv` | Gabungan hasil 9 skenario |
| `paper_table_performance.csv` | Tabel performa siap untuk paper |
| `comparison_delta_from_baseline.csv` | Selisih performa relatif baseline |
| `comparison_delta_interpreted.csv` | Interpretasi perubahan performa |
| `table_performance_latex.txt` | Tabel performa dalam format LaTeX |
