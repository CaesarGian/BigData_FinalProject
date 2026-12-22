# Prediksi Risiko Penyakit Jantung Berbasis Artificial Intelligence dan Big Data (Apache Spark)

Repositori ini berisi implementasi **Tugas Besar Mata Kuliah Artificial Intelligence dan Big Data** dengan topik **Penerapan AI untuk Big Data** pada **Studi Kasus 4: Analisis Data Kesehatan**.

Proyek ini merancang dan mengimplementasikan *end-to-end pipeline* Big Data dan Machine Learning menggunakan **Apache Spark (`PySpark` & `Spark MLlib`)** serta format penyimpanan kolumnar **Apache Parquet** untuk menganalisis **445.132 rekam survei kesehatan anonim (CDC BRFSS 2022)**, membangun model prediktif risiko serangan jantung (`HadHeartAttack`), dan mengekstraksi pengetahuan klinis (*clinical knowledge*).

---

## Identitas Proyek

- **Nama:** Caesar Gian Indrarizky
- **NIM:** 103012300218
- **Mata Kuliah:** Artificial Intelligence dan Big Data
- **Studi Kasus:** Analisis Data Kesehatan (Prediksi Risiko Serangan Jantung / *Heart Attack*)
- **Lingkungan Eksekusi:** Google Colaboratory (Apache Spark 4.0.5, Python 3, OpenJDK 21)

---

## Ringkasan Dataset

- **Nama Dataset:** [Personal Key Indicators of Heart Disease (2022 Update)](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease)
- **Sumber Asli:** *Centers for Disease Control and Prevention* (CDC) — *Behavioral Risk Factor Surveillance System* (BRFSS) 2022 (data anonim / *non-identifiable*).
- **Berkas Aktif:** `2022/heart_2022_with_nans.csv` (ukuran **133,39 MB**).
- **Dimensi Awal:** **445.132 baris** × **40 kolom** (6 atribut numerik, 34 atribut kategorikal).
- **Variabel Target:** `HadHeartAttack` (`Yes` / `No`) dengan ketidakseimbangan kelas ekstrem (*severe class imbalance*) sebesar **16,61 : 1** (93,67% `No`, 5,64% `Yes`, dan 0,69% `NULL`).

> Dataset tidak disimpan secara langsung di repositori ini karena berukuran besar; *notebook* mengunduh dataset secara otomatis langsung dari Kaggle menggunakan pustaka `kagglehub`.

---

## Arsitektur & Alur Kerja (*End-to-End Pipeline*)

```text
Kaggle API (kagglehub)
   │
   ▼
[Tahap 1] Data Ingestion & Optimalisasi Big Data (PySpark 4.0.5)
   ├── Konversi CSV (133,39 MB) → Apache Parquet (10,34× lebih cepat dibaca)
   └── Audit EDA: Skema, Missing Values (38/40 kolom), Duplikat (157 baris), Class Imbalance
   │
   ▼
[Tahap 2] Data Preprocessing & Feature Engineering (Zero Data Leakage)
   ├── Cleaning: Hapus 3.065 target NULL & 152 duplikat (Retensi 99,28% → 441.915 baris)
   ├── Clinical Outlier Capping (SleepHours, Height, Weight, BMI)
   ├── Imputasi Kategorikal ("Unknown") + Rekayasa Fitur (ComorbidityCount & DifficultyCount)
   ├── Stratified Train-Test Split 80:20 (354.011 Train | 87.904 Test)
   ├── Cost-Sensitive Class Weighting (Rasio Penalti 16,51× untuk kelas positif)
   └── Spark ML Pipeline (fit hanya di Train): Imputer Median → StandardScaler → StringIndexer → OneHotEncoder → SparseVector (220 fitur)
   │
   ▼
[Tahap 3] Pemodelan AI & Evaluasi Komparatif (Spark MLlib)
   ├── Model 1: Logistic Regression + Hyperparameter Tuning (TrainValidationSplit, L2 Ridge)
   ├── Model 2: Random Forest Classifier (50 trees, maxDepth=8)
   ├── Model 3: Gradient Boosted Trees / GBTClassifier (30 iterasi, maxDepth=5)
   └── Decision Threshold Optimization (Mode Skrining 0,50 vs. Mode Optimal F1 0,85)
   │
   ▼
[Tahap 4] Visualisasi, Interpretabilitas AI, & Clinical Knowledge
   ├── Kurva ROC & Precision-Recall Komparatif (fig1)
   ├── Heatmap Confusion Matrix & Kurva Threshold Trade-off (fig2, fig3)
   ├── Interpretabilitas Silang: Odds Ratio (LR) vs. Feature Importance (GBT) (fig4)
   └── Dashboard Clinical Knowledge Populasi 441.915 Pasien (fig5)
```

---

## Struktur Repositori

Struktur direktori yang direkomendasikan untuk repositori GitHub proyek ini:

```text
.
├── Caesar_Gian_103012300218_Big_Data_Final_Project.ipynb   # Notebook utama lengkap (Tahap 1–4)
├── figures/                                                # Grafik publikasi 300 DPI (ekstrak dari Final_Project_BigData.zip)
│   ├── fig1_roc_pr_curves.png
│   ├── fig2_confusion_matrix_comparison.png
│   ├── fig3_threshold_tradeoff.png
│   ├── fig4_feature_interpretability.png
│   └── fig5_clinical_knowledge_insights.png
├── results/                                                # Tabel ringkasan metrik & interpretabilitas
│   ├── model_comparison_metrics.csv
│   ├── threshold_analysis.csv
│   └── top_risk_factors.csv
├── requirements.txt                                        # Daftar dependensi Python
└── README.md                                               # Dokumentasi proyek & panduan eksekusi
```

---

## Teknologi dan Pustaka Utama

| Komponen | Teknologi / Pustaka | Peran dalam Proyek |
| :--- | :--- | :--- |
| **Big Data Processing** | Apache Spark (`PySpark 4.0.5`), Apache Parquet | Pemrosesan data terdistribusi, agregasi skala besar, penyimpanan kolumnar efisien |
| **Machine Learning** | `Spark MLlib` (`Pipeline`, `LogisticRegression`, `RandomForestClassifier`, `GBTClassifier`) | Pra-pemrosesan bebas *data leakage*, pelatihan model paralel, dan *hyperparameter tuning* |
| **Akuisisi Data** | `kagglehub` | Pengunduhan dataset langsung ke *ephemeral cache* Colab via Kaggle API |
| **Visualisasi & Evaluasi** | `Matplotlib`, `Seaborn`, `Scikit-learn`, `Pandas`, `NumPy` | Pembuatan grafik 300 DPI (ROC, PR, Confusion Matrix, *Odds Ratio*, *Clinical Dashboard*) |
| **Lingkungan Eksekusi** | Google Colaboratory (CPU 2 Core, OpenJDK 21) | Eksekusi *cloud notebook* yang mudah direproduksi |

---

## Panduan Menjalankan Proyek

### Opsi 1: Menjalankan di Google Colaboratory (Direkomendasikan)

Metode ini adalah cara termudah dan paling cepat karena seluruh lingkungan Java dan Python sudah tersedia di Google Colab.

#### 1. Siapkan API Token Kaggle
1. Masuk ke akun [Kaggle](https://www.kaggle.com/) Anda.
2. Buka **Settings → API → Create New Token** untuk memperoleh API token Anda.

#### 2. Unggah & Buka *Notebook* di Google Colab
1. Buka [Google Colaboratory](https://colab.research.google.com/).
2. Pilih **File → Upload notebook** (atau buka langsung dari tab **GitHub** dengan menempelkan URL repositori ini).
3. Pilih berkas `Caesar_Gian_103012300218_Big_Data_Final_Project.ipynb`.

#### 3. Konfigurasi Kredensial Secara Aman (*Colab Secrets*)
1. Klik ikon **kunci (🔑) — Secrets** pada bilah sisi kiri Google Colab.
2. Klik **+ Add new secret**, lalu tambahkan:
   - **Name:** `KAGGLE_API_TOKEN`
   - **Value:** *(tempelkan API token Kaggle Anda)*
3. Aktifkan sakelar **Notebook access** untuk *secret* tersebut.

> **Catatan:** Jika Anda tidak mengatur *Colab Secrets*, sel autentikasi akan otomatis menjalankan `kagglehub.login()` secara interaktif untuk meminta kredensial Kaggle Anda.

#### 4. Jalankan Seluruh Tahapan
1. Pilih menu **Runtime → Run all** (atau jalankan sel satu per satu secara berurutan dari Sel 1 hingga Sel 26).
2. Estimasi total waktu eksekusi pada CPU standar Google Colab (2 *core*): **±6–9 menit** (termasuk pengunduhan dataset, konversi Parquet, *preprocessing pipeline*, *hyperparameter tuning*, pelatihan 3 model AI, dan pembuatan 5 grafik).
3. Seluruh grafik 300 DPI dan tabel CSV hasil eksperimen akan tersimpan di `/content/figures/` dan dikemas otomatis ke `/content/hasil_visualisasi_laporan.zip`.

---

### Opsi 2: Menjalankan Secara Lokal (Jupyter Notebook / JupyterLab)

Jika ingin menjalankan proyek di mesin lokal (Windows/Linux/macOS):

1. **Prasyarat:** Pastikan **Python 3.10+** dan **Java JDK 17 atau 21** sudah terpasang (`java -version`).
2. **Kloning repositori dan pasang dependensi:**
   ```bash
   git clone <URL-REPOSITORI-GITHUB-ANDA>
   cd <NAMA-FOLDER-REPOSITORI>
   pip install -r requirements.txt
   ```
3. **Atur variabel lingkungan Kaggle API:**
   - **Linux / macOS:**
     ```bash
     export KAGGLE_API_TOKEN="token_kaggle_anda"
     ```
   - **Windows (PowerShell):**
     ```powershell
     $env:KAGGLE_API_TOKEN = "token_kaggle_anda"
     ```
4. **Sesuaikan path penyimpanan sementara:** Pada *notebook*, ganti direktori `/content/...` menjadi direktori lokal (misalnya `./outputs/...`), lalu jalankan:
   ```bash
   jupyter notebook Caesar_Gian_103012300218_Big_Data_Final_Project.ipynb
   ```

---

## Ringkasan Hasil Utama

### 1. Efisiensi Infrastruktur Big Data (Apache Spark + Parquet)
- **Waktu baca CSV (133,39 MB):** `11,99 detik`
- **Waktu baca Apache Parquet:** `1,16 detik` (**10,34× lebih cepat**, efisiensi waktu I/O **90,3%**)
- **Waktu eksekusi *Spark ML Pipeline* (441.915 baris → 220 fitur *SparseVector*):** `16,08 detik`

### 2. Perbandingan Kinerja Model AI (Data Uji: 87.904 Pasien)

| Peringkat | Model AI | ROC-AUC | PR-AUC | Recall (Sensitivity) | Specificity | Precision | F1-Score | Accuracy | Waktu Latih |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Logistic Regression (Tuned, L2)** | **0,8912** | 0,4076 | 0,7612 | **0,8423** | **0,2216** | **0,3433** | **0,8378** | 107,46 dtk *(6 kombinasi)* |
| **2** | **Gradient Boosted Trees (GBT)** | 0,8872 | **0,4096** | **0,7725** | 0,8310 | 0,2123 | 0,3331 | 0,8277 | 96,93 dtk |
| **3** | **Random Forest Classifier** | 0,8810 | 0,3946 | 0,7688 | 0,8234 | 0,2043 | 0,3228 | 0,8203 | **66,03 dtk** |

### 3. Optimasi *Decision Threshold* pada Model Terbaik (*Logistic Regression Tuned*)
- **Mode Skrining Awal (`Threshold = 0,50`):** Recall **76,12%** (3.727 TP, 1.169 FN), Specificity **84,23%**, Accuracy **83,78%**, F1-Score **0,3433** — cocok untuk deteksi dini risiko secara luas.
- **Mode Diagnosis Seimbang (`Threshold = 0,85`):** F1-Score meningkat **+36,6% menjadi 0,4690**, Precision naik lebih dari 2× lipat menjadi **45,37%**, Specificity **96,55%**, Accuracy **93,88%** (*False Positive* turun dari 13.091 menjadi 2.861).

### 4. Wawasan Klinis Utama (*Clinical Knowledge*)
- **Prediktor Paling Dominan:** Riwayat **Angina** menempati peringkat #1 pada kedua paradigma model (*Odds Ratio* `HadAngina = Yes` = **3,14×**; GBT *Feature Importance* `HadAngina = No` = **25,2%**; prevalensi populasi **45,5%** vs. **2,9%**).
- **Efek Kumulatif Komorbiditas (`ComorbidityCount`):** Fitur hasil rekayasa klinis menempati peringkat **#2 terpenting pada GBT (8,9%)**; prevalensi serangan jantung melonjak **~28× lipat** dari **1,3%** (0 penyakit penyerta) menjadi **36,2%** (5+ penyakit penyerta).
- **Faktor Usia, Penyakit Penyerta, & Gaya Hidup:** Risiko meningkat eksponensial dari **0,5%** (usia 18–24) hingga **14,1%** (usia ≥80 tahun). Riwayat stroke (26,1%), penyakit ginjal (17,9%), PPOK (16,9%), diabetes (14,3%), kehilangan seluruh gigi ($OR = 1{,}39\times$), jenis kelamin laki-laki ($OR = 1{,}37\times$), dan riwayat merokok merupakan determinan risiko utama.

---

## Tautan *Deliverables* Proyek

- **Kode Program (*Notebook* Utama):** [`Caesar_Gian_103012300218_Big_Data_Final_Project.ipynb`](./Caesar_Gian_103012300218_Big_Data_Final_Project.ipynb)
- **Laporan Proyek (10–15 Halaman):** *(Tambahkan tautan Google Drive / PDF laporan di sini)*
- **Video Presentasi (Durasi 10 Menit):** *(Tambahkan tautan YouTube / Google Drive video di sini)*

---

## Lisensi & Atribusi Data

Dataset bersumber dari survei publik **CDC BRFSS 2022** yang dikurasi melalui Kaggle (*Personal Key Indicators of Heart Disease - 2022 Update* oleh Kamil Pytlak) dan digunakan semata-mata untuk kepentingan akademik dan penelitian.
