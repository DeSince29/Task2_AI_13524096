# Task #2 Seleksi Laboratorium Inteligensi Buatan

Repositori ini berisi hasil pengerjaan Task #2 untuk Seleksi Laboratorium Inteligensi Buatan. Proyek ini terbagi menjadi dua bagian utama: 
1. **Local Search:** *Proof of Concept* (PoC) penyelesaian *Capacitated Facility Location Problem* (CFLP) menggunakan algoritma varian Hill-Climbing, Simulated Annealing, dan Genetic Algorithm.
2. **Machine Learning:** Implementasi algoritma Decision Tree Learning (CART), Logistic Regression, dan Support Vector Machine (SVM) secara *from scratch* menggunakan `numpy` untuk di-submit pada kompetisi prediksi komunitas di Kaggle.

---

## Struktur Repositori

    Task2_AI_13524096/
    ├── src/
    │   ├── local_search/         # Source code utama untuk algoritma Local Search
    │   │   ├── environment.py    # Definisi state, rules, dan objective function
    │   │   ├── algorithms.py     # Implementasi SA, Hill-Climbing, dan GA
    │   │   ├── visualization.py  # Fungsi rendering grafik (Matplotlib)
    │   │   └── main.py           # Eksekusi PoC berbasis teks/terminal
    │   └── dtl_lr_svm/           # Source code utama untuk algoritma Machine Learning
    │       └── models.py         # Class implementasi DTL, LR, dan SVM from scratch
    ├── notebooks/
    │   ├── local_search/         
    │   │   └── eksperimen.ipynb  # Notebook visualisasi pergerakan state dan cost
    │   └── dtl_lr_svm/           
    │       └── eksperimen.ipynb  # Notebook komparasi sklearn dan generate submisi Kaggle
    ├── data/                     # Folder penyimpan dataset Kaggle (train.csv, test.csv)
    ├── docs/
    │   └── Task2_AI_13524096.pdf # Laporan akhir (Spesifikasi Local Search & Write-up ML)
    └── README.md                 # Deskripsi repositori & panduan eksekusi

---

## Persyaratan Sistem (Prerequisites)

Pastikan Python sudah terinstal di sistem Anda. Instal seluruh pustaka (*library*) yang dibutuhkan dengan menjalankan perintah berikut di terminal:

    pip install numpy pandas matplotlib scikit-learn jupyter

---

## Cara Menjalankan Program

### Bagian 1: Local Search

**A. Menjalankan Proof of Concept (Berbasis Teks / Terminal)**
Program ini akan mencetak *state* awal, pergerakan *cost*, dan *state* akhir dari seluruh algoritma pencarian.
1. Buka terminal pada *root* repositori.
2. Jalankan perintah berikut:
    
    python src/local_search/main.py

**B. Menjalankan Visualisasi (Matplotlib)**
Visualisasi pergerakan *state* di dalam peta 2D dan kurva penurunan *cost* dieksekusi melalui Jupyter Notebook.
1. Buka file `notebooks/local_search/eksperimen.ipynb` menggunakan Jupyter Notebook atau VS Code.
2. Pilih *Python Environment* lokal Anda.
3. Jalankan seluruh sel (*Run All*) secara berurutan.

### Bagian 2: Machine Learning (DTL, LR, SVM)

Program ini memuat komparasi akurasi antara model *from scratch* dengan model dari `scikit-learn`, serta proses *generate* file CSV untuk submisi Kaggle.

1. Buka file `notebooks/dtl_lr_svm/eksperimen_ml.ipynb`.
2. Jalankan seluruh sel (*Run All*) secara berurutan.
3. Jika proses berhasil, file `submission.csv` akan ter-*generate* dan siap untuk di-*upload* ke halaman kompetisi Kaggle.