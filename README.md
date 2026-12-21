# Student Dropout Analysis and Prediction

## Business Understanding

Jaya Jaya Institut merupakan institusi pendidikan tinggi yang telah berdiri sejak tahun 2000. Salah satu permasalahan yang dihadapi institusi adalah mahasiswa yang tidak menyelesaikan pendidikannya atau mengalami _dropout_.

Tingginya angka dropout dapat berdampak terhadap keberhasilan institusi dalam mempertahankan mahasiswa dan meningkatkan kualitas pendidikan. Oleh karena itu, institusi membutuhkan informasi mengenai karakteristik mahasiswa yang berkaitan dengan dropout serta pendekatan berbasis data untuk membantu mengidentifikasi mahasiswa yang membutuhkan pendampingan.

Proyek ini memanfaatkan data mahasiswa untuk melakukan analisis eksploratif, membangun dashboard interaktif, dan mengembangkan model Machine Learning sebagai alat bantu identifikasi potensi dropout.

### Permasalahan Bisnis

1. Jaya Jaya Institut belum memiliki gambaran yang mudah dipahami mengenai karakteristik mahasiswa dan distribusi status akademiknya.
2. Institusi perlu memahami faktor-faktor yang berkaitan dengan mahasiswa yang mengalami dropout, terutama dari sisi akademik dan finansial.
3. Institusi membutuhkan pendekatan berbasis data untuk mengidentifikasi mahasiswa yang berpotensi mengalami dropout.
4. Institusi membutuhkan media visualisasi untuk memonitor kondisi mahasiswa dan mendukung pengambilan keputusan.

### Cakupan Proyek

1. **Data Understanding**
   - Memahami struktur dan karakteristik dataset mahasiswa.
   - Memeriksa kualitas data dan distribusi status mahasiswa.
   - Mengidentifikasi kelompok fitur demografis, akademik, dan finansial.

2. **Data Preparation**
   - Memeriksa missing values, data duplikat, dan outlier.
   - Memilih fitur yang digunakan dalam pemodelan.
   - Memisahkan mahasiswa berstatus `Enrolled` dari data pemodelan.
   - Mengubah target menjadi klasifikasi biner: `Dropout` dan `Graduate`.
   - Melakukan encoding pada fitur kategorikal nominal dan scaling pada fitur numerikal.
   - Melakukan undersampling hanya pada data training.

3. **Exploratory Data Analysis (EDA)**
   - Menganalisis karakteristik mahasiswa berdasarkan fitur demografis.
   - Menganalisis hubungan antara faktor finansial dan status mahasiswa.
   - Menganalisis performa akademik semester pertama dan kedua.
   - Mengidentifikasi fitur yang memiliki perbedaan proporsi dropout.

4. **Model Development**
   - Mengembangkan Decision Tree, Random Forest, dan Logistic Regression.
   - Melakukan hyperparameter tuning menggunakan GridSearchCV.
   - Menggunakan Stratified 5-Fold Cross-Validation.
   - Membandingkan model menggunakan precision, recall, F1-score, ROC-AUC, dan Average Precision.
   - Memilih model berdasarkan performa deteksi kelas Dropout.

5. **Business Dashboard**
   - Mengembangkan dashboard interaktif menggunakan Metabase.
   - Menampilkan distribusi status mahasiswa.
   - Memvisualisasikan dropout rate berdasarkan faktor finansial dan program studi.
   - Menampilkan perbandingan performa akademik berdasarkan status mahasiswa.

6. **Machine Learning Prototype**
   - Mengembangkan prototype prediksi menggunakan Streamlit.
   - Mengintegrasikan model Logistic Regression.
   - Menampilkan prediksi status dan skor probabilitas Dropout.

---

### Persiapan

#### Sumber Dataset

Dataset yang digunakan dalam proyek ini disediakan oleh Dicoding melalui repository berikut:

- Repository: https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance
- Nama dataset: Predict Students' Dropout and Academic Success.

#### Environment

Proyek ini dikembangkan menggunakan Python 3.9.25 dan Conda sebagai pengelola environment.

Berikut langkah untuk menyiapkan environment proyek.

**1. Membuat Conda environment**

```bash
conda create -n student-dropout python=3.9 -y
```

**2. Mengaktifkan environment**

```bash
conda activate student-dropout
```

**3. Memastikan versi Python**

```bash
python --version
```

**4. Menginstal dependensi**

Pastikan terminal berada di direktori utama proyek yang memiliki file `requirements.txt`, kemudian jalankan:

```bash
pip install -r requirements.txt
```

#### Konfigurasi Database Supabase

Proyek ini menggunakan PostgreSQL dari Supabase untuk menyimpan dan mengakses data. Proses koneksi database menggunakan environment variable `DATABASE_URL` agar kredensial tidak ditulis langsung di dalam source code.

Untuk menyiapkan koneksi:

1. Buat file `.env` pada direktori utama proyek.
2. Tambahkan environment variable berikut:

   ```env
   DATABASE_URL=postgresql://username:password@host:port/database
   ```

3. Ganti nilai tersebut menggunakan connection string PostgreSQL dari pengaturan database Supabase.
4. Pastikan package `python-dotenv` dan `SQLAlchemy` telah terinstal sesuai `requirements.txt`.
5. Pastikan file `.env` tidak disertakan dalam repository atau dibagikan karena berisi informasi koneksi database.

Sebagai panduan konfigurasi, proyek menyediakan file `.env.example` tanpa kredensial asli. Salin file tersebut menjadi `.env`, kemudian isi dengan konfigurasi database milik masing-masing pengguna.

#### Konfigurasi Tambahan

Sebelum menjalankan proyek, pastikan beberapa file dan konfigurasi berikut tersedia:

- File `requirements.txt` berisi seluruh library yang dibutuhkan untuk menjalankan proyek.
- File model `model/logistic_regression_model.joblib` tersedia agar prototype Streamlit dapat melakukan prediksi.
- File database Metabase `metabase.db.mv.db` tersedia untuk menjalankan business dashboard secara lokal.
- Docker Desktop telah terinstal dan berjalan apabila ingin menjalankan dashboard Metabase secara lokal.
- Koneksi PostgreSQL Supabase yang digunakan oleh dashboard masih aktif dan dapat diakses.

Struktur file utama proyek:

```text
project/
├── app.py
├── requirements.txt
├── model/
│   └── logistic_regression_model.joblib
├── metabase.db.mv.db
└── README.md
```

## Data Understanding

Dataset yang digunakan dalam proyek ini disediakan oleh Dicoding melalui repository:

https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance

Dataset terdiri dari 4.424 data mahasiswa dengan 36 fitur prediktor dan satu fitur target, yaitu `Status`.

Target memiliki tiga kategori:

- `Dropout`: Mahasiswa yang tidak menyelesaikan pendidikannya.
- `Graduate`: Mahasiswa yang telah menyelesaikan pendidikannya.
- `Enrolled`: Mahasiswa yang masih terdaftar atau sedang menempuh pendidikan.

Distribusi status mahasiswa:

| Status    |    Jumlah | Persentase |
| --------- | --------: | ---------: |
| Dropout   |     1.421 |     32,12% |
| Graduate  |     2.209 |     49,93% |
| Enrolled  |       794 |     17,95% |
| **Total** | **4.424** |   **100%** |

Dalam pemodelan, hanya mahasiswa berstatus `Dropout` dan `Graduate` yang digunakan sebagai data berlabel. Mahasiswa `Enrolled` tidak disertakan dalam pelatihan maupun evaluasi karena status akhirnya belum diketahui. Data tersebut digunakan untuk memperoleh prediksi potensi dropout.

---

## Business Dashboard

Dashboard dibuat menggunakan Metabase dan diberi nama **Student Dropout Analysis**. Dashboard ini bertujuan membantu Jaya Jaya Institut memahami kondisi mahasiswa dan memonitor performa akademik melalui visualisasi data.

### 1. Overview

Menampilkan ringkasan kondisi mahasiswa:

- Total Students: 4.424 mahasiswa.
- Total Graduate: 2.209 mahasiswa.
- Total Dropout: 1.421 mahasiswa.
- Student Dropout Rate: 32,12%.

### 2. Financial Factors

Dashboard menampilkan dropout rate berdasarkan program studi dan beberapa karakteristik finansial.

Beberapa temuan dari analisis data:

- Mahasiswa yang belum melunasi biaya pendidikan memiliki dropout rate sebesar **86,55%**, sedangkan mahasiswa yang sudah melunasi biaya pendidikan memiliki dropout rate sebesar **24,74%**.
- Mahasiswa yang memiliki status debtor memiliki dropout rate sebesar **62,03%**, sedangkan mahasiswa tanpa status debtor sebesar **28,28%**.
- Mahasiswa yang tidak memiliki beasiswa memiliki dropout rate sebesar **38,71%**, sedangkan mahasiswa yang memiliki beasiswa sebesar **12,19%**.
- Berdasarkan program studi, Equinculture memiliki dropout rate sebesar **55,32%**.

Angka tersebut menunjukkan adanya perbedaan proporsi dropout berdasarkan kondisi finansial dan program studi. Temuan ini merupakan hubungan deskriptif dan tidak membuktikan hubungan sebab-akibat.

### 3. Academic Performance

Dashboard menampilkan perbandingan:

- Average Grade by Status - 1st Semester.
- Average Grade by Status - 2nd Semester.
- Average Approved Courses by Status - 1st Semester.
- Average Approved Courses by Status - 2nd Semester.

Hasil analisis menunjukkan perbedaan performa akademik yang cukup jelas berdasarkan status mahasiswa.

Rata-rata rasio mata kuliah yang berhasil diselesaikan:

| Status   | Semester 1 | Semester 2 |
| -------- | ---------: | ---------: |
| Dropout  |     40,60% |     31,01% |
| Enrolled |     71,35% |     67,31% |
| Graduate |     93,50% |     93,21% |

Mahasiswa Dropout memiliki rata-rata rasio keberhasilan penyelesaian mata kuliah yang lebih rendah dibandingkan mahasiswa Graduate. Temuan ini menunjukkan bahwa performa akademik berkaitan dengan status akhir mahasiswa.

### Menjalankan Business Dashboard

Dashboard dibuat menggunakan Metabase dan dijalankan melalui Docker.

**Persiapan:**

- Install Docker Desktop.
- Pastikan Docker Desktop sedang berjalan.
- Pastikan file `metabase.db.mv.db` tersedia di direktori utama proyek.

**Langkah menjalankan Metabase:**

1. Buka PowerShell pada direktori utama proyek.
2. Buat folder database Metabase:

   ```powershell
   New-Item -ItemType Directory -Force .\metabase.db
   ```

3. Salin database Metabase:

   ```powershell
   Copy-Item .\metabase.db.mv.db .\metabase.db\metabase.db.mv.db
   ```

4. Jalankan Metabase:

   ```powershell
   docker run -d --name metabase -p 3000:3000 -v "${PWD}\metabase.db:/metabase.db" metabase/metabase:v0.65.9.1
   ```

5. Tunggu hingga Metabase selesai melakukan proses startup.
6. Buka dashboard melalui browser:

   ```text
   http://localhost:3000
   ```

7. Login menggunakan informasi akun reviewer yang telah disediakan.

**Akses Login Dashboard**
email: root123@gmail.com
password: root123

**Catatan:**

- Dashboard menggunakan koneksi PostgreSQL Supabase. Pastikan database Supabase masih aktif dan dapat diakses agar seluruh visualisasi dapat ditampilkan.
- File `metabase.db.mv.db` menyimpan konfigurasi Metabase, bukan salinan data utama mahasiswa dari Supabase.
- Jika container Metabase sudah pernah dibuat, container lama perlu dihentikan dan dihapus sebelum menjalankan perintah pembuatan container dengan nama yang sama.

---

## Modeling dan Evaluation

### Persiapan Pemodelan

Pemodelan dilakukan menggunakan target biner:

- `1`: Dropout.
- `0`: Graduate.

Mahasiswa berstatus `Enrolled` dikeluarkan dari proses training dan testing karena belum memiliki status akhir yang dapat digunakan sebagai label.

Dataset pemodelan terdiri dari 3.630 mahasiswa:

- 1.421 mahasiswa Dropout.
- 2.209 mahasiswa Graduate.

Data dibagi menggunakan stratified train-test split dengan proporsi 80:20 dan `random_state=42`.

Data training kemudian diseimbangkan menggunakan Random Undersampling sehingga masing-masing kelas memiliki 1.137 data. Dengan demikian, data training setelah undersampling terdiri dari 2.274 data, yaitu 1.137 Dropout dan 1.137 Graduate.

Data testing tetap menggunakan distribusi aslinya dan tidak mengalami resampling. Hal ini dilakukan agar evaluasi model mencerminkan distribusi kelas pada data yang tidak diseimbangkan.

### Fitur Model

Dataset memiliki 36 fitur prediktor. Setelah mempertimbangkan kebutuhan analisis dan pemodelan, dipilih 24 fitur untuk digunakan dalam model.

Fitur tersebut dikelompokkan menjadi:

| Kelompok Fitur      | Jumlah |
| ------------------- | -----: |
| Kategorikal nominal |      4 |
| Biner               |      5 |
| Numerikal           |     15 |
| **Total**           | **24** |

Fitur yang digunakan meliputi karakteristik demografis, latar belakang pendidikan, kondisi finansial, dan performa akademik semester pertama serta kedua.

Fitur kategorikal nominal diproses menggunakan `OneHotEncoder`, fitur numerikal menggunakan `StandardScaler`, sedangkan fitur biner diteruskan tanpa transformasi tambahan.

Seluruh preprocessing disimpan dalam Pipeline bersama model agar proses transformasi pada data baru konsisten dengan proses training.

### Pengembangan dan Pemilihan Model

Tiga algoritma digunakan untuk membandingkan performa prediksi:

1. **Decision Tree:** digunakan sebagai model berbasis pohon keputusan yang dapat menangkap pola nonlinier.
2. **Random Forest:** digunakan sebagai model ensemble yang menggabungkan beberapa decision tree.
3. **Logistic Regression:** digunakan sebagai model klasifikasi yang relatif mudah diinterpretasikan dan dapat menghasilkan skor probabilitas.

Hyperparameter tuning dilakukan menggunakan GridSearchCV dengan Stratified 5-Fold Cross-Validation. Recall digunakan sebagai metrik utama pencarian parameter karena tujuan utama model adalah mengidentifikasi sebanyak mungkin mahasiswa yang benar-benar mengalami dropout.

Hasil perbandingan recall terbaik dari cross-validation:

| Model               | Best CV Recall |
| ------------------- | -------------: |
| Logistic Regression |     **0,8725** |
| Random Forest       |         0,8505 |
| Decision Tree       |         0,8267 |

Logistic Regression memperoleh recall cross-validation tertinggi, yaitu 0,8725. Model terbaik dari masing-masing pencarian parameter kemudian dievaluasi menggunakan data testing asli.

### Hasil Evaluasi pada Data Testing

| Metrik            | Decision Tree | Random Forest | Logistic Regression |
| ----------------- | ------------: | ------------: | ------------------: |
| Precision Dropout |          0,87 |          0,86 |                0,86 |
| Recall Dropout    |          0,88 |          0,92 |            **0,95** |
| F1-score Dropout  |          0,88 |          0,89 |            **0,90** |
| Accuracy          |          0,90 |          0,91 |            **0,92** |
| ROC-AUC           |        0,8914 |        0,9690 |          **0,9764** |
| Average Precision |        0,8192 |        0,9636 |          **0,9743** |

Average Precision (AP) merupakan ukuran ringkasan performa kurva Precision-Recall. Metrik ini membantu menilai kemampuan model dalam mengidentifikasi kelas Dropout, terutama ketika distribusi kelas tidak seimbang.

### Model Terpilih

**Logistic Regression dipilih sebagai model final** karena menghasilkan performa terbaik pada seluruh metrik evaluasi yang dibandingkan, terutama recall kelas Dropout sebesar 0,95.

Interpretasi hasil evaluasi:

- **Precision 0,86:** dari seluruh mahasiswa yang diprediksi Dropout, sekitar 86% benar-benar berstatus Dropout.
- **Recall 0,95:** model berhasil mendeteksi sekitar 95% mahasiswa yang benar-benar Dropout pada data testing.
- **F1-score 0,90:** menunjukkan keseimbangan antara precision dan recall.
- **ROC-AUC 0,9764:** menunjukkan kemampuan model yang sangat baik dalam membedakan kelas Dropout dan Graduate.
- **Average Precision 0,9743:** menunjukkan performa yang sangat baik dalam mengidentifikasi kelas Dropout berdasarkan urutan skor prediksi.

Evaluasi menggunakan data testing asli yang tidak mengalami undersampling. Prediksi kelas menggunakan threshold default Logistic Regression, yaitu 0,5.

### Confusion Matrix

Confusion matrix Logistic Regression pada data testing:

| Kondisi         | Prediksi Graduate | Prediksi Dropout |
| --------------- | ----------------: | ---------------: |
| Aktual Graduate |               397 |               45 |
| Aktual Dropout  |                15 |              269 |

Dari hasil tersebut diperoleh:

- True Negative (TN): 397 mahasiswa Graduate berhasil diprediksi sebagai Graduate.
- False Positive (FP): 45 mahasiswa Graduate salah diprediksi sebagai Dropout.
- False Negative (FN): 15 mahasiswa Dropout salah diprediksi sebagai Graduate.
- True Positive (TP): 269 mahasiswa Dropout berhasil diprediksi sebagai Dropout.

Dalam konteks institusi:

- **False Negative (FN)** merupakan kondisi yang perlu diperhatikan karena mahasiswa yang sebenarnya mengalami dropout tidak teridentifikasi oleh model. Hal ini dapat menyebabkan mahasiswa yang membutuhkan pendampingan tidak masuk dalam prioritas pemantauan.
- **False Positive (FP)** berarti mahasiswa yang sebenarnya berstatus Graduate diprediksi sebagai Dropout. Kondisi ini dapat menyebabkan institusi memberikan perhatian tambahan kepada mahasiswa yang sebenarnya tidak mengalami dropout.

Hasil tersebut menunjukkan bahwa model berhasil mengidentifikasi 269 dari 284 mahasiswa Dropout pada data testing. Meskipun demikian, masih terdapat 15 mahasiswa Dropout yang tidak terdeteksi.

Model ini tidak dimaksudkan sebagai penentu otomatis status mahasiswa. Hasil prediksi sebaiknya digunakan sebagai informasi awal untuk menyusun prioritas pendampingan dan perlu dikombinasikan dengan evaluasi langsung oleh pihak akademik.

**Lokasi model:** `model/logistic_regression_model.joblib`

### Prediksi Mahasiswa Enrolled

Sebanyak 794 mahasiswa berstatus `Enrolled` tidak digunakan dalam proses training maupun testing. Model final digunakan untuk menghasilkan prediksi status dan skor probabilitas Dropout bagi mahasiswa tersebut.

**Hasil prediksi mahasiswa Enrolled:**

| Prediksi Status |  Jumlah | Persentase |
| --------------- | ------: | ---------: |
| Dropout         |     465 |     58,56% |
| Graduate        |     329 |     41,44% |
| **Total**       | **794** |   **100%** |

Selain prediksi kelas, skor probabilitas Dropout dikelompokkan menjadi tiga tingkat risiko untuk membantu interpretasi hasil:

| Tingkat Risiko | Rentang Probabilitas Dropout |  Jumlah | Persentase |
| -------------- | ---------------------------- | ------: | ---------: |
| Tinggi         | ≥ 0,60                       |     396 |     49,87% |
| Sedang         | ≥ 0,30 dan < 0,60            |     182 |     22,92% |
| Rendah         | < 0,30                       |     216 |     27,20% |
| **Total**      |                              | **794** |   **100%** |

Batas kategori risiko tersebut merupakan pengelompokan operasional untuk membantu prioritas pemantauan, bukan batas risiko yang telah divalidasi secara klinis atau institusional.

Perlu dibedakan bahwa threshold 0,5 digunakan model untuk menentukan prediksi kelas Dropout atau Graduate, sedangkan batas 0,30 dan 0,60 digunakan untuk mengelompokkan skor probabilitas menjadi tingkat risiko.

Hasil prediksi ini merupakan estimasi model, bukan status akhir mahasiswa. Karena status akhir mahasiswa Enrolled belum diketahui, hasil tersebut belum dapat digunakan untuk menghitung ketepatan prediksi pada kelompok ini.

### Batasan Model

Beberapa batasan yang perlu diperhatikan:

1. Model hanya dilatih menggunakan mahasiswa berstatus Dropout dan Graduate. Status akhir mahasiswa Enrolled belum diketahui sehingga hasil prediksinya belum dapat diverifikasi.
2. Model menggunakan fitur akademik semester pertama dan kedua. Dengan demikian, model lebih tepat digunakan setelah informasi semester kedua tersedia, bukan ketika mahasiswa baru mendaftar.
3. Evaluasi dilakukan menggunakan data testing sebanyak 726 mahasiswa. Hasil pada data tersebut belum menjamin performa yang sama pada periode akademik berikutnya.
4. Data training diseimbangkan menggunakan undersampling sehingga distribusi kelas saat training berbeda dari distribusi populasi sebenarnya. Oleh karena itu, skor probabilitas yang dihasilkan belum tentu merepresentasikan probabilitas dropout aktual dan perlu ditafsirkan secara hati-hati.
5. Kategori risiko yang digunakan merupakan pengelompokan operasional berdasarkan skor model, bukan batas risiko yang telah divalidasi.
6. Model perlu dievaluasi secara berkala menggunakan data mahasiswa dari periode akademik terbaru untuk mengetahui apakah performanya tetap konsisten.

---

## Menjalankan Sistem Machine Learning

Prototype Machine Learning dikembangkan menggunakan Streamlit dan mengintegrasikan model Logistic Regression yang telah dilatih.

Aplikasi menyediakan form input berisi 24 fitur yang digunakan dalam proses pemodelan, yaitu:

- 4 fitur kategorikal nominal.
- 5 fitur biner.
- 15 fitur numerikal.

Setelah pengguna memasukkan karakteristik mahasiswa, aplikasi memproses input menggunakan preprocessing yang telah tersimpan dalam Pipeline dan menghasilkan prediksi kelas serta skor probabilitas untuk kelas Dropout dan Graduate.

Hasil prediksi terdiri dari dua kategori:

- **Dropout:** mahasiswa diprediksi termasuk kelas Dropout.
- **Graduate:** mahasiswa diprediksi termasuk kelas Graduate.

Skor probabilitas Dropout ditampilkan sebagai informasi tambahan untuk membantu pihak institusi memahami hasil prediksi model. Skor tersebut bukan jaminan bahwa mahasiswa akan mengalami dropout.

### Menjalankan Prototype secara Lokal

1. Pastikan Conda environment proyek telah tersedia dan aktif:

   ```bash
   conda activate student-dropout
   ```

2. Pastikan file model tersedia:

   ```text
   model/logistic_regression_model.joblib
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi:

   ```bash
   streamlit run app.py
   ```

5. Buka alamat lokal yang ditampilkan Streamlit melalui browser.

**Streamlit Community URL:**

https://student-dropout-rouf.streamlit.app/

---

## Conclusion

Berdasarkan hasil analisis terhadap 4.424 data mahasiswa Jaya Jaya Institut, ditemukan bahwa sebanyak 1.421 mahasiswa atau **32,12%** berstatus Dropout. Sementara itu, 2.209 mahasiswa (49,93%) telah menyelesaikan pendidikan dan 794 mahasiswa (17,95%) masih berstatus Enrolled.

### 1. Gambaran Karakteristik Mahasiswa

Dashboard Student Dropout Analysis memberikan gambaran mengenai distribusi status akademik mahasiswa berdasarkan program studi, kondisi finansial, dan performa akademik.

Dari total 4.424 mahasiswa, sekitar sepertiga tercatat mengalami dropout. Informasi ini menunjukkan perlunya pemantauan kondisi mahasiswa secara lebih terstruktur agar institusi dapat mengidentifikasi kelompok yang membutuhkan perhatian.

### 2. Faktor yang Berkaitan dengan Dropout

Hasil Exploratory Data Analysis menunjukkan bahwa kondisi finansial dan performa akademik memiliki perbedaan proporsi yang cukup jelas berdasarkan status mahasiswa.

Dari sisi finansial:

- Mahasiswa yang belum melunasi biaya pendidikan memiliki dropout rate sebesar **86,55%**, dibandingkan 24,74% pada mahasiswa yang sudah melunasi biaya pendidikan.
- Mahasiswa dengan status debtor memiliki dropout rate sebesar **62,03%**, sedangkan mahasiswa tanpa status debtor sebesar 28,28%.
- Mahasiswa yang tidak memiliki beasiswa memiliki dropout rate sebesar **38,71%**, dibandingkan 12,19% pada mahasiswa yang memiliki beasiswa.

Dari sisi akademik, rata-rata rasio mata kuliah yang berhasil diselesaikan oleh mahasiswa Dropout hanya sebesar **40,60% pada semester pertama dan 31,01% pada semester kedua**. Angka tersebut lebih rendah dibandingkan mahasiswa Graduate, yaitu 93,50% dan 93,21%.

Selain itu, program studi Equinculture memiliki dropout rate sebesar **55,32%**. Temuan tersebut menunjukkan adanya perbedaan tingkat dropout berdasarkan program studi.

Secara keseluruhan, profil kelompok yang perlu mendapat perhatian lebih mencakup mahasiswa yang mengalami kendala pembayaran biaya pendidikan, memiliki status debtor, tidak memiliki beasiswa, serta menunjukkan tingkat keberhasilan akademik yang rendah. Temuan ini merupakan hubungan berdasarkan data historis dan tidak dapat langsung diartikan sebagai hubungan sebab-akibat.

### 3. Identifikasi Mahasiswa Berpotensi Dropout

Tiga model, yaitu Decision Tree, Random Forest, dan Logistic Regression, telah dibandingkan menggunakan Stratified 5-Fold Cross-Validation. Logistic Regression memperoleh recall cross-validation tertinggi sebesar **0,8725**.

Pada data testing asli, Logistic Regression dipilih sebagai model final dengan hasil:

- Precision Dropout: **0,86**
- Recall Dropout: **0,95**
- F1-score Dropout: **0,90**
- ROC-AUC: **0,9764**
- Average Precision: **0,9743**
- Accuracy: **0,92**

Recall sebesar 0,95 menunjukkan bahwa model mampu mendeteksi sekitar 95% mahasiswa yang benar-benar mengalami dropout pada data testing. Sementara itu, precision sebesar 0,86 menunjukkan bahwa sekitar 86% mahasiswa yang ditandai sebagai Dropout memang termasuk kelas tersebut.

Berdasarkan confusion matrix, model berhasil mendeteksi 269 dari 284 mahasiswa Dropout. Namun, masih terdapat 15 mahasiswa Dropout yang diprediksi sebagai Graduate. Oleh karena itu, hasil prediksi perlu digunakan sebagai alat bantu penyaringan awal, bukan sebagai penentu otomatis status mahasiswa.

Model juga diterapkan pada 794 mahasiswa berstatus Enrolled yang tidak digunakan selama training dan testing. Hasil prediksinya menunjukkan:

- **465 mahasiswa (58,56%)** diprediksi Dropout.
- **329 mahasiswa (41,44%)** diprediksi Graduate.

Berdasarkan pengelompokan skor probabilitas Dropout, diperoleh:

- **396 mahasiswa (49,87%)** berada pada kategori risiko tinggi.
- **182 mahasiswa (22,92%)** berada pada kategori risiko sedang.
- **216 mahasiswa (27,20%)** berada pada kategori risiko rendah.

Hasil tersebut masih berupa estimasi model karena status akhir mahasiswa Enrolled belum diketahui. Oleh sebab itu, prediksi ini belum dapat dianggap sebagai jumlah mahasiswa yang benar-benar akan mengalami dropout.

### 4. Pemanfaatan Dashboard dan Prototype

Dashboard Metabase dapat dimanfaatkan pihak institusi untuk memonitor distribusi status mahasiswa, mengamati perbedaan dropout rate berdasarkan kondisi finansial dan program studi, serta membandingkan performa akademik.

Sementara itu, prototype Streamlit dapat digunakan untuk memasukkan informasi mahasiswa dan memperoleh prediksi status beserta skor probabilitas Dropout.

Kedua solusi tersebut dapat mendukung institusi dalam menyusun prioritas pendampingan, seperti menghubungi mahasiswa yang mengalami kendala finansial, memberikan bimbingan akademik, dan melakukan pemantauan perkembangan hasil belajar.

Namun, hasil prediksi tidak boleh dijadikan keputusan otomatis. Pihak institusi tetap perlu melakukan verifikasi dan evaluasi langsung terhadap kondisi mahasiswa sebelum menentukan bentuk pendampingan.

### Rekomendasi Action Items

Berdasarkan hasil analisis eksploratif, dashboard, dan prediksi model Machine Learning, berikut beberapa rekomendasi tindakan yang dapat diterapkan Jaya Jaya Institut untuk membantu mengurangi risiko dropout mahasiswa.

1. **Intervensi finansial bagi mahasiswa yang mengalami kendala pembayaran**

   **Temuan:** Mahasiswa yang belum melunasi biaya pendidikan memiliki dropout rate sebesar **86,55%**, jauh lebih tinggi dibandingkan mahasiswa yang sudah melunasi biaya pendidikan, yaitu **24,74%**. Mahasiswa dengan status debtor juga memiliki dropout rate sebesar **62,03%**, dibandingkan 28,28% pada mahasiswa tanpa status debtor.

   **Tindakan:** Bagian administrasi keuangan dan kemahasiswaan dapat mengidentifikasi mahasiswa yang memiliki tunggakan pembayaran atau status debtor. Selanjutnya, institusi dapat menawarkan konsultasi pembayaran, skema cicilan, serta informasi bantuan finansial atau beasiswa sesuai kebijakan yang berlaku.

   **Indikator keberhasilan:** Penurunan proporsi mahasiswa yang masih memiliki tunggakan pada semester berikutnya serta penurunan dropout rate pada kelompok mahasiswa yang menjadi sasaran intervensi.

2. **Peningkatan akses informasi dan bantuan beasiswa**

   **Temuan:** Mahasiswa yang tidak memiliki beasiswa memiliki dropout rate sebesar **38,71%**, sedangkan mahasiswa penerima beasiswa memiliki dropout rate sebesar **12,19%**.

   **Tindakan:** Bagian kemahasiswaan dapat melakukan sosialisasi program beasiswa secara berkala, menyediakan informasi persyaratan bantuan finansial, serta membantu mahasiswa yang memenuhi kriteria untuk mengajukan beasiswa.

   **Indikator keberhasilan:** Meningkatnya jumlah mahasiswa yang memperoleh atau mengakses bantuan finansial serta menurunnya dropout rate pada kelompok mahasiswa yang sebelumnya teridentifikasi memiliki keterbatasan finansial.

3. **Pendampingan akademik bagi mahasiswa dengan capaian mata kuliah rendah**

   **Temuan:** Rata-rata rasio mata kuliah yang berhasil diselesaikan mahasiswa Dropout hanya sebesar **40,60% pada semester pertama dan 31,01% pada semester kedua**. Angka tersebut lebih rendah dibandingkan mahasiswa Graduate, yaitu 93,50% dan 93,21%.

   **Tindakan:** Dosen pembimbing akademik dan program studi dapat memantau jumlah mata kuliah yang berhasil diselesaikan mahasiswa setiap semester. Mahasiswa dengan rasio keberhasilan mata kuliah rendah dapat diberikan sesi konsultasi akademik, bimbingan belajar, dan rencana perbaikan studi.

   **Indikator keberhasilan:** Meningkatnya rata-rata rasio mata kuliah yang berhasil diselesaikan oleh kelompok mahasiswa sasaran serta menurunnya dropout rate pada kelompok tersebut di semester berikutnya.

4. **Evaluasi dan pendampingan pada program studi dengan dropout rate tinggi**

   **Temuan:** Program studi Equinculture memiliki dropout rate sebesar **55,32%**, lebih tinggi dibandingkan angka dropout keseluruhan sebesar 32,12%.

   **Tindakan:** Pihak pengelola program studi dapat melakukan evaluasi lebih lanjut terhadap perkembangan akademik, kendala pembelajaran, dan kebutuhan pendampingan mahasiswa. Program studi juga dapat mengadakan konsultasi akademik secara berkala untuk mahasiswa yang menunjukkan kesulitan dalam menyelesaikan mata kuliah.

   **Indikator keberhasilan:** Penurunan dropout rate pada program studi Equinculture pada periode akademik berikutnya serta meningkatnya tingkat penyelesaian mata kuliah mahasiswa.

5. **Pemanfaatan model untuk menentukan prioritas pendampingan mahasiswa Enrolled**

   **Temuan:** Model Logistic Regression memprediksi **465 dari 794 mahasiswa Enrolled (58,56%)** sebagai Dropout. Berdasarkan pengelompokan skor probabilitas, terdapat **396 mahasiswa (49,87%)** dalam kategori risiko tinggi, 182 mahasiswa (22,92%) dalam kategori risiko sedang, dan 216 mahasiswa (27,20%) dalam kategori risiko rendah.

   **Tindakan:** Bagian kemahasiswaan bersama dosen pembimbing akademik dapat menggunakan hasil prediksi sebagai daftar awal untuk menentukan prioritas pendampingan. Mahasiswa dengan kategori risiko tinggi dapat diprioritaskan untuk dihubungi dan menjalani konsultasi terkait kondisi akademik maupun finansial. Mahasiswa kategori sedang dapat dimasukkan ke dalam pemantauan berkala, sedangkan kategori rendah tetap mengikuti pemantauan akademik rutin.

   **Indikator keberhasilan:** Persentase mahasiswa kategori risiko tinggi yang berhasil dihubungi dan memperoleh pendampingan, perkembangan akademik setelah intervensi, serta perubahan status mahasiswa pada periode akademik berikutnya. Hasil prediksi perlu diverifikasi terlebih dahulu dan tidak digunakan sebagai penetapan otomatis bahwa mahasiswa akan dropout.

6. **Evaluasi berkala terhadap performa model dan hasil intervensi**

   **Temuan:** Model Logistic Regression memperoleh recall Dropout sebesar **0,95** dan Average Precision sebesar **0,9743** pada data testing. Meskipun demikian, model masih menghasilkan 15 False Negative, yaitu mahasiswa Dropout yang diprediksi sebagai Graduate. Selain itu, status akhir mahasiswa Enrolled yang diprediksi belum diketahui.

   **Tindakan:** Tim pengelola data dan pihak akademik dapat melakukan evaluasi model setiap akhir periode akademik dengan membandingkan hasil prediksi terhadap status akhir mahasiswa yang sebenarnya. Evaluasi juga perlu mencakup mahasiswa yang sebelumnya menerima pendampingan untuk mengetahui apakah intervensi yang diberikan membantu meningkatkan keberlanjutan studi.

   **Indikator keberhasilan:** Performa model tetap terjaga pada data periode terbaru, khususnya recall kelas Dropout dan Average Precision, serta adanya penurunan dropout rate pada kelompok sasaran pendampingan dibandingkan periode sebelumnya.
