# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

Jaya Jaya Institut merupakan salah satu institusi pendidikan perguruan tinggi yang telah berdiri sejak tahun 2000. Selama beroperasi, institusi ini telah menghasilkan banyak lulusan dengan reputasi yang baik. Namun, terdapat permasalahan yang perlu mendapatkan perhatian, yaitu banyaknya mahasiswa yang tidak menyelesaikan pendidikannya atau mengalami _dropout_.

Tingginya angka dropout dapat berdampak terhadap keberhasilan institusi dalam mempertahankan mahasiswa dan meningkatkan kualitas pendidikan. Oleh karena itu, Jaya Jaya Institut ingin mengidentifikasi mahasiswa yang berpotensi mengalami dropout sedini mungkin agar dapat diberikan bimbingan dan pendampingan khusus.

Untuk membantu menyelesaikan permasalahan tersebut, proyek ini memanfaatkan data mahasiswa untuk melakukan analisis terhadap karakteristik dan performa akademik. Selain itu, dikembangkan dashboard interaktif untuk mempermudah pemantauan kondisi mahasiswa serta model Machine Learning untuk memprediksi status mahasiswa.

### Permasalahan Bisnis

Berdasarkan latar belakang tersebut, terdapat beberapa permasalahan bisnis yang ingin diselesaikan:

1. Jaya Jaya Institut belum memiliki gambaran yang mudah dipahami mengenai karakteristik mahasiswa dan distribusi status akademiknya.
2. Institusi perlu memahami faktor-faktor yang berkaitan dengan mahasiswa yang mengalami dropout, terutama dari sisi akademik dan finansial.
3. Institusi membutuhkan pendekatan berbasis data untuk mengidentifikasi mahasiswa yang berpotensi mengalami dropout.
4. Institusi membutuhkan media visualisasi untuk memonitor performa mahasiswa dan mendukung pengambilan keputusan.

### Cakupan Proyek

Proyek ini mencakup beberapa tahapan dalam proses data science, yaitu:

1. **Data Understanding**
   - Memahami struktur dan karakteristik dataset mahasiswa.
   - Mengidentifikasi tipe data dan distribusi setiap fitur.
   - Menganalisis distribusi target berdasarkan status mahasiswa.

2. **Data Preparation**
   - Memeriksa missing values dan data duplikat.
   - Melakukan pemeriksaan outlier pada fitur numerikal.
   - Mengelompokkan fitur kategorikal dan numerikal.
   - Melakukan encoding menggunakan OneHotEncoder pada fitur kategorikal.
   - Melakukan scaling menggunakan StandardScaler pada fitur numerikal.
   - Mengubah target menjadi klasifikasi biner dengan menggabungkan kategori `Graduate` dan `Enrolled` menjadi `Not Dropout`.
   - Membagi dataset menjadi data training dan testing.
   - Melakukan undersampling pada data training untuk menangani ketidakseimbangan kelas.

3. **Exploratory Data Analysis (EDA)**
   - Menganalisis karakteristik mahasiswa berdasarkan fitur demografis dan akademik.
   - Mengeksplorasi hubungan antara fitur akademik dan status mahasiswa.
   - Menganalisis faktor-faktor yang berkaitan dengan dropout.

4. **Model Development**
   - Mengembangkan tiga algoritma Machine Learning, yaitu Decision Tree, Random Forest, dan Logistic Regression.
   - Melakukan hyperparameter tuning menggunakan GridSearchCV.
   - Menggunakan 5-fold cross-validation untuk mencari parameter terbaik.
   - Mengevaluasi model menggunakan data testing yang tidak mengalami undersampling.
   - Membandingkan performa model menggunakan Accuracy, Precision, Recall, dan F1-score.
   - Memilih model terbaik untuk digunakan dalam prototype Machine Learning.

5. **Business Dashboard**
   - Membuat dashboard interaktif menggunakan Metabase.
   - Menampilkan informasi distribusi status mahasiswa.
   - Memvisualisasikan faktor finansial dan performa akademik mahasiswa.

6. **Machine Learning Deployment**
   - Mengembangkan prototype prediksi status mahasiswa menggunakan Streamlit.
   - Mengintegrasikan model Random Forest yang telah dilatih ke dalam aplikasi.
   - Melakukan deployment menggunakan Streamlit Community Cloud.

### Persiapan

**Sumber Data:**

Dataset yang digunakan dalam proyek ini disediakan oleh Dicoding melalui repository berikut:

https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance

Dataset terdiri dari 4.424 data mahasiswa dengan 36 fitur prediktor dan satu fitur target, yaitu `Status`.

Target awal memiliki tiga kategori:

- `Dropout`: Mahasiswa yang tidak menyelesaikan pendidikannya.
- `Graduate`: Mahasiswa yang telah menyelesaikan pendidikannya.
- `Enrolled`: Mahasiswa yang masih terdaftar atau sedang menempuh pendidikan.

Dalam proyek ini, kategori `Graduate` dan `Enrolled` digabungkan menjadi `Not Dropout`, sehingga target prediksi menjadi klasifikasi biner dengan dua kategori, yaitu `Dropout` dan `Not Dropout`.

**Setup Environment:**

Proyek ini dikembangkan menggunakan Python dan Conda untuk mengelola environment.

#### 1. Ekstrak File Proyek

1. Unduh file ZIP proyek.
2. Ekstrak file ZIP ke direktori yang diinginkan.
3. Buka terminal (Command Prompt atau PowerShell) pada folder hasil ekstraksi.

#### 2. Membuat Conda Environment

Buat environment Conda:

```bash
conda create --name student-dropout python=3.9 -y
```

Aktifkan environment:

```bash
conda activate student-dropout
```

#### 3. Install Dependencies

Pastikan terminal berada di folder proyek yang memiliki file `requirements.txt`, kemudian jalankan:

```bash
pip install -r requirements.txt
```

#### 4. Menjalankan Notebook

Jalankan Jupyter Notebook:

```bash
jupyter notebook
```

Kemudian buka notebook analisis dan pemodelan yang tersedia di folder proyek.

## Business Dashboard

Dashboard dibuat menggunakan Metabase dan diberi nama **Student Dropout Analysis**. Dashboard ini bertujuan membantu Jaya Jaya Institut memahami kondisi mahasiswa dan memonitor performa akademik melalui visualisasi data.

Dashboard terdiri dari tiga bagian utama:

### 1. Overview

Menampilkan ringkasan kondisi mahasiswa berdasarkan status akademiknya, meliputi:

- Total Students: 4.424 mahasiswa.
- Total Graduate: 2.209 mahasiswa.
- Total Dropout: 1.421 mahasiswa.
- Student Drop Rate: 32,12%.

### 2. Financial Factors

Menampilkan visualisasi dropout rate berdasarkan beberapa faktor finansial dan karakteristik mahasiswa, yaitu:

- Dropout Rate by Course.
- Dropout Rate by Tuition Status.
- Dropout Rate by Debtor Status.
- Dropout Rate by Scholarship Status.

Bagian ini membantu institusi memahami perbedaan tingkat dropout berdasarkan program studi, status pembayaran biaya pendidikan, status utang, dan kepemilikan beasiswa.

### 3. Academic Performance

Menampilkan perbandingan performa akademik mahasiswa berdasarkan statusnya, meliputi:

- Average Grade by Status - 1st Semester.
- Average Grade by Status - 2nd Semester.
- Average Approved Courses by Status - 1st Semester.
- Average Approved Courses by Status - 2nd Semester.

Visualisasi ini membantu institusi memahami perbedaan rata-rata nilai dan jumlah mata kuliah yang berhasil diselesaikan oleh mahasiswa berstatus Graduate, Enrolled, dan Dropout.

### Menjalankan Business Dashboard

Dashboard dibuat menggunakan Metabase dan dijalankan melalui Docker.

**Persiapan:**

- Install Docker Desktop.
- Pastikan Docker Desktop sedang berjalan.
- Pastikan file `metabase.db.mv.db` tersedia di dalam folder proyek.

**Langkah menjalankan Metabase:**

1. Buka PowerShell pada direktori utama proyek.
2. Buat folder untuk database Metabase:

   ```powershell
   New-Item -ItemType Directory -Force .\metabase.db
   ```

3. Salin database Metabase:

   ```powershell
   Copy-Item .\metabase.db.mv.db .\metabase.db\metabase.db.mv.db
   ```

4. Jalankan Metabase menggunakan Docker:

   ```powershell
   docker run -d --name metabase -p 3000:3000 -v "${PWD}\metabase.db:/metabase.db" metabase/metabase:v0.65.9.1
   ```

5. Tunggu hingga Metabase selesai melakukan proses startup.
6. Buka dashboard melalui browser:

   ```text
   http://localhost:3000
   ```

7. Login menggunakan informasi akun reviewer berikut:
   - Email: root123@gmail.com
   - Password: root123

**Catatan:** Dashboard menggunakan koneksi PostgreSQL Supabase. Pastikan database Supabase masih aktif dan dapat diakses agar seluruh visualisasi dapat ditampilkan.

## Menjalankan Sistem Machine Learning

Prototype Machine Learning dikembangkan menggunakan Streamlit dengan algoritma Random Forest. Model ini dipilih berdasarkan hasil evaluasi karena memperoleh Recall tertinggi pada kelas `Dropout` dibandingkan Decision Tree dan Logistic Regression.

Aplikasi menyediakan form input yang memungkinkan pengguna memasukkan informasi mahasiswa berdasarkan 36 fitur yang digunakan selama proses training. Selanjutnya, model akan memproses input tersebut dan menghasilkan prediksi status mahasiswa.

Hasil prediksi terdiri dari dua kategori:

- **Dropout:** Mahasiswa diprediksi termasuk dalam kategori dropout.
- **Not Dropout:** Mahasiswa diprediksi termasuk dalam kategori tidak dropout.

Aplikasi juga menampilkan skor probabilitas model untuk kelas `Dropout` sebagai informasi tambahan.

### Menjalankan Prototype secara Lokal

1. Pastikan Conda environment telah aktif:

   ```bash
   conda activate student-dropout
   ```

2. Pastikan file model Random Forest tersedia di dalam folder `model/`.

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi Streamlit:

   ```bash
   streamlit run app.py
   ```

5. Buka alamat lokal yang ditampilkan oleh Streamlit melalui browser.

## Conclusion

Berdasarkan proses analisis data dan pengembangan Machine Learning yang telah dilakukan, proyek ini menghasilkan dua solusi untuk membantu Jaya Jaya Institut dalam memahami kondisi mahasiswa dan mengidentifikasi mahasiswa yang berpotensi mengalami dropout.

Melalui Exploratory Data Analysis, diperoleh gambaran mengenai karakteristik mahasiswa serta hubungan antara berbagai fitur demografis, finansial, dan akademik dengan status mahasiswa. Hasil analisis tersebut kemudian divisualisasikan melalui dashboard Metabase agar lebih mudah dipahami dan dimanfaatkan oleh pihak institusi.

Pada tahap pengembangan Machine Learning, dilakukan pengujian terhadap tiga algoritma, yaitu Decision Tree, Random Forest, dan Logistic Regression. Hasil evaluasi pada data testing adalah sebagai berikut:

| Model               | Accuracy | Recall Dropout | F1-score Dropout |
| ------------------- | -------: | -------------: | ---------------: |
| Decision Tree       |      85% |            78% |              77% |
| Random Forest       |      87% |            82% |              80% |
| Logistic Regression |      87% |            81% |              80% |

Berdasarkan hasil tersebut, Random Forest dipilih sebagai model final karena memperoleh Recall tertinggi pada kelas `Dropout`, yaitu sebesar 82%, dengan Accuracy sebesar 87%.

Hasil tersebut menunjukkan bahwa model mampu mengidentifikasi sebagian besar mahasiswa yang benar-benar mengalami dropout pada data testing. Meskipun demikian, masih terdapat mahasiswa yang tidak berhasil diidentifikasi oleh model sehingga hasil prediksi tidak dapat dijadikan satu-satunya dasar dalam pengambilan keputusan.

Prototype menggunakan Streamlit dikembangkan untuk mempermudah penggunaan model dalam melakukan prediksi berdasarkan informasi mahasiswa yang dimasukkan melalui form.

Dengan adanya dashboard dan prototype Machine Learning, Jaya Jaya Institut diharapkan dapat memanfaatkan data sebagai dasar untuk memahami kondisi mahasiswa, memonitor performa akademik, dan menentukan strategi pendampingan yang lebih tepat.

Perlu diperhatikan bahwa model menggunakan fitur akademik semester pertama dan kedua. Oleh karena itu, model lebih tepat digunakan untuk mengidentifikasi potensi dropout berdasarkan informasi akademik yang tersedia hingga semester kedua, bukan untuk melakukan prediksi sejak mahasiswa pertama kali mendaftar.

### Rekomendasi Action Items

Berdasarkan hasil analisis dan pengembangan yang telah dilakukan, berikut beberapa rekomendasi yang dapat diterapkan oleh Jaya Jaya Institut:

- **Melakukan pemantauan performa akademik secara berkala.** Institut perlu memonitor perkembangan nilai, jumlah mata kuliah yang berhasil diselesaikan, dan tingkat keberhasilan mahasiswa pada setiap semester untuk mengidentifikasi penurunan performa akademik.

- **Memberikan pendampingan kepada mahasiswa yang berpotensi mengalami dropout.** Mahasiswa yang teridentifikasi memiliki potensi dropout dapat diberikan bimbingan akademik, konseling, atau pendampingan khusus sesuai dengan permasalahan yang dihadapi.

- **Memperhatikan kondisi finansial mahasiswa.** Institut perlu memberikan perhatian kepada mahasiswa yang mengalami kendala pembayaran biaya pendidikan serta menyediakan informasi mengenai bantuan finansial atau program beasiswa.

- **Melakukan evaluasi terhadap proses pembelajaran.** Pihak akademik dapat memanfaatkan hasil analisis performa mahasiswa untuk mengevaluasi mata kuliah dan proses pembelajaran yang membutuhkan perhatian lebih.

- **Memanfaatkan dashboard sebagai alat monitoring.** Dashboard dapat digunakan secara berkala untuk memahami kondisi mahasiswa, mengamati perubahan performa akademik, dan mendukung pengambilan keputusan berbasis data.

- **Menggunakan model Machine Learning sebagai sistem pendukung keputusan.** Hasil prediksi dapat dimanfaatkan untuk membantu mengidentifikasi mahasiswa yang membutuhkan perhatian lebih awal. Namun, hasil prediksi tetap perlu dikombinasikan dengan evaluasi langsung dari pihak akademik agar tindakan pendampingan sesuai dengan kondisi mahasiswa.
