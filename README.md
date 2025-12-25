# UAP_IdaKhoiriyah-163
# 🌿 Klasifikasi Citra Daun Dikotil dan Monokotil menggunakan Deep Learning

<p align="center">
  <img src="assets/cover.jpg" width="420">
</p>

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)
![Status](https://img.shields.io/badge/Status-Completed-success.svg)

---

## 📑 Daftar Isi
- [Deskripsi Proyek](#deskripsi-proyek)
- [Dataset](#dataset)
- [Tahapan Preprocessing](#tahapan-preprocessing)
- [Arsitektur Model](#arsitektur-model)
- [Hasil Evaluasi dan Perbandingan Model](#hasil-evaluasi-dan-perbandingan-model)
- [Visualisasi Performa Model](#visualisasi-performa-model)
- [Confusion Matrix](#confusion-matrix)
- [Implementasi Dashboard Streamlit](#implementasi-dashboard-streamlit)
- [Panduan Menjalankan Sistem](#panduan-menjalankan-sistem)

---

## Deskripsi Proyek
Proyek ini bertujuan untuk melakukan **klasifikasi citra daun tanaman** ke dalam dua kategori utama, yaitu **dikotil** dan **monokotil**, menggunakan pendekatan **Deep Learning berbasis Convolutional Neural Network (CNN)**.

Penelitian ini membandingkan performa tiga model yang berbeda, terdiri dari satu model **CNN yang dibangun dari awal (non-pretrained)** dan dua model **transfer learning (pretrained)**, yaitu **ResNet50** dan **MobileNetV2**. Seluruh model dilatih dan dievaluasi menggunakan dataset yang sama sehingga hasil perbandingan dapat dianalisis secara objektif.

Sebagai bentuk implementasi sistem, model yang telah dilatih diintegrasikan ke dalam **dashboard interaktif berbasis Streamlit**. Dashboard ini memungkinkan pengguna untuk mengunggah citra daun dan memperoleh hasil klasifikasi secara **real-time** beserta tingkat keyakinan (confidence score) dari model yang dipilih.

---

## Dataset
Dataset yang digunakan berupa **citra daun tanaman** dengan dua kelas:

- **Dikotil**
- **Monokotil**

📌 **Format Citra**: JPG / PNG  
📌 **Jumlah Kelas**: 2  
📌 **Pembagian Data**:
- Training
- Validation
- Testing  

Dataset dibagi menggunakan rasio **80% data latih**, **10% data validasi**, dan **10% data uji**.

> ⚠️ Dataset tidak disertakan dalam repository karena keterbatasan ukuran penyimpanan GitHub.

---

## Tahapan Preprocessing
Tahapan preprocessing data citra meliputi:
- **Resize citra** ke ukuran 224×224 piksel
- **Normalisasi nilai piksel**
- Penyesuaian preprocessing sesuai dengan kebutuhan arsitektur model

Untuk **CNN Base**, digunakan normalisasi sederhana dengan rescaling 1/255.  
Sementara itu, pada model **ResNet50** dan **MobileNetV2**, preprocessing disesuaikan dengan karakteristik bobot pretrained dari dataset ImageNet agar performa model optimal.

---

## Arsitektur Model

### 1️⃣ CNN Base (Non-Pretrained)
- Model CNN yang dibangun dari awal tanpa bobot pretrained
- Terdiri dari beberapa lapisan convolution, pooling, dan fully connected
- Digunakan sebagai **baseline model**
- Memiliki kompleksitas lebih rendah namun performa terbatas dibandingkan model pretrained

---

### 2️⃣ ResNet50 (Transfer Learning)
- Menggunakan arsitektur **ResNet50** dengan bobot pretrained dari **ImageNet**
- Backbone model di-freeze, dan hanya classifier layer yang dilatih
- Memiliki kemampuan representasi fitur yang kuat
- Cocok untuk dataset citra dengan kompleksitas tinggi

---

### 3️⃣ MobileNetV2 (Transfer Learning)
- Menggunakan arsitektur **MobileNetV2** yang ringan dan efisien
- Dirancang untuk kecepatan inferensi yang tinggi
- Cocok untuk aplikasi real-time
- Menawarkan keseimbangan antara akurasi dan efisiensi komputasi

---

## Hasil Evaluasi dan Perbandingan Model

### 📊 Ringkasan Performa Model

| Model | Accuracy | Analisis Singkat |
|------|----------|----------------|
| CNN Base | Tinggi | Model baseline dengan performa baik namun cenderung overfitting |
| ResNet50 | Sangat Tinggi | Transfer learning meningkatkan akurasi dan stabilitas model |
| MobileNetV2 | Sangat Tinggi | Model efisien dengan performa mendekati ResNet50 |

📌 **Analisis**  
Hasil evaluasi menunjukkan bahwa model pretrained memberikan performa yang lebih baik dibandingkan CNN yang dilatih dari awal. Transfer learning memungkinkan model memanfaatkan pengetahuan awal dari dataset ImageNet sehingga meningkatkan kemampuan generalisasi model pada data uji.

---

## 📈 Visualisasi Performa Model

### CNN Base
<p align="center">
  <img src="reports/cnn_base_acc.png" width="600">
</p>

### ResNet50
<p align="center">
  <img src="reports/resnet50_acc.png" width="600">
</p>

### MobileNetV2
<p align="center">
  <img src="reports/mobilenetv2_acc.png" width="600">
</p>

---

## 📊 Confusion Matrix

### CNN Base
<p align="center">
  <img src="reports/cnn_base_cm.png" width="500">
</p>

### ResNet50
<p align="center">
  <img src="reports/resnet50_cm.png" width="500">
</p>

### MobileNetV2
<p align="center">
  <img src="reports/mobilenetv2_cm.png" width="500">
</p>

---

## Implementasi Dashboard Streamlit
Sistem dikembangkan dalam bentuk **dashboard interaktif menggunakan Streamlit** sebagai media untuk mendemonstrasikan hasil klasifikasi citra daun. Dashboard ini mengintegrasikan model deep learning yang telah dilatih ke dalam antarmuka web yang sederhana dan mudah digunakan.

### Fitur Utama
- Upload citra daun (JPG / PNG)
- Pemilihan model klasifikasi (CNN Base, ResNet50, MobileNetV2)
- Menampilkan hasil prediksi kelas
- Menampilkan confidence score
- Antarmuka ringan dan interaktif

### Alur Kerja Sistem
1. Pengguna mengunggah citra daun
2. Sistem melakukan preprocessing citra
3. Citra diproses oleh model yang dipilih
4. Model menghasilkan prediksi kelas dan confidence
5. Hasil ditampilkan secara langsung pada dashboard

---

## Panduan Menjalankan Sistem

```bash
pdm install
pdm run streamlit run app.py

"# UAP_ML-Dikotil-Monokotil--classification" 
