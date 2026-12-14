# gsd-github-musae-gcn

Proyek Graf Sains Data, S1 Sains Data FMIPA Universitas Negeri Surabaya (kelas 2023-A).

**Implementasi Graph Convolutional Network untuk Klasifikasi Peran Developer GitHub (Web vs Machine Learning)** pada jaringan sosial GitHub MUSAE.

## Anggota

| Peran | Nama | NIM |
|---|---|---|
| Ketua | Muhammad Fariz Abid Ramadhana | 23031554030 |
| Anggota | Muchammad Sandy Kurniawan | 23031554213 |
| Anggota | Metha Nailis Sa'adah | 23031554159 |
| Anggota | Sinta Usaila Farachin | 23031554160 |

## Pertanyaan penelitian

Seberapa besar peningkatan Macro F1 dalam klasifikasi peran developer GitHub ketika struktur jaringan mutual follower dimanfaatkan melalui GCN, dibandingkan baseline MLP yang hanya memakai fitur individu?

## Dataset

GitHub Social Network (MUSAE), Rozemberczki dkk. (2021), tersedia di [SNAP Stanford](https://snap.stanford.edu/data/github-social.html) dan [Kaggle](https://www.kaggle.com/datasets/rozemberczki/musae-github-social-network). Berkas data tidak disimpan di repositori ini; unduh lalu letakkan `musae_git_edges.csv`, `musae_git_target.csv`, dan `musae_git_features.csv` di Google Drive (`MyDrive/Musae/`).

- 37.700 simpul developer, 289.003 busur mutual follower (tidak berarah)
- 4.005 fitur biner per simpul
- Label: Web (27.961) dan ML (9.739), rasio 2,87 : 1

## Isi repositori

| Berkas | Isi |
|---|---|
| `notebooks/01_analisis_dataset_awal.ipynb` | Statistik awal dataset (sparsity, kelas, derajat, homophily) |
| `notebooks/02_ena_dan_training_gcn_mlp.ipynb` | ENA lengkap (termasuk Louvain), konstruksi tensor PyG, training MLP vs GCN untuk 5 seed, evaluasi |
| `figures/` | Grafik hasil ENA dan evaluasi model |

Notebook dijalankan di Google Colab (GPU) dengan Polars, NetworkX, PyTorch, dan PyTorch Geometric. Daftar library ada di `requirements.txt`.

## Cara menjalankan

1. Unduh dataset dari [Kaggle](https://www.kaggle.com/datasets/rozemberczki/musae-github-social-network) atau [SNAP](https://snap.stanford.edu/data/github-social.html), lalu simpan ketiga berkas CSV di Google Drive pada folder `MyDrive/Musae/`.
2. Buka notebook di Google Colab dan aktifkan GPU (Runtime → Change runtime type → GPU).
3. Instal library: `pip install torch_geometric polars` (PyTorch, NetworkX, scikit-learn, dan Matplotlib sudah tersedia di Colab).
4. Jalankan `01_analisis_dataset_awal.ipynb` untuk statistik awal, lalu `02_ena_dan_training_gcn_mlp.ipynb` untuk ENA, pelatihan, dan evaluasi. Notebook 02 akan meminta izin mount Google Drive.
5. Jika menjalankan di luar Colab, hapus sel `google.colab` dan ubah path `/content/drive/MyDrive/Musae/` ke lokasi data Anda.

Hasil dapat sedikit berbeda antar-run karena operasi GPU pada PyTorch Geometric tidak sepenuhnya deterministik.

## Model

- Pra-proses: Linear 4.005 → 128, ReLU, Dropout 0,5
- GCN: dua GCNConv (128 → 64, 64 → 64) dengan residual dari lapisan pertama
- Baseline MLP: struktur sama, GCNConv diganti Linear dan tanpa `edge_index`
- Post-proses: Dropout, Linear 64 → 2
- Pelatihan: Adam (lr 0,01, weight decay 5×10⁻⁴), weighted cross-entropy, early stopping Macro F1 validasi (patience 30), split stratified 60/20/20, seed 0–4

## Hasil akhir (data uji, rata-rata ± simpangan baku 5 seed)

| Metrik | MLP | GCN |
|---|---|---|
| Macro F1 | 0,8068 ± 0,0072 | 0,8229 ± 0,0053 |
| Accuracy | 0,8532 ± 0,0036 | 0,8637 ± 0,0044 |
| Macro Precision | 0,8098 ± 0,0047 | 0,8220 ± 0,0072 |
| Macro Recall | 0,8045 ± 0,0125 | 0,8245 ± 0,0093 |
| ROC-AUC | 0,8917 ± 0,0064 | 0,9094 ± 0,0036 |
| F1 kelas ML | 0,7121 ± 0,0133 | 0,7380 ± 0,0089 |
| Recall kelas ML | 0,7038 ± 0,0341 | 0,7434 ± 0,0283 |

Graph gain Macro F1: **+0,016 ± 0,008**. GCN lebih tinggi dari MLP di kelima seed, dengan peningkatan terbesar pada kelas minoritas ML (recall +0,040) tanpa penurunan pada kelas Web.
