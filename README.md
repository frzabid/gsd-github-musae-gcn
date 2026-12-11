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

Notebook dijalankan di Google Colab (GPU) dengan Polars, NetworkX, PyTorch, dan PyTorch Geometric.

## Model

- Pra-proses: Linear 4.005 → 128, ReLU, Dropout 0,5
- GCN: dua GCNConv (128 → 64, 64 → 64) dengan residual dari lapisan pertama
- Baseline MLP: struktur sama, GCNConv diganti Linear dan tanpa `edge_index`
- Post-proses: Dropout, Linear 64 → 2
- Pelatihan: Adam (lr 0,01, weight decay 5×10⁻⁴), weighted cross-entropy, early stopping Macro F1 validasi (patience 30), split stratified 60/20/20, seed 0–4

## Hasil sementara (data uji, rata-rata ± simpangan baku 5 seed)

| Metrik | MLP | GCN |
|---|---|---|
| Macro F1 | 0,8068 ± 0,0072 | 0,8229 ± 0,0053 |
| Accuracy | 0,8532 ± 0,0036 | 0,8637 ± 0,0044 |
| ROC-AUC | 0,8917 ± 0,0064 | 0,9094 ± 0,0036 |

Graph gain Macro F1: **+0,016**. GCN lebih tinggi dari MLP di kelima seed.
