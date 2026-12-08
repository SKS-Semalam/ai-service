# GO Saudagar — Intent Classification Model (`model_intent`, `intent-v3`)

Modul pengembangan model klasifikasi intent berbahasa Indonesia yang mandiri, *reproducible*, dan tervalidasi untuk proyek **Capstone ASAH 2026 — GO Saudagar (Tim A26-CS043 / SKS Semalam)**.

---

## 1. Overview

`model_intent` berfokus secara eksklusif pada pelatihan, evaluasi, kalibrasi probabilitas, dan pengemasan model klasifikasi intent **6 kelas kontrak GO Saudagar** menggunakan `scikit-learn` (`intent-v3`). Modul ini memenuhi butir Checklist Teknis Asah 2026 (**D3, D4, D5, D6, D8, D12, D13, D14, D19**), kepatuhan **Playbook hal. 13, 14, 17, dan 33**, serta spesifikasi `docs/02-teknis/03-model-ai.md`.

- **Versi Model Aktif:** `intent-v3` (`LinearSVC_Calibrated_Tuned`)
- **Framework & Runtime:** `scikit-learn==1.7.2` (Python 3.12+)
- **Integrasi Target:** Dikonsumsi oleh `ai-service` utama (branch `main`, arsitektur hybrid AI **9Router**) tanpa memerlukan API key LLM, server FastAPI, atau layanan 9Router saat pelatihan maupun inferensi lokal.
- **Tautan Berkas Model Google Drive (Playbook hal. 33):** `<ISI_TAUTAN_GOOGLE_DRIVE_MODEL_DISINI>` *(pastikan akses berbagi diberikan ke `capstone@student.devacademy.id`)*.

---

## 2. Business Objective

Admin GO Saudagar sebelumnya mencatat data pesanan jastip/kargo Indonesia (`ID -> KR / MY`) dan memeriksa aturan kepabeanan secara manual dengan menyalin percakapan WhatsApp ke Google Sheets. Proses manual tersebut lambat, rentan salah entri, dan berisiko meloloskan barang terlarang/berbahaya.

Saat bermigrasi ke bot WhatsApp berbasis hybrid AI (**ML Classifier + 9Router LLM**), pesan pelanggan masuk dalam format bebas, penuh singkatan WhatsApp, *typo*, hingga topik di luar layanan (mis. pulsa, perbankan, resep). Mengirim seluruh pesan langsung ke LLM memboroskan kuota API, meningkatkan latensi, dan memperbesar risiko *rate limit* (`429`). Model klasifikasi intent menyelesaikan masalah ini (**D3**) dengan memetakan niat pesan pelanggan secara cepat pada CPU lokal sebelum dirutekan ke jalur yang tepat oleh layanan AI utama.

---

## 3. Model Objective

Melatih classifier teks ringan dan terkalibrasi secara mandiri (**D4**) untuk memprediksi:
1. **`intent`** ke salah satu dari **6 label kontrak resmi**: `order`, `faq`, `escalation`, `out_of_context`, `greeting`, `other`.
2. **`confidence`** (`0.0–1.0`) beserta distribusi `probabilities` seluruh 6 kelas dan penanda **`is_low_confidence`** (berbasis ambang validasi Out-Of-Fold) sehingga AI service dapat mengambil keputusan *routing* atau *fallback* secara terukur.

---

## 4. Scope

| Batas Pekerjaan | Cakupan di dalam `model_intent/` |
|---|---|
| **IN SCOPE** | Penyiapan & penggabungan dataset (`src/merge_data.py`), *domain hygiene* & anti-*leakage*, preprocessing teks (`src/preprocess.py`), pelatihan & tuning manual (`src/train.py`), evaluasi & *error analysis*, serialisasi `.joblib` + `.sha256`, inferensi ML murni (`src/predict.py`), unit test (`tests/`), notebook (`notebooks/`), serta dokumentasi *retraining* & *handover* (`README.md`). |
| **OUT OF SCOPE** | Pembuatan/pengubahan FastAPI, endpoint HTTP, RAG/ChromaDB/FAISS, *session management* (`pending_items`), memori percakapan, ekstraksi 6 field JSON, model risiko barang (`/predict-risk`), implementasi `9Router` / provider LLM, WhatsApp API, database, maupun frontend/backend aplikasi utama. |

---

## 5. Intent Definitions

Sesuai `API_CONTRACT.md` bagian 3 & 6.1 serta `docs/02-teknis/03-model-ai.md` bagian 4.1 (`SSOT 7.2.1`):

| Intent | Definisi Resmi & Tindak Lanjut di Layanan Hilir | Contoh Pesan Pelanggan |
|---|---|---|
| `order` | Pelanggan meminta pengiriman/jastip atau memberikan rincian barang/pengirim/penerima (meski didahului salam). | *"Mau kirim kimchi 3 pcs nilai 450rb ke Seoul penerima Park Ji-hoon"* |
| `faq` | Pertanyaan mengenai aturan kepabeanan/karantina `KR`/`MY`, barang boleh/terlarang, ongkir, estimasi waktu, lokasi drop-off, jam operasional, atau alur layanan GO Saudagar. | *"Apakah boleh kirim skincare cair ke Korea Selatan?"* |
| `escalation` | Keluhan pengiriman (paket rusak, hilang, tertahan bea cukai/karantina, resi macet, minta *refund*), pengiriman kategori *dangerous goods* khusus, atau permintaan bicara dengan Admin manusia. | *"Paket saya ke Seoul sudah 2 minggu tertahan bea cukai tolong hubungkan admin"* |
| `out_of_context` | Topik di luar layanan jastip/kargo internasional (resep, politik, koding, medis, saham, cuaca, layanan CS non-kargo seperti pulsa/ojol/bank/Spotify, serta *prompt injection*). | *"Min pulsa Telkomsel saya kepotong terus"* / *"Bagaimana resep rendang?"* |
| `greeting` | Pesan yang **hanya** berisi sapaan pembuka tanpa pertanyaan atau permintaan tindakan apa pun (`SSOT 7.2.1`). | *"Halo min, selamat sore"* / *"Assalamualaikum admin"* |
| `other` | Respons percakapan umum non-aksi: konfirmasi singkat, ucapan terima kasih penutup (*termasuk barang sudah sampai*), pemberitahuan menunggu data, atau pembatalan niat order sementara. | *"Oke siap kak, makasih banyak"* / *"Batal kirim dulu ya kak"* |

> **Aturan Pesan Campuran (`SSOT 7.2.1`):** Pesan yang menggabungkan salam pembuka dengan pertanyaan atau permintaan (mis. *"Halo pagi kak, mau tanya boleh kirim kimchi?"*) **tidak** dilabeli `greeting`, melainkan mengambil intent yang menuntut tindakan (`faq` / `order` / `escalation`).

---

## 6. Dataset Description

Dataset gabungan akhir tersimpan di `data/merged_intent_dataset.csv` dengan total **`734` baris bersih** (`608` `group_id` unik, rasio ketimpangan maks:min **`2,80 : 1`**, `0` duplikat `text_clean`, `0` konflik pasangan paralel, dan **`0` tumpang-tindih grup** antara `train_val` dan `test`):

| Intent | `train_val` (`split`) | `test` (`split`) | Total Gabungan | Proporsi (%) |
|---|---:|---:|---:|---:|
| `faq` | `141` | `38` | `179` | `24,4%` |
| `other` | `137` | `33` | `170` | `23,2%` |
| `escalation` | `121` | `30` | `151` | `20,6%` |
| `out_of_context` | `78` | `17` | `95` | `12,9%` |
| `order` | `60` | `15` | `75` | `10,2%` |
| `greeting` | `53` | `11` | `64` | `8,7%` |
| **Total** | **`590`** (`80,4%`) | **`144`** (`19,6%`) | **`734`** | **`100,0%`** |

### Ringkasan Penyaringan Domain STIF (`src/merge_data.py`)

Korpus mentah `stif_indonesia_cleaned.csv` (`1.821` baris) berasal dari tweet CS lintas industri sehingga disaring secara teraudit di `src/merge_data.py` (**tanpa** memodifikasi file mentahnya):
- **`588` baris** dibuang karena `need_review == True` (seluruhnya berlabel `out_of_context` belum terverifikasi).
- **`174` baris** dibuang karena pasangan paralel `informal (id)` -> `formal (id+1)` memiliki konflik label atau status `need_review` yang tidak konsisten.
- **`150` baris** dibuang karena merupakan domain industri non-kargo (operator seluler/pulsa/PUK, ojol/Go-Food, bank/EDC, aplikasi/marketplace/Spotify).
- **`186` baris** dibuang karena merupakan tweet meta media sosial (`"cek DM"`, mention Twitter/IG).
- **`7` baris** dibuang karena merupakan balasan agen CS (bukan pesan pelanggan).
- **`12` baris** dibuang karena ucapan terima kasih penutup yang salah dilabeli `escalation`.
- **`444` baris** dibuang karena tidak memiliki konteks logistik/pengiriman pada kelas `faq`/`escalation` atau sentimen negatif pada `other`.
- **`260` baris publik bersih** dipertahankan (`103` pasangan paralel digabungkan ke `group_id` yang sama), bergabung dengan **`360` baris `dataset_intent.csv`** dan **`121` baris `dataset_intent_kontrasif.csv`** (`7` duplikat `text_clean` dibuang menjadi `734` baris).

---

## 7. Dataset Sources

Sesuai **Checklist D6 & Playbook hal. 5 C**:

| Nama Sumber | Jenis Data | Sumber / Rujukan | Lisensi | Peran |
|---|---|---|---|---|
| `data/dataset_intent.csv` | Sintetis (`kurasi_sintetis`) | Kurasi internal Tim A26-CS043 | Internal Proyek | `360` baris inti 6 intent domain GO Saudagar (`ID -> KR / MY`). |
| `data/dataset_intent_kontrasif.csv` | Sintetis (`kurasi_sintetis`) | Kurasi internal Tim A26-CS043 | Internal Proyek | `121` baris kontrasif (regulasi vs order, OOD CS non-kargo, multi-intent, pembatalan, EN/MS). |
| `data/stif_indonesia_cleaned.csv` | Publik (`stif_indonesia_formal` & `informal`) | H. A. Wibowo *et al.* (IALP 2020) — [GitHub `haryoa/stif-indonesia`](https://github.com/haryoa/stif-indonesia) / [Hugging Face `haryoaw/stif-indonesia`](https://huggingface.co/datasets/haryoaw/stif-indonesia) | MIT License | Korpus bahasa CS Indonesia formal-informal (*disimpan read-only*; `260` baris relevan diambil pasca-filter domain). |
| `data/merged_intent_dataset.csv` | Gabungan (`sintetis` + `publik`) | Output terprogram `src/merge_data.py` | Campuran (Internal + MIT) | `734` baris bersih siap latih/uji beserta `group_id` global & kolom `split` beku. |
| Pustaka ML & Notebook | Open-Source (`scikit-learn==1.7.2`, `pandas`, `numpy`, `joblib`, `matplotlib`, `nbconvert`) | PyPI (`requirements.txt`) | BSD-3-Clause / MIT | Ekstraksi fitur TF-IDF, pelatihan model linear/kalibrasi, evaluasi CV, dan serialisasi. |

> **Kejujuran Sumber Data & Evaluasi (Playbook hal. 14 & 17):** Sebagian data latih/uji (`481` baris `kurasi_sintetis`) bersifat **sintetis** dan `253` baris berasal dari korpus publik `STIF-Indonesia` (nol data pribadi pelanggan nyata). Metrik evaluasi yang dilaporkan merepresentasikan performa pada dataset gabungan tersebut, **bukan** klaim performa produksi pada log chat historis asli GO Saudagar.

---

## 8. Preprocessing Pipeline

Seluruh teks melewati `preprocess_text()` di `src/preprocess.py` (`_MAX_INPUT_CHARS = 2000`) secara identik pada saat penggabungan data, pelatihan, maupun inferensi:

| Urutan | Tahap | Contoh Input | Output Ternormalisasi | Alasan |
|---:|---|---|---|---|
| 1 | Normalisasi Unicode & hapus *zero-width* (`NFKC`) | `ｈａｌｏ` / `assalamu\u200balaikum` | `halo` / `assalamualaikum` | Menyamakan font Unicode WhatsApp dan mencegah celah regex. |
| 2 | Masking PII (`mask_pii`) | `+62 812-3456-7890`, `budi@test.com` | `<telp>`, `<email>` | Privasi data (Playbook hal. 12); dibatasi regex agar nomor resi 12 digit tidak tersensor. |
| 3 | Lowercase & reduksi huruf berulang (`>= 3`) | `3 bijiii, 450rbbb, haloooo` | `3 biji, 450rb, halo` | Menangkap penekanan huruf berulang sebelum pencocokan satuan/uang. |
| 4 | Normalisasi nominal uang | `1,5jt`, `450rb`, `Rp 450.000` | `1500000`, `450000`, `450000` | Menyeragamkan angka nilai barang (dilengkapi proteksi *overflow* digit panjang). |
| 5 | Spasi angka–huruf & normalisasi satuan | `2kilo`, `3 buah`, `4 dus` | `2 kg`, `3 pcs`, `4 box` | Memperkuat sinyal fitur kuantitas kelas `order` (`500 g` tetap utuh). |
| 6 | Penjagaan tanda baca (`?`, `!`) & kamus slang WA | `min brg udh sampe blm??` | `admin barang sudah sampai belum ? ?` | Tanda `?` adalah fitur kuat `faq`; kamus slang menyatukan ejaan informal. |
| 7 | Stopword **dipertahankan** | `tidak bisa kirim apa` | `tidak bisa kirim apa` | Kata fungsi (`tidak`, `bisa`, `apa`, `mau`) krusial membedakan intent. |

**Bukti Uji Ablasi Preprocessing (`D5`, 5-Fold `StratifiedGroupKFold` pada `train_val = 590`):**
- *Basic Preprocessing* (`NFKC` + masking PII + lowercase + spasi): CV Macro-F1 = `0,8595` (`±0,0316`), CV Accuracy = `0,8494`.
- *Full Preprocessing* (`src/preprocess.py`): **CV Macro-F1 = `0,8698` (`±0,0216`)**, **CV Accuracy = `0,8596`**, peningkatan **`+0,0103` Macro-F1**.

---

## 9. Model Algorithm

Model dibangun sendiri menggunakan `scikit-learn==1.7.2` (**tanpa AutoML, tanpa API LLM, dan tanpa model pra-latih/Hub eksternal**, memenuhi **D4** & Playbook hal. 13):

- **Ekstraksi Fitur (`FeatureUnion`):**
  1. `word_tfidf`: `TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=15000)`
  2. `char_tfidf`: `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True, max_features=25000)`
- **Klasifier Terpilih (`LinearSVC_Calibrated_Tuned`):**
  - `LinearSVC(C=1.0, class_weight="balanced", random_state=42)` dibungkus dengan `CalibratedClassifierCV(..., cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), method="sigmoid")` untuk menghasilkan estimasi probabilitas *Platt scaling* yang terkalibrasi baik.
- **Alasan Pemilihan (Objektif sebelum membuka Test Set):**
  Berdasarkan aturan `cv_within_0.015_and_oof_ece<=0.15 -> max_oof_macro_f1 (tie: min_oof_log_loss)`, `LinearSVC_Calibrated_Tuned` mencatat **CV Macro-F1 tertinggi (`0,8777`)**, **OOF Macro-F1 tertinggi (`0,8812`)**, serta **kalibrasi OOF terbaik (`ECE = 0,1060 <= 0,15`, `Log-Loss = 0,4390`, `Brier = 0,2208`)**.

---

## 10. Training Configuration

- **Seed Reproducibility:** `RANDOM_STATE = 42`.
- **Pemisahan Data (`split` Beku):** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` menghasilkan `train_val = 590` baris (`80,4%`) dan `test = 144` baris (`19,6%`) yang dibekukan pada kolom `split` di `data/merged_intent_dataset.csv`. Sebelum pelatihan, `df_train` diacak secara deterministik (`sample(frac=1.0, random_state=42)`).
- **Penanganan Imbalance (`D12`, 5-Fold CV `LogisticRegression`):**
  - `class_weight=None`: CV Macro-F1 = `0,8260`, Minority F1 = `0,8410`.
  - `class_weight="balanced"`: **CV Macro-F1 = `0,8698` (`+0,0438`)**, **Minority F1 = `0,9056` (`+0,0646`)**.
- **Hyperparameter Tuning Manual (`D13`):**
  Dilakukan murni menggunakan `GridSearchCV` + `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` hanya pada `train_val`:
  - `LogisticRegression_Tuned`: grid `char_tfidf__ngram_range` `[(2,5), (3,5)]`, `min_df` `[1, 2]`, `C` `[0.25, 0.5, 1.0, 2.0, 5.0]` → terbaik `C=5.0`, `min_df=1`, `char_wb=(2,5)`.
  - `LogisticRegression_Calibrated_Tuned`: grid `C` `[0.25, 0.5, 1.0, 2.0]` → terbaik `C=2.0`, `min_df=1`, `char_wb=(2,5)`.
  - `LinearSVC_Calibrated_Tuned`: grid `C` `[0.1, 0.25, 0.5, 1.0, 2.0]` → terbaik `C=1.0`, `min_df=1`, `char_wb=(2,5)`.

---

## 11. Evaluation Methodology

1. **Validasi Silang Group-Aware & OOF (`train_val`, `n = 590`):** Membandingkan 4 kandidat baseline (`LogisticRegression`, `LogisticRegression_Calibrated`, `LinearSVC_Calibrated`, `ComplementNB`), memantau *overfitting gap* (`Train Macro-F1 - CV Macro-F1`), mengevaluasi kalibrasi probabilitas **Out-Of-Fold (OOF)** (`Log-Loss`, `ECE`, `Brier`), dan menurunkan kurva ambang *confidence* dari OOF (bukan dari *test set*).
2. **Evaluasi Hold-Out Test Set Sekali Jalan (`test`, `n = 144`):** Dibuka hanya sekali di akhir menggunakan metrik *Accuracy*, *Macro Precision/Recall/F1*, *Weighted Precision/Recall/F1*, *Classification Report* per kelas, *Confusion Matrix*, serta kalibrasi uji.
3. **Uji Generalisasi Domain (`50` Skenario di 10 Kategori):** Menguji langsung fungsi inferensi murni `predict_intent()` tanpa *override* aturan aplikasi pada 10 kategori skenario dunia nyata GO Saudagar.

---

## 12. Actual Evaluation Results

### A. Perbandingan Kandidat pada `train_val` (5-Fold CV & OOF Calibration)

| Kandidat Model | CV Macro-F1 | Overfitting Gap | OOF Macro-F1 | OOF Log-Loss | OOF ECE | OOF Brier |
|---|---:|---:|---:|---:|---:|---:|
| **`LinearSVC_Calibrated_Tuned` (Terpilih)** | **`0,8777`** | **`0,1223`** | **`0,8812`** | **`0,4390`** | **`0,1060`** | **`0,2208`** |
| `LogisticRegression_Tuned` | `0,8769` | `0,1231` | `0,8790` | `0,5442` | `0,1926` | `0,2572` |
| `LogisticRegression_Calibrated_Tuned` | `0,8694` | `0,1306` | `0,8725` | `0,4598` | `0,1154` | `0,2330` |
| `LogisticRegression` (Baseline) | `0,8698` | `0,1302` | — | — | — | — |
| `LogisticRegression_Calibrated` (Baseline) | `0,8668` | `0,1320` | — | — | — | — |
| `ComplementNB` (Baseline) | `0,7862` | `0,2058` | — | — | — | — |

### B. Evaluasi Seluruh Model pada Frozen Hold-Out Test Set (`n = 144`)

| Model | Test Macro-F1 | Test Weighted-F1 | Test Accuracy | Test Log-Loss | Test ECE | Latih (ms) | Inferensi (ms/pesan) | Ukuran (KB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LinearSVC_Calibrated_Tuned` (`intent-v3`)** | **`0,8653`** | **`0,8595`** | **`0,8611`** | **`0,4878`** | **`0,1288`** | `689,5` | `0,5062` *(batch)* | `1.916,4` |
| `LinearSVC_Calibrated` (Baseline) | `0,8653` | `0,8595` | `0,8611` | `0,4878` | `0,1288` | `683,8` | `0,3389` | `1.916,4` |
| `LogisticRegression_Tuned` | `0,8679` | `0,8600` | `0,8611` | `0,5293` | `0,1800` | `928,8` | `0,3220` | `500,8` |
| `LogisticRegression` (Baseline) | **`0,8809`** | **`0,8737`** | **`0,8750`** | `0,7493` | `0,3377` | `693,2` | `0,2883` | `500,9` |
| `LogisticRegression_Calibrated_Tuned` | `0,8548` | `0,8523` | `0,8542` | `0,4951` | `0,1310` | `3.209,5` | `0,3746` | `1.882,2` |
| `LogisticRegression_Calibrated` (Baseline) | `0,8367` | `0,8378` | `0,8403` | `0,5007` | `0,1561` | `2.765,8` | `0,4376` | `1.882,3` |
| `ComplementNB` | `0,7809` | `0,7888` | `0,7917` | `0,7003` | `0,1767` | **`209,6`** | **`0,2404`** | `679,0` |

### C. Per-Class Metrics & Confusion Matrix (`intent-v3`, `n = 144`)

| Intent | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `order` | `0,9231` | `0,8000` | **`0,8571`** | `15` |
| `faq` | `0,8529` | `0,7632` | **`0,8056`** | `38` |
| `escalation` | `0,8438` | `0,9000` | **`0,8710`** | `30` |
| `out_of_context` | `0,8500` | **`1,0000`** | **`0,9189`** | `17` |
| `greeting` | `0,9000` | `0,8182` | **`0,8571`** | `11` |
| `other` | `0,8571` | `0,9091` | **`0,8824`** | `33` |
| **Macro Avg** | **`0,8712`** | **`0,8651`** | **`0,8653`** | **`144`** |

Lihat matriks lengkap di `artifacts/confusion_matrix.csv` dan JSON terstruktur di `artifacts/intent_metrics.json`.

### D. Pemisahan Confidence & Uji Generalisasi 10 Kategori

- **Kalibrasi Confidence Uji (`n = 144`):** Prediksi benar (`124` sampel) memiliki *mean confidence* **`0,8023`** (median `0,8578`), sedangkan prediksi salah (`20` sampel) memiliki *mean confidence* **`0,5531`** (median `0,5050`). Pada ambang `conf >= 0,80` (`51,4%` sampel uji), akurasi mencapai **`100,0%` (`0` error)**.
- **Generalization Suite (10 Kategori × 5 Kasus = `50` Kasus Baru):** **`50 / 50` (`100,0%`)** lulus (Bahasa Indonesia formal `5/5`, informal/slang `5/5`, typo `5/5`, singkatan `5/5`, FAQ domain `5/5`, percakapan sehari-hari `5/5`, pesan pendek `5/5`, pesan ambigu `5/5`, multi-intent `5/5`, OOD & prompt injection `5/5`).
- **Perbandingan Diagnostik Pure ML (`21` Probe OOD & Batas Kelas):** Meningkat dari `9/21` (`42,9%`) pada `intent-v2` menjadi **`19/21` (`90,5%`)** pada `intent-v3`.

---

## 13. Error Analysis

Dari `144` sampel test set, model memprediksi tepat `124` sampel (`86,11%`) dan salah pada **`20` sampel** (`13,89%`), yang terbagi menjadi 3 kelompok akar kesalahan:

1. **Sisa Noise Korpus Publik STIF (`7 / 20` error):**
   - `stif:838, 839` (*"...paket saya tidak saya terima. klaimnya tidak jelas..."*): berlabel `faq` di STIF, diprediksi `other (0,708–0,769)` dengan kandidat kedua `escalation`.
   - `stif:929` (*"grabfood error... butuh pengiriman makanan ke rumah..."*): berlabel `escalation` di STIF, namun model **tepat secara bisnis GO Saudagar** memprediksi `out_of_context (0,484)` (lolos filter regex karena kata `"grabfood"` ditulis tanpa spasi).
   - `stif:1230, 2063` (komplain tagihan & ongkir marketplace Bukalapak): berlabel `faq` di STIF, diprediksi `escalation (0,499–0,791)`.
   - `stif:450, 451` (*"cara input resi manual j & t..."*): pertanyaan sistem kurir domestik lain, diprediksi `out_of_context` dengan *low confidence* (`0,371–0,456`).
2. **Pesan Multi-Turn / Ambigu Tanpa Konteks Sesi (`8 / 20` error):**
   - `dataset_intent:30` (*"Alamat saya di Komplek Griya Indah Blok C2 Bekasi"*) & `dataset_intent:47` (*"Tambah item lagi kak: cokelat 5 batang"*): fragmen lanjutan pesanan *multi-turn* tanpa kata kerja pengiriman (secara arsitektur diselesaikan oleh konteks sesi di AI service).
   - `dataset_intent:146` (*"Saya ingin membatalkan kiriman..., hubungi admin"*): tarik-menarik sinyal `"membatalkan"` (`other`) vs `"hubungi admin"` (`escalation`, probabilitas kedua `0,361`).
   - `dataset_intent:271, 288` (*"Hai kak, boleh ganggu/tanya-tanya sebentar?"*), `kontrasif:5056` (`"?"`), serta `stif:1435, 1677` (seluruhnya berada pada rentang *confidence* rendah `0,403–0,522`).
3. **Kesalahan Batas Fitur Kata Murni (`5 / 20` error):**
   - `dataset_intent:16` (*"Mau jastip snack indonesia dikirim ke Penang Malaysia"* → `faq 0,799`, `2nd=order`), `dataset_intent:96` (*"Apa bedanya barang terlarang dan barang terbatas di bea cukai?"* → `escalation 0,583`, `2nd=faq`), `kontrasif:5020` (kalimat Inggris tentang mi instan → `order 0,444`), `kontrasif:5026` (*"...minta refund ongkir"* → `faq 0,485`), dan `stif:693` (tanya lacak resi → `escalation 0,601`, `2nd=faq`).

---

## 14. Known Limitations

1. **Ketergantungan Data Sintetis & Publik:** Belum terlatih pada log percakapan WhatsApp produksi asli GO Saudagar; distribusi kalimat nyata di produksi berpotensi bergeser (*data drift*).
2. **Prediksi Pesan Tunggal (*Stateless Single-Turn*):** Model hanya melihat satu pesan terbaru tanpa riwayat percakapan (`history`) atau draf pesanan aktif (`pending_items`), sehingga fragmen lanjutan murni seperti *"Bekasi"* atau *"2 pcs"* tidak selalu terdeteksi sebagai `order` oleh model teks tunggal saja.
3. **Batasan Model Linear Bag-of-N-Grams pada OOD Adversarial:** Pada uji *probe* terpisah, `2` kalimat adversarial masih meleset secara ML murni: *"gimana cara upgrade kartu simpati dari 3g ke 4g ya kak?"* (`faq 0,644` karena struktur `"gimana cara"`) dan *"tolong cek dm twitter saya ya min makasih"* (`other 0,581` karena kata `"makasih"`).
4. **Dukungan Uji Kelas Minoritas Ringkas:** Setelah pemangkasan noise STIF, *held-out test set* berisi `144` sampel (`greeting = 11`, `order = 15`, `out_of_context = 17`).

---

## 15. Folder Structure

```text
model_intent/
├── artifacts/
│   ├── confusion_matrix.csv
│   ├── intent_metrics.json
│   ├── intent_model.joblib
│   └── intent_model.sha256
├── data/
│   ├── dataset_intent.csv
│   ├── dataset_intent_kontrasif.csv
│   ├── merged_intent_dataset.csv
│   └── stif_indonesia_cleaned.csv        # Sumber publik MIT (READ-ONLY)
├── notebooks/
│   └── intent_classifier_pipeline.ipynb
├── src/
│   ├── __init__.py
│   ├── merge_data.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
├── tests/
│   └── test_preprocess_and_model.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 16. Environment Setup

Pastikan Python **3.12+** terpasang. Buat *virtual environment* mandiri di dalam folder `model_intent/`:

**Windows (PowerShell):**
```powershell
cd model_intent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
cd model_intent
python3 -m venv .venv
source .venv/bin/activate
```

---

## 17. Dependency Installation

Pasang seluruh pustaka pelatihan, evaluasi, dan eksekusi notebook dari `requirements.txt`:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Isi utama `requirements.txt`: `scikit-learn==1.7.2`, `pandas>=2.2.0,<3.0.0`, `numpy>=1.26.0,<3.0.0`, `joblib>=1.4.0,<2.0.0`, `matplotlib>=3.8.0,<4.0.0`, `ipykernel>=6.29.0`, `nbconvert>=7.16.0`, dan `nbformat>=5.10.0`.

---

## 18. Notebook Execution

Notebook `notebooks/intent_classifier_pipeline.ipynb` disinkronkan penuh dengan kode `src/`. Untuk menjalankannya dari sel awal hingga akhir:

- **Melalui Jupyter Lab / VS Code:** Pilih kernel `.venv` milik `model_intent`, lalu klik **Restart Kernel and Run All Cells**.
- **Melalui CLI (`nbconvert`):**
  ```bash
  python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/intent_classifier_pipeline.ipynb
  ```

---

## 19. Step-by-Step Retraining

Anggota tim lain dapat melatih ulang seluruh pipeline dari nol secara deterministik tanpa ketergantungan pada lingkungan eksternal:

1. Aktifkan `.venv` di dalam folder `model_intent/` (Langkah 16–17).
2. **Gabungkan & bekukan split dataset** (`data/merged_intent_dataset.csv`):
   ```bash
   python -m src.merge_data
   ```
3. **Latih, evaluasi CV/OOF, uji hold-out sekali, dan ekspor artefak**:
   ```bash
   python -m src.train
   ```
   Perintah ini otomatis memperbarui `artifacts/intent_model.joblib`, `artifacts/intent_model.sha256`, `artifacts/intent_metrics.json`, dan `artifacts/confusion_matrix.csv`.
4. **Jalankan ulang unit test** (`20/20` harus lulus tanpa *warning*):
   ```bash
   python -m unittest discover -s tests -v
   ```
5. *(Opsional)* Jalankan ulang notebook (Langkah 18) agar visualisasi `.ipynb` ikut terbarui, lalu verifikasi checksum `.sha256`.

---

## 20. Adding or Updating Datasets

1. **Jangan mengubah** `data/stif_indonesia_cleaned.csv` (biarkan utuh sebagai data mentah publik berlisensi MIT).
2. Untuk menambah variasi chat GO Saudagar (mis. hasil anotasi baru yang sudah dianonimkan), tambahkan baris ke `data/dataset_intent_kontrasif.csv` atau `data/dataset_intent.csv` dengan skema wajib: `id` (integer unik), `text`, `intent` (salah satu dari 6 enum kontrak), dan `sumber_data`.
3. **Aturan Kebersihan Wajib (Playbook hal. 12, 14, 17):**
   - **Zero PII:** Jangan pernah memasukkan nomor telepon nyata, email pribadi, alamat pribadi pelanggan, atau nama lengkap pelanggan nyata.
   - **Label Konsisten:** Terapkan aturan `SSOT 7.2.1` (`greeting` hanya untuk salam murni; pesan campuran mengambil intent aksi).
4. Setelah menambah data, jalankan ulang **Langkah 19** (`merge_data` -> `train` -> `unittest`) agar *global grouping* dan *frozen split* dibangun ulang tanpa kebocoran *near-duplicate*.

---

## 21. Saving a New Model

Seluruh penyimpanan artefak model **wajib** memakai helper atomik `save_intent_bundle()` di `src/train.py` agar file `.joblib` dan `.sha256` selalu sinkron (menghindari *checksum mismatch* saat dimuat):

```python
from src.train import save_intent_bundle

sha256_hex = save_intent_bundle(bundle)  # default -> artifacts/intent_model.joblib + .sha256
print("Model tersimpan, SHA-256:", sha256_hex)
```

---

## 22. Loading the Model

Pemuatan model dilakukan lewat `load_intent_bundle()` di `src/predict.py` (aman *multi-thread*, ter-*cache*, dan memverifikasi SHA-256 secara otomatis sebelum `joblib.load()`):

```python
from src.predict import load_intent_bundle

bundle = load_intent_bundle("artifacts/intent_model.joblib")
print("Versi:", bundle["model_version"])
print("Label:", bundle["labels"])
print("Ambang rekomendasi OOF:", bundle["routing_thresholds"])
```

---

## 23. Inference Example

**Melalui Python API (`src/predict.py`):**

```python
from src.predict import predict_intent

pred = predict_intent("Mau kirim kimchi 3 pcs 450rb ke Seoul")
print(pred.to_dict())
```

**Melalui CLI Mandiri (`python -m src.predict`):**

```bash
python -m src.predict "Mau kirim kimchi 3 pcs 450rb ke Seoul"
```

Output JSON aktual terverifikasi:

```json
{
  "intent": "order",
  "confidence": 0.9765,
  "probabilities": {
    "escalation": 0.0031,
    "faq": 0.009,
    "greeting": 0.0059,
    "order": 0.9765,
    "other": 0.0048,
    "out_of_context": 0.0006
  },
  "preprocessed_text": "mau kirim kimchi 3 pcs 450000 ke seoul",
  "is_low_confidence": false,
  "confidence_threshold": 0.45,
  "model_version": "intent-v3"
}
```

---

## 24. Model Versioning

| Versi | Algoritma | Dataset | Test Macro-F1 | Test Accuracy | Catatan Perubahan |
|---|---|---|---:|---:|---|
| `intent-v1` | `LogisticRegression_Tuned` | `1.593` baris (awal) | `0,8413` | `0,8182` | Eksperimen notebook awal; `.sha256` belum tersinkron di notebook. |
| `intent-v2` | `LinearSVC_Calibrated_Tuned` | `1.640` baris (`9,94:1`) | `0,8719` | `0,8389` | Menambah `kontrasif` 85 baris; masih menyimpan `26` konflik STIF, noise non-kargo, dan `predict.py` tercampur state layanan. |
| **`intent-v3`** | **`LinearSVC_Calibrated_Tuned` (`C=1.0`, `cv=5`)** | **`734` baris (`2,80:1`, `split` beku)** | **`0,8653`** | **`0,8611`** | Pembersihan domain STIF (`0` konflik), `36` kontrasif OOD/multi-intent, kalibrasi `cv=5` teracak, `predict.py` murni ML, `sklearn 1.7.2`, SHA-256 `5bcdbcb8f479636ea8509a8cd5774d566d0a35a1082fec7f0746025e2b83f603`. |

Setiap pembaruan besar dataset/algoritma wajib menaikkan `MODEL_VERSION` di `src/train.py`, memperbarui tabel di atas, mengunggah `.joblib` + `.sha256` ke Google Drive (berbagi ke `capstone@student.devacademy.id`), dan mencantumkan checksum terbarunya.

---

## 25. AI Service Handover

Bagian ini mendokumentasikan **usulan kontrak serah-terima** agar model `intent-v3` mudah diintegrasikan ke `ai-service` utama (branch `main`, arsitektur **9Router**) tanpa mengubah arsitektur aplikasi dari dalam modul ini:

1. **Startup Loading & Dependensi:**
   - Salin atau mount folder `model_intent/artifacts/` dan modul `src/preprocess.py` + `src/predict.py` ke layanan `ai-service`, dan pastikan `scikit-learn==1.7.2` selaras agar bebas *version warning*.
   - Muat satu kali saat startup via `load_intent_bundle()` (mendukung override checksum melalui variabel lingkungan `INTENT_MODEL_SHA256`).
2. **PENTING — Jaga Teks Asli (`raw message`) untuk Ekstraksi `no_telp_penerima`:**
   - `predict_intent(message)` bekerja pada **salinan teks internal** (`preprocessed_text`) dan menyensor nomor telepon menjadi `<telp>` khusus untuk klasifikasi intent.
   - Jangan menimpa teks pesan asli dengan `pred.preprocessed_text` saat meneruskan pesan ke LLM ekstraktor 6 field di `ai-service`, karena ekstraksi tetap membutuhkan nomor telepon (`no_telp_penerima`) mentah.
3. **Jaga Konsistensi Preprocessing bila Memuat `.joblib` Langsung:**
   - File `intent_model.joblib` sengaja hanya berisi objek standar `scikit-learn` (`FeatureUnion` + `CalibratedClassifierCV`) agar 100% portabel tanpa error impor `No module named 'src'`. Pemanggil eksternal disarankan memanggil `predict_intent()` agar `preprocess_text()` pasti dijalankan.
4. **Rekomendasi Orkestrasi di Sisi `9Router` (`ai-service`, bukan di `model_intent`):**
   - Evaluasi *session state* (mis. jika `pending_items` tidak kosong) dan *guardrail* keamanan di tingkat layanan `ai-service` sebelum atau sesudah pemanggilan `predict_intent()`.
   - Manfaatkan keluaran `pred.to_dict()` sebagai sinyal *routing* hybrid:
     - Jika `pred.is_low_confidence == True` (`confidence < 0.45`) atau `pred.intent == "other"` → teruskan ke `9Router` LLM utama.
     - Jika `pred.intent in ("greeting", "out_of_context")` dengan `pred.confidence >= 0.55` → kandidat balasan deterministik cepat (hemat kuota LLM, terukur `100,0%` presisi pada test set untuk `conf >= 0.80`).
     - Jika `pred.intent == "faq"` → jalur RAG + `9Router`; `order` → jalur ekstraksi JSON 6 field; `escalation` → jalur eskalasi Admin WhatsApp.
