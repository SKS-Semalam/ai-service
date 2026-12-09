# GO Saudagar — Intent Classification Model (`model_intent`, `intent-v2`)

Modul pengembangan model klasifikasi intent berbahasa Indonesia yang mandiri, *reproducible*, dan tervalidasi untuk proyek **Capstone ASAH 2026 — GO Saudagar (Tim A26-CS043 / SKS Semalam)**.

---

## 1. Overview

`model_intent` berfokus secara eksklusif pada pelatihan, evaluasi, kalibrasi probabilitas, dan pengemasan model klasifikasi intent **6 kelas kontrak GO Saudagar** menggunakan `scikit-learn` (`intent-v2`). Modul ini memenuhi butir Checklist Teknis Asah 2026 (**D3, D4, D5, D6, D8, D12, D13, D14, D19**), kepatuhan **Playbook hal. 13, 14, 17, dan 33**, serta spesifikasi `docs/02-teknis/03-model-ai.md`.

- **Versi Model Aktif:** `intent-v2` (`LinearSVC_Calibrated_Tuned`)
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

Dataset gabungan akhir tersimpan di `data/merged_intent_dataset.csv` dengan total **`708` baris bersih** (`607` `group_id` unik, rasio ketimpangan maks:min **`2,17 : 1`**, `0` duplikat `text_clean`, `0` konflik pasangan paralel, `0` kebocoran *near-duplicate* lintas split pada `sim >= 0,75`, dan **`0` tumpang-tindih grup** antara `train_val` dan `test`):

| Intent | `train_val` (`split`) | `test` (`split`) | Total Gabungan | Proporsi (%) |
|---|---:|---:|---:|---:|
| `faq` | `120` | `32` | `152` | `21,5%` |
| `escalation` | `117` | `29` | `146` | `20,6%` |
| `out_of_context` | `105` | `27` | `132` | `18,6%` |
| `other` | `105` | `24` | `129` | `18,2%` |
| `order` | `64` | `15` | `79` | `11,2%` |
| `greeting` | `45` | `25` | `70` | `9,9%` |
| **Total** | **`556`** (`78,5%`) | **`152`** (`21,5%`) | **`708`** | **`100,0%`** |

### Ringkasan Penyaringan Domain STIF (`src/merge_data.py`)

Korpus mentah `stif_indonesia_cleaned.csv` (`1.821` baris) berasal dari tweet CS lintas industri sehingga disaring secara teraudit di `src/merge_data.py` (**tanpa** memodifikasi file mentahnya):
- **`588` baris** dibuang karena `need_review == True` (seluruhnya berlabel `out_of_context` belum terverifikasi).
- **`174` baris** dibuang karena pasangan paralel `informal (id)` -> `formal (id+1)` memiliki konflik label atau status `need_review` yang tidak konsisten.
- **`230` baris** dibuang karena merupakan domain industri non-kargo (operator seluler/pulsa/PUK, ojol/Go-Food, bank/EDC, voucher/poin, aplikasi/marketplace/Spotify, maupun teks acak non-layanan).
- **`192` baris** dibuang karena merupakan tweet meta media sosial (`"cek DM"`, PM, share link, mention Twitter/IG).
- **`13` baris** dibuang karena merupakan balasan agen/sistem CS (bukan pesan pelanggan).
- **`12` baris** dibuang karena ucapan terima kasih penutup yang salah dilabeli `escalation`.
- **`44` baris** dibuang karena merupakan keluhan pengiriman yang salah dilabeli `faq` pada dataset publik.
- **`415` baris** dibuang karena tidak memiliki konteks logistik/pengiriman pada kelas `faq`/`escalation`, kalimat tanya/perintah pada `other`, atau sentimen negatif pada `other`.
- **`153` baris publik mentah lolos filter** (`147` bertahan pasca-deduplikasi `text_clean` dengan `59` pasangan paralel digabung ke `group_id` yang sama), bergabung dengan **`360` baris `dataset_intent.csv`** dan **`201` baris `dataset_intent_kontrasif.csv`** (`6` duplikat `text_clean` dibuang menjadi `708` baris).

---

## 7. Dataset Sources

Sesuai **Checklist D6 & Playbook hal. 5 C**:

| Nama Sumber | Jenis Data | Sumber / Rujukan | Lisensi | Peran |
|---|---|---|---|---|
| `data/dataset_intent.csv` | Sintetis (`kurasi_sintetis`) | Kurasi internal Tim A26-CS043 | Internal Proyek | `360` baris inti 6 intent domain GO Saudagar (`ID -> KR / MY`). |
| `data/dataset_intent_kontrasif.csv` | Sintetis (`kurasi_sintetis`) | Kurasi internal Tim A26-CS043 | Internal Proyek | `201` baris kontrasif (regulasi vs order, OOD CS non-kargo & aplikasi, multi-intent, pembatalan, EN/MS). |
| `data/stif_indonesia_cleaned.csv` | Publik (`stif_indonesia_formal` & `informal`) | H. A. Wibowo *et al.* (IALP 2020) — [GitHub `haryoa/stif-indonesia`](https://github.com/haryoa/stif-indonesia) / [Hugging Face `haryoaw/stif-indonesia`](https://huggingface.co/datasets/haryoaw/stif-indonesia) | MIT License | Korpus bahasa CS Indonesia formal-informal (*disimpan read-only*; `147` baris relevan bertahan pasca-filter & dedup). |
| `data/merged_intent_dataset.csv` | Gabungan (`sintetis` + `publik`) | Output terprogram `src/merge_data.py` | Campuran (Internal + MIT) | `708` baris bersih siap latih/uji beserta `group_id` global (`sim >= 0,70`) & kolom `split` beku. |
| Pustaka ML & Notebook | Open-Source (`scikit-learn==1.7.2`, `pandas`, `numpy`, `joblib`, `matplotlib`, `nbconvert`) | PyPI (`requirements.txt`) | BSD-3-Clause / MIT | Ekstraksi fitur TF-IDF, pelatihan model linear/kalibrasi, evaluasi CV, dan serialisasi. |

> **Kejujuran Sumber Data & Evaluasi (Playbook hal. 14 & 17):** Sebagian besar data latih/uji (`561` baris `kurasi_sintetis`) bersifat **sintetis** dan `147` baris berasal dari korpus publik `STIF-Indonesia` (nol data pribadi pelanggan nyata). Metrik evaluasi yang dilaporkan merepresentasikan performa pada dataset gabungan tersebut, **bukan** klaim performa produksi pada log chat historis asli GO Saudagar.

---

## 8. Preprocessing Pipeline

Seluruh teks melewati `preprocess_text()` di `src/preprocess.py` (`_MAX_INPUT_CHARS = 2000`) secara identik pada saat penggabungan data, pelatihan, maupun inferensi:

| Urutan | Tahap | Contoh Input | Output Ternormalisasi | Alasan |
|---:|---|---|---|---|
| 1 | Normalisasi Unicode & hapus *zero-width* (`NFKC`) | `ｈａｌｏ` / `assalamu\u200balaikum` | `halo` / `assalamualaikum` | Menyamakan font Unicode WhatsApp dan mencegah celah regex. |
| 2 | Proteksi dummy resi STIF & masking PII (`mask_pii`) | `resi jp 08123456789`, `+62 812-3456-7890`, `budi@test.com` | `resi jp resi dummy`, `<telp>`, `<email>` | Privasi data (Playbook hal. 12) sekaligus mencegah placeholder resi dummy STIF `08123456789` tercampur sebagai `<telp>`. |
| 3 | Lowercase & reduksi huruf berulang (`>= 3`) | `3 bijiii, 450rbbb, haloooo` | `3 biji, 450rb, halo` | Menangkap penekanan huruf berulang sebelum pencocokan satuan/uang. |
| 4 | Normalisasi nominal uang | `1,5jt`, `450rb`, `Rp 450.000` | `1500000`, `450000`, `450000` | Menyeragamkan angka nilai barang (dilengkapi proteksi *overflow* digit panjang). |
| 5 | Spasi angka–huruf & normalisasi satuan | `2kilo`, `3 buah`, `4 dus` | `2 kg`, `3 pcs`, `4 box` | Memperkuat sinyal fitur kuantitas kelas `order` (`500 g` tetap utuh). |
| 6 | Penjagaan tanda baca (`?`, `!`) & kamus slang terkurasi | `min brg udh sampe blm??` | `admin barang sudah sampai belum ? ?` | Tanda `?` adalah fitur kuat `faq`; kamus slang difokuskan pada istilah domain/logistik agar tidak mengaburkan pronomina & kata fungsi. |
| 7 | Stopword **dipertahankan** | `tidak bisa kirim apa` | `tidak bisa kirim apa` | Kata fungsi (`tidak`, `bisa`, `apa`, `mau`) krusial membedakan intent. |

**Bukti Uji Ablasi Preprocessing (`D5`, 5-Fold `StratifiedGroupKFold` pada `train_val = 556`):**
- *Basic Preprocessing* (`NFKC` + masking PII + lowercase + spasi): CV Macro-F1 = `0,9006` (`±0,0155`), CV Accuracy = `0,8991`, Minority F1 = `0,8962`.
- *Full Preprocessing* (`src/preprocess.py`): **CV Macro-F1 = `0,9072` (`±0,0166`)**, **CV Accuracy = `0,9029`**, **Minority F1 = `0,9143`**, peningkatan **`+0,0066` Macro-F1** serta menurunkan *overfitting gap* (`0,0994 -> 0,0913`).

---

## 9. Model Algorithm

Model dibangun sendiri menggunakan `scikit-learn==1.7.2` (**tanpa AutoML, tanpa API LLM, dan tanpa model pra-latih/Hub eksternal**, memenuhi **D4** & Playbook hal. 13):

- **Ekstraksi Fitur (`FeatureUnion`):**
  1. `word_tfidf`: `TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=15000)`
  2. `char_tfidf`: `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=25000)`
- **Klasifier Terpilih (`LinearSVC_Calibrated_Tuned`):**
  - `LinearSVC(C=0.5, class_weight="balanced", random_state=42)` dibungkus dengan `CalibratedClassifierCV(..., cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), method="sigmoid")` untuk menghasilkan estimasi probabilitas *Platt scaling* yang terkalibrasi baik.
- **Alasan Pemilihan (Objektif sebelum membuka Test Set):**
  Berdasarkan aturan `cv_within_0.015_and_oof_ece<=0.15 -> max_oof_macro_f1 (tie: min_oof_log_loss)`, `LinearSVC_Calibrated_Tuned` mencatat **CV Macro-F1 tertinggi (`0,9113`)**, **OOF Macro-F1 tertinggi (`0,9102`)**, serta **kalibrasi OOF terbaik (`ECE = 0,1414 <= 0,15`, `Log-Loss = 0,3737`, `Brier = 0,1724`)**.

---

## 10. Training Configuration

- **Seed Reproducibility:** `RANDOM_STATE = 42` (payload `.joblib` tanpa timestamp volatil sehingga *checksum* `.sha256` deterministik antar *run*).
- **Pemisahan Data (`split` Beku):** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` menghasilkan `train_val = 556` baris (`78,5%`) dan `test = 152` baris (`21,5%`) yang dibekukan pada kolom `split` di `data/merged_intent_dataset.csv`. Sebelum pelatihan, `df_train` diacak secara deterministik (`sample(frac=1.0, random_state=42)`).
- **Penanganan Imbalance (`D12`, 5-Fold CV `LogisticRegression`):**
  - `class_weight=None`: CV Macro-F1 = `0,8790`, Minority F1 = `0,8668`.
  - `class_weight="balanced"`: **CV Macro-F1 = `0,9072` (`+0,0282`)**, **Minority F1 = `0,9143` (`+0,0475`)**.
- **Hyperparameter Tuning Manual (`D13`):**
  Dilakukan murni menggunakan `GridSearchCV` + `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` hanya pada `train_val`:
  - `LogisticRegression_Tuned`: grid `char_tfidf__ngram_range` `[(2,5), (3,5)]`, `min_df` `[1, 2]`, `C` `[0.25, 0.5, 1.0, 2.0, 5.0]` → terbaik `C=5.0`, `min_df=1`, `char_wb=(2,5)`.
  - `LogisticRegression_Calibrated_Tuned`: grid `C` `[0.25, 0.5, 1.0, 2.0]` → terbaik `C=1.0`, `min_df=2`, `char_wb=(2,5)`.
  - `LinearSVC_Calibrated_Tuned`: grid `C` `[0.25, 0.5, 1.0, 1.5]`, `char_tfidf__min_df` `[1, 2]`, `char_wb` `[(2,5), (3,5)]` → terbaik `C=0.5`, `min_df=2`, `char_wb=(2,5)`.

---

## 11. Evaluation Methodology

1. **Validasi Silang Group-Aware & OOF (`train_val`, `n = 556`):** Membandingkan 4 kandidat baseline (`LogisticRegression`, `LogisticRegression_Calibrated`, `LinearSVC_Calibrated`, `ComplementNB`), memantau *overfitting gap* (`Train Macro-F1 - CV Macro-F1`), mengevaluasi kalibrasi probabilitas **Out-Of-Fold (OOF)** (`Log-Loss`, `ECE`, `Brier`), dan menurunkan kurva ambang *confidence* dari OOF (`bypass_llm_threshold = 0,60`, `route_specialist_threshold = 0,45`).
2. **Evaluasi Hold-Out Test Set Sekali Jalan (`test`, `n = 152`):** Dibuka hanya sekali di akhir menggunakan metrik *Accuracy*, *Macro Precision/Recall/F1*, *Weighted Precision/Recall/F1*, *Classification Report* per kelas, *Confusion Matrix*, serta kalibrasi uji.
3. **Verifikasi Ketahanan & Unit Test (`tests/`):** Menguji `20/20` unit test pola preprocessing, fallback OOV, verifikasi SHA-256, *thread-safety*, paritas `ai-service`, dan ketiadaan kebocoran *near-duplicate* lintas split.

---

## 12. Actual Evaluation Results

### A. Perbandingan Kandidat pada `train_val` (5-Fold CV & OOF Calibration)

| Kandidat Model | CV Macro-F1 | Overfitting Gap | OOF Macro-F1 | OOF Log-Loss | OOF ECE | OOF Brier |
|---|---:|---:|---:|---:|---:|---:|
| **`LinearSVC_Calibrated_Tuned` (Terpilih)** | **`0,9113`** | **`0,0887`** | **`0,9102`** | **`0,3737`** | **`0,1414`** | **`0,1724`** |
| `LogisticRegression_Tuned` | `0,9107` | `0,0893` | `0,9089` | `0,4804` | `0,2224` | `0,2127` |
| `LogisticRegression_Calibrated_Tuned` | `0,9095` | `0,0890` | `0,9077` | `0,4058` | `0,1637` | `0,1947` |
| `LinearSVC_Calibrated` (Baseline) | `0,9090` | `0,0910` | — | — | — | — |
| `LogisticRegression` (Baseline) | `0,9072` | `0,0913` | — | — | — | — |
| `LogisticRegression_Calibrated` (Baseline) | `0,9012` | `0,0973` | — | — | — | — |
| `ComplementNB` (Baseline) | `0,8490` | `0,1392` | — | — | — | — |

### B. Evaluasi Seluruh Model pada Frozen Hold-Out Test Set (`n = 158`)

| Model | Test Macro-F1 | Test Weighted-F1 | Test Accuracy | Test Log-Loss | Test ECE | Latih (ms) | Inferensi (ms/pesan) | Ukuran (KB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LinearSVC_Calibrated_Tuned` (`intent-v2`)** | **`0,9726`** | **`0,9745`** | **`0,9747`** | **`0,2669`** | **`0,1678`** | `447,5` | `0,2336` *(batch)* | **`1.433,8`** |
| `LinearSVC_Calibrated` (Baseline) | `0,9605` | `0,9618` | `0,9620` | `0,2678` | `0,1576` | `609,1` | `0,2561` | `1.511,4` |
| `LogisticRegression_Tuned` | `0,9487` | `0,9492` | `0,9494` | `0,4991` | `0,2959` | `663,0` | `0,2300` | `387,3` |
| `LogisticRegression` (Baseline) | `0,9434` | `0,9429` | `0,9430` | `0,6339` | `0,3702` | `563,6` | `0,3720` | `387,6` |
| `LogisticRegression_Calibrated` (Baseline) | `0,9375` | `0,9364` | `0,9367` | `0,3055` | `0,1508` | `2.341,9` | `0,3388` | `1.494,6` |
| `LogisticRegression_Calibrated_Tuned` | `0,9375` | `0,9364` | `0,9367` | `0,2933` | `0,1519` | `3.132,7` | `0,3275` | `1.494,3` |
| `ComplementNB` | `0,8816` | `0,8814` | `0,8797` | `0,6027` | `0,2493` | **`202,4`** | `0,3472` | `533,1` |

### C. Per-Class Metrics & Confusion Matrix (`intent-v2`, `n = 158`)

| Intent | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `order` | **`1,0000`** | `0,8889` | **`0,9412`** | `18` |
| `faq` | `0,9394` | **`1,0000`** | **`0,9688`** | `31` |
| `escalation` | `0,9697` | **`1,0000`** | **`0,9846`** | `32` |
| `out_of_context` | `0,9643` | **`1,0000`** | **`0,9818`** | `27` |
| `greeting` | **`1,0000`** | `0,9583` | **`0,9787`** | `24` |
| `other` | **`1,0000`** | `0,9615` | **`0,9804`** | `26` |
| **Macro Avg** | **`0,9789`** | **`0,9681`** | **`0,9726`** | **`158`** |

Lihat matriks lengkap di `artifacts/confusion_matrix.csv` dan JSON terstruktur di `artifacts/intent_metrics.json`.

### D. Pemisahan Confidence & Kinerja Ambang OOF

- **Kalibrasi Confidence Uji (`n = 152`):** Prediksi benar (`139` sampel) memiliki *mean confidence* **`0,8152`** (median `0,8812`), sedangkan prediksi salah (`13` sampel) memiliki *mean confidence* **`0,5718`** (median `0,5567`). Pada ambang `conf >= 0,80` (`59,87%` / `91` dari `152` sampel uji), akurasi mencapai **`100,0%` (`0` error)**.
- **Performa Ambang Rekomendasi OOF:**
  - `bypass_llm_threshold = 0,60` → di OOF `precision = 99,16%` (`count = 119`); di test set **`test_bypass_precision = 100,0%`** (`42` sampel, cakupan `27,63%`).
  - `route_specialist_threshold = 0,45` → di OOF `accuracy = 92,66%`; di test set **`test_specialist_accuracy = 92,0%`** (`150/152` sampel).

---

## 13. Error Analysis

Dari `152` sampel test set, model memprediksi tepat `139` sampel (`91,45%`) dan salah pada **`13` sampel** (`8,55%`) — dengan **`0` kesalahan OOD aplikasi non-kargo ke `escalation`**:

1. **Pertanyaan Pelacakan Resi `STIF` (`6 / 13` error):**
   - `stif:630, 631, 782, 783` (*"...resi jp/jd 08123456789 estimasi berapa hari/apakah diantarkan hari ini?"*) berlabel `faq` di STIF tetapi diprediksi `escalation (0,5353–0,6789)` karena mayoritas pesan berpola `resi dummy` di STIF berupa komplain `escalation`; serta `stif:450, 451` (*"cara input resi manual j & t..."* -> `out_of_context`/`escalation` `0,4684–0,5301`).
2. **Pesan Multi-Turn / Fragmen Sangat Pendek Tanpa Konteks Sesi (`4 / 13` error):**
   - `dataset_intent:47` (*"Tambah item lagi kak: cokelat 5 batang"* -> `other`), `dataset_intent:253` (*"Siang kak"* -> `other 0,5018`), `kontrasif:5112` & `5146` (mention/DM sosmed dengan `"makasih"` -> `other 0,3946–0,5846`, sehingga aman tidak mem-bypass keliru dan tetap dirutekan ke LLM/konteks sesi).
3. **Batas Semantik Pertanyaan vs Permintaan (`3 / 13` error):**
   - `dataset_intent:22` (*"Bisa proses pengiriman tas ransel ke Daegu Korea Selatan?"* -> `faq 0,7912`, mengandung tanda tanya eksplisit), `dataset_intent:112` (`faq` pemeriksaan admin -> `escalation 0,4807`), dan `dataset_intent:167` (*"Bisa telepon atau chat langsung sama admin GO Saudagar?"* -> `faq 0,5567`).

---

## 14. Known Limitations

1. **Ketergantungan Data Sintetis & Publik:** Belum terlatih pada log percakapan WhatsApp produksi asli GO Saudagar; distribusi kalimat nyata di produksi berpotensi bergeser (*data drift*).
2. **Prediksi Pesan Tunggal (*Stateless Single-Turn*):** Model hanya melihat satu pesan terbaru tanpa riwayat percakapan (`history`) atau draf pesanan aktif (`pending_items`), sehingga fragmen lanjutan murni seperti *"Bekasi"* atau *"2 pcs"* tidak selalu terdeteksi sebagai `order` oleh model teks tunggal saja.
3. **Batasan Model Linear Bag-of-N-Grams pada OOD Borderline:** Tambahan kontrasif OOD CS aplikasi & pengetatan ambang bypass OOF (`0,60`) telah menutup kebocoran keluhan aplikasi non-kargo ke `escalation`, namun pesan sangat pendek tanpa kata ciri domain tetap mengandalkan fallback LLM di `ai-service`.
4. **Dukungan Uji Kelas Minoritas Ringkas:** Kelas `order` pada *held-out test set* (`n = 152`) masih memiliki `15` sampel (`1` sampel menggeser recall sebesar `6,67%`).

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
  "model_version": "intent-v6"
}
```

---

## 24. Model Versioning

| Versi | Algoritma | Dataset | Test Macro-F1 | Test Accuracy | Catatan Perubahan |
|---|---|---|---:|---:|---|
| `intent-v1` | `LogisticRegression_Tuned` | `1.593` baris (awal) | `0,8413` | `0,8182` | Eksperimen notebook awal; `.sha256` belum tersinkron di notebook. |
| `intent-v2` | `LinearSVC_Calibrated_Tuned` | `1.640` baris (`9,94:1`) | `0,8719` | `0,8389` | Menambah `kontrasif` 85 baris; masih menyimpan `26` konflik STIF, noise non-kargo, dan `predict.py` tercampur state layanan. |
| `intent-v3` | `LinearSVC_Calibrated_Tuned` (`C=1.0`, `cv=5`) | `734` baris (`2,80:1`, `split` beku) | `0,8653` | `0,8611` | Pembersihan domain STIF (`0` konflik), `36` kontrasif OOD/multi-intent, kalibrasi `cv=5` teracak, `predict.py` murni ML, `sklearn 1.7.2`, SHA-256 `5bcdbcb8f479636ea8509a8cd5774d566d0a35a1082fec7f0746025e2b83f603`. |
| `intent-v4` | `LinearSVC_Calibrated_Tuned` (`C=1.0`, `cv=5`) | `748` baris (`2,80:1`, `split` beku) | `0,9307` | `0,9346` | Menambah `14` contoh kontrasif OOD (`kurasi_sintetis`) penutup *shortcut* `"gimana cara"` non-kargo & `"makasih"` sosmed, SHA-256 `5acc5eb2b4e46daf0784de6c5bcf332441900c27a8027a1266f98541a035195d`. |
| `intent-v5` | `LinearSVC_Calibrated_Tuned` (`C=1.5`, `cv=5`) | `727` baris (`2,37:1`, `split` beku) | `0,9050` | `0,9078` | Pengetatan filter STIF (`+43` keluhan salah label `faq`, `+61` non-kargo, `\bdm(?:nya)?\b`), `+53` kontrasif FAQ/OOD/EN (`OOF Macro-F1 = 0,9202`, `Test faq Recall = 0,9630`, `Test ECE = 0,0957`, gap `0,0772`), SHA-256 `8cbca910d396f83eed69346582308238f550c6a64a92e94db970bfb06fa62e3a`. |
| **`intent-v6`** | **`LinearSVC_Calibrated_Tuned` (`C=0.5`, `min_df=2`, `cv=5`)** | **`708` baris (`2,17:1`, `split` beku)** | **`0,9185`** | **`0,9145`** | Audit & remedi: pembersihan sisa balasan CS/non-kargo STIF, proteksi dummy resi `08123456789`, relabel `id=286` (`SSOT 7.2.1`), `+13` kontrasif OOD CS/`order`/`greeting`, kamus slang terkurasi (**D5 positif `+0,0066`**), `global_sim=0,70` (`0` near-dup `>=0,75`), `char min_df=2` (`1.504,0 KB`), `bypass_th=0,60`, `.sha256` `fe150100e663a956a52a795e5e1fbf171d8cee885628608205219375a37031ab`. |

Setiap pembaruan besar dataset/algoritma wajib menaikkan `MODEL_VERSION` di `src/train.py`, memperbarui tabel di atas, mengunggah `.joblib` + `.sha256` ke Google Drive (berbagi ke `capstone@student.devacademy.id`), dan mencantumkan checksum terbarunya.

---

## 25. AI Service Handover

Bagian ini mendokumentasikan **kontrak serah-terima** agar model `intent-v6` mudah diintegrasikan ke `ai-service` utama (arahan arsitektur **9Router**):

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
     - Jika `pred.intent in ("greeting", "out_of_context")` dengan `pred.confidence >= 0.60` → kandidat balasan deterministik cepat (hemat kuota LLM, terukur **`100,0%` presisi** pada test set `v6`, coverage `27,63%`).
     - Jika `pred.intent == "faq"` → jalur RAG + `9Router`; `order` → jalur ekstraksi JSON 6 field; `escalation` → jalur eskalasi Admin WhatsApp.
