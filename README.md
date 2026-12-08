# GO Saudagar — Intent Classification Model (`intent-v3`)

Modul pelatihan, evaluasi, dan inferensi model klasifikasi intent berbahasa Indonesia untuk layanan chatbot **GO Saudagar** (pengiriman jastip & kargo internasional Indonesia → Korea Selatan dan Malaysia).

---

## 1. Ringkasan

`model_intent` membangun classifier teks ringan menggunakan `scikit-learn` (`intent-v3`) untuk memetakan pesan pelanggan ke salah satu dari **6 kelas intent**: `order`, `faq`, `escalation`, `out_of_context`, `greeting`, dan `other`.

- **Model Terpilih:** `LinearSVC_Calibrated_Tuned` (`intent-v3`)
- **Performa Uji (*Hold-out Test*, `n = 130`):** Accuracy **`96,92%`**, Macro-F1 **`97,05%`**
- **Runtime:** Python 3.12+ / `scikit-learn 1.9.1` (berjalan di CPU lokal tanpa API eksternal)
- **Tautan Artefak Model (Google Drive):** `<ISI_TAUTAN_GOOGLE_DRIVE_MODEL_DISINI>`

---

## 2. Permasalahan yang Diselesaikan

Sebelumnya, Admin GO Saudagar mencatat pesanan jastip/kargo (`ID → KR / MY`) dan memeriksa aturan kepabeanan secara manual dengan menyalin percakapan WhatsApp ke Google Sheets. Cara ini lambat, rawan salah catat, dan berisiko meloloskan barang yang dilarang.

Saat beralih ke bot WhatsApp berbasis hybrid AI, pesan pelanggan masuk dalam bahasa bebas yang penuh singkatan, *typo*, hingga topik di luar layanan (pulsa, perbankan, ojol, dan lainnya). Mengirim setiap pesan langsung ke LLM akan memboroskan kuota API, menambah latensi, dan memperbesar risiko *rate limit*. Model klasifikasi intent ini menyaring dan mengarahkan pesan secara cepat di CPU lokal sebelum diteruskan ke jalur yang sesuai (template balasan cepat, RAG regulasi, ekstraksi pesanan, atau eskalasi admin).

---

## 3. Definisi 6 Kelas Intent

| Intent | Cakupan | Contoh Pesan |
|---|---|---|
| `order` | Permintaan pengiriman/jastip atau pemberian detail barang, pengirim, dan penerima (meski diawali salam). | *"Mau kirim kimchi 3 pcs nilai 450rb ke Seoul penerima Park Ji-hoon"* |
| `faq` | Pertanyaan seputar aturan bea cukai/karantina `KR`/`MY`, barang boleh/terlarang, tarif, estimasi waktu, lokasi drop-off, atau alur layanan. | *"Apakah boleh kirim skincare cair ke Korea Selatan?"* |
| `escalation` | Keluhan pengiriman (rusak, hilang, tertahan bea cukai, resi macet, minta *refund*), barang berisiko khusus, atau permintaan bicara dengan Admin. | *"Paket saya ke Seoul sudah 2 minggu tertahan bea cukai tolong hubungkan admin"* |
| `out_of_context` | Topik di luar layanan kargo/jastip internasional (pulsa, bank, ojol, marketplace, resep, kesehatan, cuaca, koding, *prompt injection*). | *"Min pulsa Telkomsel saya kepotong terus"* |
| `greeting` | Pesan yang hanya berisi sapaan pembuka tanpa pertanyaan atau permintaan tindakan apa pun. | *"Halo min, selamat sore"* |
| `other` | Respons percakapan umum non-aksi: konfirmasi singkat, ucapan terima kasih penutup, menunggu data, atau pembatalan niat order sementara. | *"Oke siap kak, makasih banyak"* / *"Batal kirim dulu ya kak"* |

> **Aturan Pesan Campuran:** Pesan yang menggabungkan salam dengan pertanyaan atau permintaan (mis. *"Halo pagi kak, mau tanya boleh kirim kimchi?"*) mengambil intent aksinya (`faq`, `order`, atau `escalation`), bukan `greeting`.

---

## 4. Dataset & Sumber Data

Dataset gabungan tersimpan di `data/merged_intent_dataset.csv` dengan total **`649` baris bersih** (`573` `group_id` unik, rasio ketimpangan maks:min **`2,12 : 1`**, `0` konflik label, dan **`0` tumpang-tindih grup** antara `train_val` dan `test`).

| Intent | `train_val` | `test` | Total | Proporsi |
|---|---:|---:|---:|---:|
| `other` | `109` | `27` | `136` | `21,0%` |
| `escalation` | `108` | `27` | `135` | `20,8%` |
| `faq` | `95` | `23` | `118` | `18,2%` |
| `out_of_context` | `88` | `23` | `111` | `17,1%` |
| `order` | `68` | `17` | `85` | `13,1%` |
| `greeting` | `51` | `13` | `64` | `9,9%` |
| **Total** | **`519`** (`80,0%`) | **`130`** (`20,0%`) | **`649`** | **`100,0%`** |

### Sumber Data & Pustaka

| Sumber | Jenis | Keterangan & Lisensi |
|---|---|---|
| `data/dataset_intent.csv` | Kurasi internal (`360` baris) | Contoh 6 kelas intent domain GO Saudagar (`ID → KR / MY`), tanpa data pribadi nyata. |
| `data/dataset_intent_kontrasif.csv` | Kurasi internal (`163` baris) | Contoh kontrasif (FAQ vs order, keluhan non-kargo, multi-intent, pembatalan, EN/MS). |
| `data/stif_indonesia_cleaned.csv` | Publik (`1.821` baris mentah, `132` baris lolos filter) | Korpus CS Indonesia [STIF-Indonesia](https://github.com/haryoa/stif-indonesia) (H. A. Wibowo *et al.*, IALP 2020 — MIT License). Disimpan *read-only* dan disaring di `src/merge_data.py` untuk membuang `need_review`, konflik pasangan paralel, balasan agen CS, domain non-kargo (telco/ojol/bank/marketplace), serta keluhan resi yang salah berlabel `faq`. |
| Pustaka Python | Open-Source | `scikit-learn`, `pandas`, `numpy`, `joblib`, `matplotlib`, `nbconvert`. |

---

## 5. Preprocessing Teks

Seluruh teks melewati `preprocess_text()` di `src/preprocess.py` (maksimal `2.000` karakter) secara konsisten saat penggabungan data, pelatihan, dan inferensi:

| Tahap | Contoh Input | Output Ternormalisasi | Tujuan |
|---|---|---|---|
| Normalisasi Unicode (`NFKC`) | `ｈａｌｏ` | `halo` | Menyeragamkan karakter Unicode dan menghapus karakter *zero-width*. |
| Masking PII (`mask_pii`) | `+62 812-3456-7890`, `budi@test.com` | `<telp>`, `<email>` | Menjaga privasi sebelum masuk ke fitur model (tanpa menyensor nomor resi). |
| Lowercase & reduksi huruf berulang | `3 bijiii, 450rbbb, haloooo` | `3 biji, 450rb, halo` | Menangkap ejaan ekspresif WhatsApp. |
| Normalisasi nominal uang | `1,5jt`, `450rb`, `Rp 450.000` | `1500000`, `450000`, `450000` | Menyeragamkan format nilai barang. |
| Spasi angka–huruf & satuan | `2kilo`, `3 buah`, `4 dus` | `2 kg`, `3 pcs`, `4 box` | Memperkuat sinyal kuantitas untuk kelas `order`. |
| Penjagaan tanda baca & kamus slang | `min brg udh sampe blm??` | `admin barang sudah sampai belum ? ?` | Mempertahankan `?`/`!` sebagai sinyal pertanyaan dan menyamakan singkatan WA. |
| Stopword dipertahankan | `tidak bisa kirim apa` | `tidak bisa kirim apa` | Kata fungsi seperti `tidak`, `bisa`, `apa`, `mau` penting untuk membedakan intent. |

**Uji Ablasi Preprocessing (`train_val = 519`, 5-Fold `StratifiedGroupKFold`):**
- *Basic preprocessing*: CV Macro-F1 = `0,9013` (`±0,0347`), CV Accuracy = `0,9074`
- *Full preprocessing* (`src/preprocess.py`): **CV Macro-F1 = `0,9152` (`±0,0323`)**, **CV Accuracy = `0,9152`** (**`+0,0139`** Macro-F1)

---

## 6. Arsitektur & Pelatihan Model

- **Ekstraksi Fitur (`FeatureUnion`):**
  - `word_tfidf`: `TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=15000)`
  - `char_tfidf`: `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=25000)`
- **Klasifier Terpilih:** `LinearSVC(C=2.0, class_weight="balanced", random_state=42)` dibungkus dengan `CalibratedClassifierCV(..., cv=StratifiedKFold(5, shuffle=True, random_state=42), method="sigmoid")` untuk menghasilkan probabilitas terkalibrasi.
- **Pemisahan Data & Penanganan Imbalance:**
  - Split `StratifiedGroupKFold(5)` (`RANDOM_STATE=42`) dengan `group_id` global (pasangan paralel STIF & *near-duplicate* `sim >= 0,75` dikunci pada split yang sama).
  - Penambahan `class_weight="balanced"` menaikkan CV Macro-F1 dari `0,8912` ke `0,9152` (`+0,0240`) dan F1 kelas minoritas dari `0,8907` ke `0,9206` (`+0,0299`).

---

## 7. Hasil Evaluasi

### A. Validasi Silang & OOF (`train_val`, `n = 519`)

| Kandidat Model | CV Macro-F1 | Overfitting Gap | OOF Macro-F1 | OOF Log-Loss | OOF ECE |
|---|---:|---:|---:|---:|---:|
| **`LinearSVC_Calibrated_Tuned` (Terpilih)** | **`0,9159`** | **`0,0841`** | **`0,9165`** | **`0,3477`** | **`0,1459`** |
| `LogisticRegression_Tuned` | `0,9222` | `0,0778` | `0,9233` | `0,5750` | `0,3006` |
| `LogisticRegression_Calibrated_Tuned` | `0,9096` | `0,0878` | `0,9099` | `0,3881` | `0,1598` |

### B. Hold-Out Test Set (`n = 130`)

| Model | Test Macro-F1 | Test Accuracy | Test Log-Loss | Test ECE | Inferensi (ms/pesan) | Ukuran (KB) |
|---|---:|---:|---:|---:|---:|---:|
| **`LinearSVC_Calibrated_Tuned` (`intent-v3`)** | **`0,9705`** | **`0,9692`** | **`0,3200`** | `0,1596` | `0,0829` | `1.374,3` |
| `LinearSVC_Calibrated` | `0,9686` | `0,9692` | `0,3248` | `0,1594` | `0,0801` | `1.769,6` |
| `LogisticRegression_Tuned` | `0,9640` | `0,9615` | `0,4995` | `0,2931` | `0,0637` | `369,3` |
| `LogisticRegression_Calibrated_Tuned` | `0,9640` | `0,9615` | `0,3537` | `0,1775` | `0,0625` | `1.338,4` |
| `LogisticRegression` (Baseline) | `0,9640` | `0,9615` | `0,6452` | `0,3841` | `0,0655` | `488,4` |
| `LogisticRegression_Calibrated` | `0,9330` | `0,9308` | `0,3780` | **`0,1525`** | `0,0797` | `1.811,5` |
| `ComplementNB` | `0,9076` | `0,9077` | `0,5882` | `0,2651` | **`0,0628`** | `597,9` |

### C. Per-Class Metrics (`intent-v3`, `n = 130`)

| Intent | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `order` | `0,8947` | `1,0000` | **`0,9444`** | `17` |
| `faq` | `0,9565` | `0,9565` | **`0,9565`** | `23` |
| `escalation` | `1,0000` | `0,9630` | **`0,9811`** | `27` |
| `out_of_context` | `1,0000` | `0,9565` | **`0,9778`** | `23` |
| `greeting` | `1,0000` | `1,0000` | **`1,0000`** | `13` |
| `other` | `0,9630` | `0,9630` | **`0,9630`** | `27` |

Dari `130` sampel uji, `126` terprediksi tepat (`96,92%`) dan hanya `4` sampel yang meleset pada batas ambigu (seperti *"Bolehkah kirim keripik singkong kemasan ke Penang Malaysia?"* `faq` → `order`, `"?"` `other` → `faq`, *"Kurir salah kirim paket saya..."* `escalation` → `order`, dan *"Sudah saya kirim pesan di DM Twitter... makasih"* `out_of_context` → `other`).

---

## 8. Keterbatasan

1. **Data Kurasi & Publik:** Model dilatih pada data kurasi internal dan korpus publik STIF-Indonesia, belum memakai log percakapan WhatsApp produksi asli GO Saudagar.
2. **Prediksi Pesan Tunggal (*Stateless*):** Model hanya membaca satu pesan terakhir tanpa riwayat percakapan atau status order aktif; pesan fragmen seperti *"Bekasi"* atau *"2 pcs"* perlu ditangani dengan konteks sesi di layanan AI utama.

---

## 9. Struktur Folder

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
│   └── stif_indonesia_cleaned.csv        # Sumber publik MIT (read-only)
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

## 10. Setup & Cara Menjalankan

```bash
cd model_intent
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Melatih Ulang & Menguji

```bash
python -m src.merge_data                        # Gabung & bekukan split dataset
python -m src.train                             # Latih, evaluasi CV/test, ekspor artefak
python -m unittest discover -s tests -v         # Jalankan unit test (20/20 lulus)
```

*(Opsional)* Jalankan ulang notebook dari CLI:
```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/intent_classifier_pipeline.ipynb
```

---

## 11. Contoh Inferensi & Integrasi

**CLI:**
```bash
python -m src.predict "Mau kirim kimchi 3 pcs 450rb ke Seoul"
```

**Python API:**
```python
from src.predict import predict_intent

pred = predict_intent("Mau kirim kimchi 3 pcs 450rb ke Seoul")
print(pred.to_dict())
```

Contoh keluaran aktual:
```json
{
  "intent": "order",
  "confidence": 0.9572,
  "probabilities": {
    "escalation": 0.0031,
    "faq": 0.0289,
    "greeting": 0.0021,
    "order": 0.9572,
    "other": 0.0072,
    "out_of_context": 0.0014
  },
  "preprocessed_text": "mau kirim kimchi 3 pcs 450000 ke seoul",
  "is_low_confidence": false,
  "confidence_threshold": 0.45,
  "model_version": "intent-v3"
}
```

### Catatan Integrasi ke `ai-service`
1. Muat artefak lewat `load_intent_bundle()` (`src/predict.py`) agar checksum SHA-256 (`794df2dd3dd29a5bd6ea245d5d4a5bd7fb4fff200650f5a6dce64c21f5a3a900`) terverifikasi otomatis.
2. **Pertahankan teks asli untuk ekstraksi data:** `predict_intent()` menyensor nomor telepon menjadi `<telp>` hanya untuk klasifikasi intent; teruskan teks asli ke LLM ekstraktor agar `no_telp_penerima` tetap terbaca.
3. **Rekomendasi routing:** Gunakan `confidence >= 0.55` untuk balasan cepat `greeting` / `out_of_context`, dan arahkan `is_low_confidence == True` (`confidence < 0.45`) atau `other` ke LLM utama.
