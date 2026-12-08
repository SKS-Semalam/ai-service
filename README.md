# GO Saudagar — AI & ML Service (`ai-service`)

Layanan inferensi berbasis **FastAPI (Python)** untuk proyek capstone **GO Saudagar (A26-CS043)** pada koridor pengiriman utama **Indonesia → Korea Selatan (`KR`)** dan **Indonesia → Malaysia (`MY`)**.

---

## 1. Masalah, Pengguna Sasaran, & Tujuan Layanan

**Pengguna sasaran:**
- **Admin GO Saudagar:** memeriksa, memvalidasi, dan mengekspor manifes barang kiriman di dasbor web.
- **Pelanggan (diaspora Indonesia & klien UMKM):** berinteraksi langsung via WhatsApp untuk tanya-jawab pengiriman dan mencatat pesanan.

Admin GO Saudagar sebelumnya menginput rincian pengiriman pelanggan dan memeriksa kelayakan kepabeanan secara manual (menyalin chat WhatsApp satu per satu ke spreadsheet), yang lambat dan berisiko meloloskan barang terlarang/berbahaya.

Layanan `ai-service` bertugas memproses pesan teks pelanggan WhatsApp (yang diteruskan oleh Backend Express.js) untuk:
1. **Guardrail:** Menolak pertanyaan di luar topik jastip/kargo secara sopan (`out_of_context`).
2. **RAG Q&A:** Menjawab pertanyaan regulasi negara tujuan (`KR`/`MY`) dan FAQ GO Saudagar berdasarkan korpus lokal.
3. **Ekstraksi JSON Terstruktur:** Mengubah teks bebas menjadi data pengiriman tervalidasi:
   - `nama_barang` (nama barang yang dikirim)
   - `nama_pengirim` (nama pengirim)
   - `alamat_pengirim` (alamat pengirim)
   - `nama_penerima` (nama orang yang dituju)
   - `alamat_tujuan` (alamat tujuan)
   - `no_telp_penerima` (nomor telepon penerima)
   Jika ada data yang belum lengkap, layanan mengembalikan `missing_fields` + `partial_items` agar bot menanyakan kekurangannya.
4. **Eskalasi & Scoring Risiko:** Menandai keluhan/permintaan khusus/barang berbahaya (`escalate = true`) serta menyediakan endpoint `POST /predict-risk` untuk penilaian tingkat risiko barang.
5. **Provider LLM (9Router + Fallback):** Menggunakan **9Router** (`NineRouterProvider`, OpenAI-compatible) sebagai provider utama jika `NINEROUTER_API_KEY` diisi, dengan fallback otomatis ke **Google Gemini API** atau **Groq API** saat terkena limit (`429`), timeout, atau gangguan upstream.

---

## 2. Struktur Direktori

```text
ai-service/
├── app/
│   ├── __init__.py
│   ├── main.py          # Aplikasi FastAPI, auth X-Internal-Key, error handler, dan endpoints
│   ├── config.py        # Konfigurasi environment variable (.env)
│   ├── schemas.py       # Skema Pydantic request/response (6 field pengiriman + risk)
│   ├── preprocess.py    # Normalisasi singkatan dan masking PII untuk log
│   ├── llm.py           # GeminiProvider, GroqProvider fallback, prompt sistem, validasi item
│   ├── rag.py           # Retriever TF-IDF ringan atas korpus markdown
│   ├── risk.py          # Baseline risk scorer untuk /predict-risk
│   └── corpus/          # Korpus RAG (regulasi KR, regulasi MY, FAQ GO Saudagar)
├── tests/
│   ├── data/
│   │   └── guardrail.json   # 12 skenario uji out-of-context
│   ├── test_api_chat.py     # Uji integrasi endpoint & guardrail
│   ├── test_llm_fallback.py # Uji fallback Gemini -> Groq
│   ├── test_preprocess.py   # Uji normalisasi teks & masking PII
│   ├── test_rag.py          # Uji retrieval korpus
│   └── test_schemas.py      # Uji validasi skema 6 field pengiriman & risk
├── .env.example
├── .gitignore
├── pytest.ini
└── requirements.txt
```

---

## 3. Setup & Menjalankan Secara Lokal (macOS, Windows, Linux)

### Prasyarat
- **Python 3.11+** (disarankan Python 3.11–3.13 atau terbaru; sudah diuji pada Python 3.15.2)
- `git` dan `pip`

### Langkah 1 — Masuk ke Folder & Buat Virtual Environment

#### macOS / Linux
```bash
cd ai-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### Windows (PowerShell)
```powershell
cd ai-service
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Jika PowerShell memblokir eksekusi skrip, jalankan terlebih dahulu: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`)*

#### Windows (Command Prompt / CMD)
```cmd
cd ai-service
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

---

### Langkah 2 — Konfigurasi Environment (`.env`)
Salin `.env.example` menjadi `.env`, lalu isi kredensial yang sesuai *(jangan pernah commit file `.env`)*:

#### macOS / Linux
```bash
cp .env.example .env
```

#### Windows (PowerShell / CMD)
```cmd
copy .env.example .env
```

Variabel utama di `.env`:
- `INTERNAL_API_KEY`: Kunci rahasia bersama antara Express Backend dan FastAPI (`X-Internal-Key`).
- `NINEROUTER_API_KEY`: API Key dari dashboard 9Router (jika diisi, otomatis dipakai sebagai provider LLM utama).
- `NINEROUTER_BASE_URL`: Endpoint OpenAI-compatible 9Router (default lokal: `http://localhost:20128/v1`).
- `NINEROUTER_MODEL`: Nama model/combo di 9Router (default: `gemini/gemini-2.5-flash`).
- `GEMINI_API_KEY` / `GROQ_API_KEY`: Opsional sebagai provider langsung atau cadangan (*fallback*) jika 9Router limit/error.
- `ML_MODEL_VERSION`: Versi model risiko (default `rf-v1`).

---

### Langkah 3 — Menjalankan Server

#### macOS / Linux
```bash
.venv/bin/uvicorn app.main:app --reload --port 8000
```

#### Windows (PowerShell / CMD, saat `.venv` aktif)
```cmd
uvicorn app.main:app --reload --port 8000
```

- Swagger UI (OpenAPI): `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

---

## 4. Ringkasan Endpoint & Autentikasi

Semua endpoint selain `/health` wajib menyertakan header:
```text
X-Internal-Key: <INTERNAL_API_KEY>
```

| Method | Endpoint | Auth | Fungsi |
|---|---|---|---|
| `GET` | `/health` | Tidak | Cek status layanan, LLM (`ok`/`degraded`), dan versi model ML |
| `POST` | `/chat` | `X-Internal-Key` | Guardrail, RAG Q&A, ekstraksi 6 field pengiriman, dan deteksi eskalasi |
| `POST` | `/extract` | `X-Internal-Key` | Ekstraksi teks bebas ke JSON (untuk evaluasi prompt/model) |
| `POST` | `/predict-risk` | `X-Internal-Key` | Prediksi tingkat risiko barang (`low`/`medium`/`high`) dan `risk_score` |

### Contoh Panggilan `POST /chat` (macOS / Linux / Git Bash)
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "X-Internal-Key: change-me-to-a-strong-random-key" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "6281234561234",
    "message": "Mau kirim Kimchi 1kg, pengirim Budi Santoso Jl. Sudirman No. 10 Jakarta, penerima Kim Min-jun Gangnam-gu Seoul Korea Selatan no hp +821012345678",
    "history": [],
    "pending_items": []
  }'
```

---

## 5. Preprocessing & RAG Korpus

### Preprocessing (`app/preprocess.py` & `app/risk.py`)
- **Normalisasi Teks (`normalize_text`):** Merapikan spasi dan memperluas singkatan umum (`brg` → `barang`, `almt` → `alamat`, `pngrm` → `pengirim`, `pnrm` → `penerima`) **tanpa menghapus nomor telepon** agar `no_telp_penerima` dapat diekstrak dengan utuh.
- **Masking PII untuk Log (`mask_pii`):** Helper untuk menyensor nomor HP (`+628...`, `08...`) menjadi `[PHONE]` saat menyimpan log atau membuat dataset anonim.
- **Pembentukan Fitur ML (`build_feature_text`):** Menggabungkan `nama_barang`, `kategori`, dan `negara_tujuan` dalam format huruf kecil untuk `TfidfVectorizer`.

Contoh hasil preprocessing:
| Fungsi | Input Sebelum | Output Sesudah |
|---|---|---|
| `normalize_text()` | `"mau kirim brg ke korea, almt tujuan Seoul, pnrm Budi"` | `"mau kirim barang ke korea, alamat tujuan Seoul, penerima Budi"` |
| `mask_pii()` | `"Hubungi +6281234561234"` | `"Hubungi [PHONE]"` |
| `build_feature_text()` | `("Baterai lithium cair", "Elektronik", "KR")` | `"baterai lithium cair elektronik kr"` |

### Korpus RAG (`app/corpus/`)
Menggunakan retriever TF-IDF ringan (`app/rag.py`) agar cold start cepat dan hemat memori saat deploy:
- `regulasi_korea.md` — Aturan barang terlarang/terbatas & makanan untuk koridor Korea Selatan (`KR`).
- `regulasi_malaysia.md` — Aturan barang terlarang/terbatas untuk koridor Malaysia (`MY`).
- `faq_go_saudagar.md` — Informasi koridor, estimasi pengiriman, dan alur pencatatan GO Saudagar.

---

## 6. Pengujian & Evaluasi

#### macOS / Linux
```bash
cd ai-service
.venv/bin/pytest --cov=app --cov-report=term-missing
```

#### Windows (PowerShell / CMD, saat `.venv` aktif)
```cmd
cd ai-service
pytest --cov=app --cov-report=term-missing
```

Hasil pengujian lokal terakhir (`pytest --cov=app --cov-report=term-missing`):
- **60 passed, 0 failed** (`85%` coverage)
- **12 skenario guardrail `out_of_context`** tersedia di `tests/data/guardrail.json` (Kuliner, Politik, Pemrograman, Medis, Finansial, Obrolan umum, Manipulasi prompt, Pembocoran prompt, Olahraga, Hiburan, Akademik, Cuaca).

### Tabel Perbandingan Model Intent Classifier (`POST /chat` Hybrid — Main Quest D4 & D19)
Dilatih menggunakan notebook [train_intent_model.ipynb](file:///Users/dzeo/Downloads/asah/notebooks/train_intent_model.ipynb) pada **360 baris** kalimat unik beragam (tanpa duplikasi template) untuk 6 kelas (`order`, `faq`, `escalation`, `out_of_context`, `greeting`, `other`):

| Model | Versi | Train Macro-F1 | Test Macro-F1 | Overfit Gap | 5-Fold CV Macro-F1 | Status |
|---|---|---|---|---|---|---|
| **LogisticRegression** | `intent-lr-v1` | `0.9827` | **`0.9588`** | **`0.0239`** | `0.9031 ± 0.0261` | **Dipilih** |
| MultinomialNB | `intent-nb-v1` | `0.9827` | `0.9304` | `0.0523` | `0.9194 ± 0.0164` | Kandidat |
| RandomForest | `intent-rf-v1` | `0.9616` | `0.8046` | `0.1570` | `0.8186 ± 0.0413` | Kandidat |

Alur Hybrid di `POST /chat` ([main.py](file:///Users/dzeo/Downloads/asah/ai-service/app/main.py) + [intent.py](file:///Users/dzeo/Downloads/asah/ai-service/app/intent.py)):
- `out_of_context` & `greeting` dengan confidence `≥ 0.40` langsung ditangani instan oleh model lokal (hemat kuota LLM).
- `order`, `faq`, `escalation`, pesan dengan `pending_items` aktif, atau confidence `< 0.40` diteruskan ke LLM (`9Router` / Gemini / Groq) agar balasan tetap natural, kontekstual (RAG), dan akurat mengekstrak 6 field pengiriman.

### Tabel Perbandingan Model ML Deteksi Barang Terlarang (`POST /predict-risk`)
Dilatih menggunakan notebook [train_risk_model.ipynb](file:///Users/dzeo/Downloads/asah/notebooks/train_risk_model.ipynb) (Jupyter / Google Colab) pada **1.560 baris** dataset mengacu regulasi nyata KCS/APQA, JKDM/NPRA, IATA DGR, serta daftar kurir DHL/FedEx/Pos Indonesia (`train=1.248`, `test=312`, *stratified split*):

| Model | Versi | F1-Score | Overfit Gap | 5-Fold CV F1 | Precision | Recall (Berbahaya) | ROC-AUC | Status |
|---|---|---|---|---|---|---|---|---|
| **LogisticRegression** | `lr-v1` | **0.9932** | **0.0009** | `0.9878 ± 0.0059` | 0.9932 | 0.9932 | 0.9992 | **Dipilih** |
| MultinomialNB | `nb-v1` | 0.9932 | 0.0000 | `0.9912 ± 0.0046` | 0.9932 | 0.9932 | 0.9998 | Kandidat |
| RandomForest | `rf-v1` | 0.9795 | 0.0095 | `0.9723 ± 0.0080` | 0.9862 | 0.9728 | 0.9971 | Kandidat |

Untuk melatih ulang model setelah menambah data di `../data/dataset_barang_terlarang.csv`, jalankan notebook `../notebooks/train_risk_model.ipynb` (di Jupyter atau Google Colab) lalu simpan hasil `risk_model.joblib` dan `model_meta.json` ke `ai-service/app/models/`.

### Tabel Perbandingan Model / Prompt LLM (`POST /chat`)
| Konfigurasi | JSON Valid (%) | Akurasi Field (%) | Rata-rata Latensi (ms) | Catatan |
|---|---|---|---|---|
| Gemini (`gemini-2.5-flash`) | *belum diuji live* | *belum diuji live* | *belum diuji live* | Provider utama (structured output) |
| Groq (`llama-3.3-70b-versatile`) | *belum diuji live* | *belum diuji live* | *belum diuji live* | Provider cadangan (fallback) |

---

## 7. Sumber Data, API, Pustaka, dan Artefak Model

| Kategori | Nama / Sumber | Fungsi & Keterangan |
|---|---|---|
| **Dataset Barang Terlarang** | `data/dataset_barang_terlarang.csv` (1.560 baris, kurasi anonim) | Pelatihan model klasifikasi risiko barang; tanpa data pribadi pelanggan |
| **Dataset Intent** | `data/dataset_intent.csv` (360 baris, kurasi anonim) | Pelatihan model klasifikasi 6 intent pesan WhatsApp; tanpa data pribadi pelanggan |
| **Sumber Regulasi Publik** | Korea Customs Service (KCS) & APQA, Jabatan Kastam Diraja Malaysia (JKDM) & NPRA, IATA Dangerous Goods Regulations (DGR), daftar barang terlarang DHL/FedEx/Pos Indonesia | Acuan pelabelan dataset dan korpus RAG (`app/corpus/`) |
| **API LLM** | Google Gemini API (`google-genai`), Groq API (`groq`), dan 9Router (gateway lokal saat development) | Q&A RAG, ekstraksi 6 field pengiriman, dan fallback otomatis |
| **Pustaka Python** | `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `scikit-learn`, `joblib`, `httpx`, `pytest`, `pytest-cov` | Web serving, validasi skema, pelatihan/inferensi ML, dan pengujian |
| **Data Pribadi Pelanggan** | Tidak digunakan dalam dataset maupun repositori | Nomor HP hanya diproses sementara saat request dan tidak disimpan di repositori |

### Tautan Unduh Model (Google Drive)
- `intent_model.joblib` & `risk_model.joblib`: *(tambahkan tautan Google Drive dengan akses lihat & unduh untuk `capstone@student.devacademy.id` sebelum pengumpulan akhir)*

