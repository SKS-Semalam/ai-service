# GO Saudagar — AI & ML Service (`ai-service`)

Layanan inferensi berbasis **FastAPI (Python)** untuk proyek capstone **GO Saudagar (A26-CS043)** pada koridor pengiriman utama **Indonesia → Korea Selatan (`KR`)** dan **Indonesia → Malaysia (`MY`)**.

---

## 1. Masalah & Tujuan Layanan

Admin GO Saudagar sebelumnya menginput rincian pengiriman pelanggan dan memeriksa kelayakan kepabeanan secara manual, yang lambat dan berisiko meloloskan barang terlarang/berbahaya.

Layanan `ai-service` memproses pesan teks pelanggan WhatsApp (yang diteruskan oleh Backend Express.js) menggunakan arsitektur **Hybrid ML Intent Classifier (`intent-v6`) + RAG + LLM (9Router & Fallback)**:
1. **Klasifikasi Intent & Routing Hybrid (`intent-v6`):** Model `LinearSVC_Calibrated_Tuned` (`scikit-learn==1.7.2`) mengklasifikasikan pesan ke 6 intent kontrak (`order`, `faq`, `escalation`, `out_of_context`, `greeting`, `other`). Salam (`greeting`) dan topik di luar layanan (`out_of_context`) yang lolos ambang kalibrasi OOF (`bypass_llm_threshold = 0.60`, *margin gate* `>= 0.15`, bukan pesan majemuk, dan tidak ada `pending_items`) dijawab secara deterministik tanpa memanggil LLM.
2. **Guardrail & Proteksi *State Guard*:** Menolak pertanyaan di luar topik (`out_of_context`) dan *prompt injection* secara sopan, serta menjaga konteks draf aktif (`pending_items`) dengan *escape hatch* pembatalan/komplain.
3. **RAG Q&A:** Menjawab pertanyaan regulasi negara tujuan (`KR`/`MY`) dan FAQ GO Saudagar berdasarkan korpus lokal.
4. **Ekstraksi JSON Terstruktur:** Mengubah teks bebas (dengan nomor telepon mentah yang dipertahankan oleh `normalize_text`) menjadi data pengiriman tervalidasi:
   - `nama_barang` (nama barang yang dikirim)
   - `nama_pengirim` (nama pengirim)
   - `alamat_pengirim` (alamat pengirim)
   - `nama_penerima` (nama orang yang dituju)
   - `alamat_tujuan` (alamat tujuan)
   - `no_telp_penerima` (nomor telepon penerima)
   Jika ada data yang belum lengkap atau gagal validasi, layanan mengembalikan `missing_fields` + `partial_items` agar bot menanyakan kekurangannya.
5. **Eskalasi & Scoring Risiko:** Menandai keluhan/permintaan khusus/barang berbahaya (`escalate = true`) serta menyediakan endpoint `POST /predict-risk` untuk penilaian tingkat risiko barang (`risk_model.joblib`).
6. **Provider LLM (9Router + Cosmos + Gemini, Groq Opsional):** Menggunakan **9Router** (`NineRouterProvider`, OpenAI-compatible) sebagai provider utama jika `NINEROUTER_API_KEY` diisi, dengan rantai fallback otomatis ke **Cosmos API** (`CosmosProvider`, `deepseek-v4-flash`), **Google Gemini API**, dan opsional **Groq API** (dilewati otomatis bila `GROQ_API_KEY` kosong/dinonaktifkan) saat terkena limit (`429`), timeout, atau gangguan upstream.

---

## 2. Struktur Direktori

```text
ai-service/
├── app/
│   ├── __init__.py
│   ├── main.py          # Aplikasi FastAPI, auth X-Internal-Key, hybrid routing, & endpoints
│   ├── monitoring.py    # Telemetry in-memory thread-safe (/metrics: p50/p95 latensi, bypass & drift)
│   ├── config.py        # Konfigurasi environment variable (.env)
│   ├── schemas.py       # Skema Pydantic request/response (6 field pengiriman, intent, & risk)
│   ├── preprocess.py    # Dual-path: normalize_text() untuk LLM, preprocess_for_intent() untuk intent-v6, & mask_pii()
│   ├── intent.py        # Loader intent-v6 (SHA-256 verified), pure ML inference, State Guard, & hybrid router
│   ├── llm.py           # NineRouterProvider, CosmosProvider, GeminiProvider, GroqProvider, prompt v2, & rekonsiliasi
│   ├── rag.py           # Retriever TF-IDF ringan dengan isolasi koridor KR/MY
│   ├── risk.py          # Hybrid risk scorer untuk /predict-risk
│   ├── models/
│   │   ├── intent_model.joblib       # Artefak model intent-v6 (LinearSVC_Calibrated_Tuned)
│   │   ├── intent_model.sha256       # Checksum SHA-256 intent_model.joblib
│   │   ├── risk_model.joblib         # Artefak model risiko barang (HistGradientBoosting-ds)
│   │   └── risk_model_lr_v1.joblib   # Artefak model risiko baseline
│   └── corpus/          # Korpus RAG (regulasi KR, regulasi MY, FAQ GO Saudagar)
├── scripts/
│   ├── eval_rag.py           # Evaluasi deterministik retriever RAG (27 kasus pada 7 slice)
│   └── test_chat_faq_live.py # Uji live end-to-end /predict-intent, /chat, & /metrics
├── tests/
│   ├── data/
│   │   ├── guardrail.json      # 12 skenario uji out-of-context
│   │   └── rag_eval_cases.json # 27 skenario evaluasi RAG
│   ├── test_api_chat.py          # Uji integrasi endpoint & guardrail
│   ├── test_intent_hybrid.py     # Uji intent-v6, /predict-intent, /health, & hybrid routing /chat
│   ├── test_llm_fallback.py      # Uji fallback 9Router -> Cosmos -> Gemini (Groq opsional)
│   ├── test_monitoring.py        # Uji telemetry /metrics, drift confidence, & rekonsiliasi
│   ├── test_preprocess.py        # Uji normalisasi teks & masking PII
│   ├── test_preprocess_parity.py # Uji golden parity preprocessing dengan model_intent
│   ├── test_rag.py               # Uji retrieval korpus
│   ├── test_risk_model.py        # Uji model prediksi risiko barang
│   └── test_schemas.py           # Uji validasi skema 6 field pengiriman & risk
├── .env.example
├── .gitignore
├── pytest.ini
└── requirements.txt
```

---

## 3. Setup & Menjalankan Secara Lokal (macOS, Windows, Linux)

### Prasyarat
- **Python 3.11+** (disarankan **Python 3.12** dengan `scikit-learn==1.7.2` agar identik dengan pipeline pelatihan `model_intent`)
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

---

### Langkah 2 — Konfigurasi Environment (`.env`)
Salin `.env.example` menjadi `.env`, lalu isi kredensial yang sesuai *(jangan pernah commit file `.env`)*:

```bash
cp .env.example .env   # Windows: copy .env.example .env
```

Variabel utama di `.env`:
- `INTERNAL_API_KEY`: Kunci rahasia bersama antara Express Backend dan FastAPI (`X-Internal-Key`).
- `NINEROUTER_API_KEY`: API Key dari dashboard 9Router (jika diisi, otomatis dipakai sebagai provider LLM utama).
- `NINEROUTER_BASE_URL`: Endpoint OpenAI-compatible 9Router (default lokal: `http://localhost:20128/v1`).
- `NINEROUTER_MODEL`: Nama model/combo di 9Router (default: `gemini/gemini-2.5-flash`).
- `COSMOS_API_KEY`: API Key Cosmos API (cadangan / provider OpenAI-compatible DeepSeek).
- `COSMOS_BASE_URL`: Endpoint Cosmos API (default: `https://api.cosmosin.io/v1`).
- `COSMOS_MODEL` *(atau alias `DEEPSEEK_MODEL`)*: Nama model DeepSeek di Cosmos API (default: `deepseek-v4-flash`).
- `GEMINI_API_KEY` / `GROQ_API_KEY`: Opsional sebagai provider langsung atau cadangan (*fallback*); `GROQ_API_KEY` dapat dikomentari/dikosongkan untuk melewati Groq.
- `ML_MODEL_VERSION`: Versi model risiko (default `rf-v1`).
- `INTENT_MODEL_SHA256`: Opsional override checksum SHA-256 untuk `app/models/intent_model.joblib`.

---

### Langkah 3 — Menjalankan Server

```bash
uvicorn app.main:app --reload --port 8000
```

- Swagger UI (OpenAPI): `http://localhost:8000/docs`
- Health & Readiness Check: `GET http://localhost:8000/health` (mengembalikan `status`, `readiness`, `llm`, `ml_model`, `model_version`, `intent_model`, dan `intent_model_version`)

---

## 4. Ringkasan Endpoint & Autentikasi

Semua endpoint selain `/health` wajib menyertakan header:
```text
X-Internal-Key: <INTERNAL_API_KEY>
```

| Method | Endpoint | Auth | Fungsi |
|---|---|---|---|
| `GET` | `/health` | Tidak | Cek status layanan, LLM (`ok`/`degraded`), `risk_model`, dan `intent-v6` |
| `GET` | `/metrics` | `X-Internal-Key` | Telemetry latensi `p50`/`p95`, `bypass_rate_pct`, & sinyal drift confidence (`< 0,55`) |
| `POST` | `/chat` | `X-Internal-Key` | Hybrid ML intent routing, guardrail, RAG Q&A, ekstraksi 6 field, dan rekonsiliasi eskalasi |
| `POST` | `/predict-intent` | `X-Internal-Key` | Prediksi intent ML `intent-v6`, probabilitas 6 kelas, & keputusan routing hybrid |
| `POST` | `/extract` | `X-Internal-Key` | Ekstraksi teks bebas ke JSON (untuk evaluasi prompt/model) |
| `POST` | `/predict-risk` | `X-Internal-Key` | Prediksi tingkat risiko barang (`low`/`medium`/`high`) dan `risk_score` |

### Contoh Panggilan `POST /predict-intent`
```bash
curl -X POST "http://localhost:8000/predict-intent" \
  -H "X-Internal-Key: change-me-to-a-strong-random-key" \
  -H "Content-Type: application/json" \
  -d '{"message": "halo kak", "pending_items": []}'
```

---

## 5. Preprocessing Dual-Path & RAG Korpus

### Preprocessing (`app/preprocess.py`)
- **`normalize_text` (Jalur LLM):** Merapikan spasi dan memperluas singkatan umum (`brg` → `barang`, `almt` → `alamat`, `pngrm` → `pengirim`, `pnrm` → `penerima`) **tanpa menghapus nomor telepon** agar `no_telp_penerima` dapat diekstrak dengan utuh.
- **`preprocess_for_intent` (Jalur `intent-v6`):** Identik dengan `model_intent/src/preprocess.py` (`NFKC` + hapus *zero-width*, proteksi placeholder resi dummy STIF, masking `<email>`/`<telp>` untuk ID/KR/MY tanpa menyensor resi 12 digit, reduksi huruf berulang, normalisasi uang anti-overflow `450rb`/`1,5jt`, pemisahan angka–satuan, kamus slang WA terkurasi, dan mempertahankan stopword).
- **`mask_pii`:** Helper untuk menyensor nomor telepon (`[PHONE]`) dan email (`[EMAIL]`) saat logging/anonimisasi.

### Korpus RAG (`app/corpus/`)
Menggunakan retriever TF-IDF ringan (`app/rag.py`):
- `regulasi_korea.md` — Aturan barang terlarang/terbatas & makanan untuk koridor Korea Selatan (`KR`).
- `regulasi_malaysia.md` — Aturan barang terlarang/terbatas untuk koridor Malaysia (`MY`).
- `faq_go_saudagar.md` — Informasi koridor, estimasi pengiriman, dan alur pencatatan GO Saudagar.

---

## 6. Model Intent (`intent-v6`) & Pengujian

Artefak `app/models/intent_model.joblib` berasal dari `model_intent` (`LinearSVC_Calibrated_Tuned`, `scikit-learn==1.7.2`, `708` baris dataset gabungan bersih `2,17:1`, ukuran `1.504,0 KB`):
- **Hold-out Test (`n = 152`):** `Macro-F1 = 0,9185`, `Weighted-F1 = 0,9141`, `Accuracy = 91,45%`, `Log-Loss = 0,3508`, `ECE = 0,1252` (`greeting Recall = 96,00%`, `out_of_context F1 = 0,9434`).
- **Kalibrasi OOF (`n = 556`):** `OOF Macro-F1 = 0,9102`, `OOF Log-Loss = 0,3737`, `OOF ECE = 0,1414`, dengan ambang `bypass_llm_threshold = 0,60` dan `route_specialist_threshold = 0,45`.

### Menjalankan Suite Uji

```powershell
cd ai-service
pytest -v --cov=app --cov-report=term-missing
```
