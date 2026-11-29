# GO Saudagar — AI & ML Service (`ai-service`)

Layanan inferensi berbasis **FastAPI (Python)** untuk proyek capstone **GO Saudagar (A26-CS043)** pada koridor pengiriman utama **Indonesia → Korea Selatan (`KR`)** dan **Indonesia → Malaysia (`MY`)**.

---

## 1. Masalah & Tujuan Layanan

Admin GO Saudagar sebelumnya menginput rincian pengiriman pelanggan dan memeriksa kelayakan kepabeanan secara manual, yang lambat dan berisiko meloloskan barang terlarang/berbahaya.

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

### Preprocessing (`app/preprocess.py`)
- **Normalisasi Teks (`normalize_text`):** Merapikan spasi dan memperluas singkatan umum (`brg` → `barang`, `almt` → `alamat`, `pngrm` → `pengirim`, `pnrm` → `penerima`) **tanpa menghapus nomor telepon** agar `no_telp_penerima` dapat diekstrak dengan utuh.
- **Masking PII untuk Log (`mask_pii`):** Helper untuk menyensor nomor HP (`+628...`, `08...`) menjadi `[PHONE]` saat menyimpan log atau membuat dataset anonim.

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

Hasil pengujian lokal terakhir (menggunakan stub `LLMProvider` untuk endpoint `/chat` dan `/extract`):
- **39 passed, 0 failed** (`83%` coverage)
- **12 skenario guardrail `out_of_context`** tersedia di `tests/data/guardrail.json` (Kuliner, Politik, Pemrograman, Medis, Finansial, Obrolan umum, Manipulasi prompt, Pembocoran prompt, Olahraga, Hiburan, Akademik, Cuaca).

### Tabel Perbandingan Model / Prompt *(diisi saat evaluasi live dengan API Key)*
| Konfigurasi | JSON Valid (%) | Akurasi Field (%) | Rata-rata Latensi (ms) | Catatan |
|---|---|---|---|---|
| Gemini (`gemini-2.5-flash`) | *belum diuji live* | *belum diuji live* | *belum diuji live* | Provider utama (structured output) |
| Groq (`llama-3.3-70b-versatile`) | *belum diuji live* | *belum diuji live* | *belum diuji live* | Provider cadangan (fallback) |
