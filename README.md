# GO Saudagar — AI & ML Service (`ai-service`)

Layanan inferensi berbasis **FastAPI (Python)** untuk proyek capstone **GO Saudagar (A26-CS043)** pada koridor pengiriman utama **Indonesia → Korea Selatan (`KR`)** dan **Indonesia → Malaysia (`MY`)**.

---

## 1. Masalah & Tujuan Layanan

Admin GO Saudagar sebelumnya menginput rincian barang kiriman pelanggan dan memeriksa kelayakan kepabeanan secara manual, yang lambat dan berisiko meloloskan barang terlarang/berbahaya.

Layanan `ai-service` bertugas memproses pesan teks pelanggan WhatsApp (yang diteruskan oleh Backend Express.js) untuk:
1. **Guardrail:** Menolak pertanyaan di luar topik jastip/kargo secara sopan (`out_of_context`).
2. **RAG Q&A:** Menjawab pertanyaan regulasi negara tujuan (`KR`/`MY`) dan FAQ GO Saudagar berdasarkan korpus lokal.
3. **Ekstraksi JSON Terstruktur:** Mengubah teks bebas menjadi item tervalidasi (`nama_barang`, `kategori`, `jumlah`, `satuan`, `estimasi_nilai`), atau mengembalikan `missing_fields` + `partial_items` jika data belum lengkap.
4. **Eskalasi & Scoring Risiko:** Menandai keluhan/permintaan khusus/barang berbahaya (`escalate = true`) serta menyediakan endpoint `POST /predict-risk` untuk penilaian tingkat risiko barang.
5. **Fallback LLM:** Menggunakan **Google Gemini API** sebagai provider utama dan otomatis beralih ke **Groq API** saat terkena limit (`429`), timeout, atau gangguan upstream.

---

## 2. Struktur Direktori

```text
ai-service/
├── app/
│   ├── __init__.py
│   ├── main.py          # Aplikasi FastAPI, auth X-Internal-Key, error handler, dan endpoints
│   ├── config.py        # Konfigurasi environment variable (.env)
│   ├── schemas.py       # Skema Pydantic request/response sesuai API Contract
│   ├── preprocess.py    # Normalisasi nominal (rb/jt), singkatan, satuan, dan masking PII
│   ├── llm.py           # GeminiProvider, GroqProvider fallback, prompt sistem, validasi item
│   ├── rag.py           # Retriever TF-IDF ringan atas korpus markdown
│   ├── risk.py          # Baseline risk scorer untuk /predict-risk
│   └── corpus/          # Korpus RAG (regulasi KR, regulasi MY, FAQ GO Saudagar)
├── tests/
│   ├── data/
│   │   └── guardrail.json   # 12 skenario uji out-of-context
│   ├── test_api_chat.py     # Uji integrasi endpoint & guardrail
│   ├── test_llm_fallback.py # Uji fallback Gemini -> Groq
│   ├── test_preprocess.py   # Uji normalisasi teks, satuan, dan masking PII
│   ├── test_rag.py          # Uji retrieval korpus
│   └── test_schemas.py      # Uji validasi skema API Contract
├── .env.example
├── pytest.ini
└── requirements.txt
```

---

## 3. Setup & Menjalankan Secara Lokal

### Prasyarat
- Python 3.11+ (diuji pada Python 3.15.2)

### Langkah Instalasi
```bash
cd ai-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Konfigurasi Environment
Salin `.env.example` menjadi `.env`, lalu isi kredensial yang sesuai (jangan pernah commit file `.env`):
```bash
cp .env.example .env
```

Variabel utama di `.env`:
- `INTERNAL_API_KEY`: Kunci rahasia bersama antara Express Backend dan FastAPI (`X-Internal-Key`).
- `GEMINI_API_KEY`: API Key Google AI Studio (provider LLM utama).
- `GEMINI_MODEL`: Default `gemini-2.5-flash`.
- `GROQ_API_KEY`: API Key Groq (provider LLM cadangan/fallback).
- `GROQ_MODEL`: Default `llama-3.3-70b-versatile`.
- `ML_MODEL_VERSION`: Versi model risiko (default `rf-v1`).

### Menjalankan Server
```bash
.venv/bin/uvicorn app.main:app --reload --port 8000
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
| `POST` | `/chat` | `X-Internal-Key` | Guardrail, RAG Q&A, ekstraksi barang, dan deteksi eskalasi |
| `POST` | `/extract` | `X-Internal-Key` | Ekstraksi teks bebas ke JSON (untuk evaluasi prompt/model) |
| `POST` | `/predict-risk` | `X-Internal-Key` | Prediksi tingkat risiko barang (`low`/`medium`/`high`) dan `risk_score` |

### Contoh Panggilan `POST /chat`
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "X-Internal-Key: change-me-to-a-strong-random-key" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "6281234561234",
    "message": "mau kirim kimchi 3 pcs kira2 450rb ke Korea",
    "history": [],
    "pending_items": []
  }'
```

---

## 5. Preprocessing & RAG Korpus

### Preprocessing (`app/preprocess.py`)
- **Masking PII (`mask_pii`):** Menyensor nomor telepon Indonesia (`+628...`, `08...`) menjadi `[PHONE]` sebelum dikirim ke LLM.
- **Normalisasi Nominal:** Mengubah singkatan seperti `450rb` → `450000`, `1,5jt` → `1500000`, `Rp 450.000` → `450000`.
- **Normalisasi Satuan (`normalize_unit`):** Memetakan `biji`/`buah` → `pcs`, `kilo`/`kilogram` → `kg`, `dus`/`kardus`/`kotak` → `box`, `psg` → `pasang`, lainnya → `lainnya`.

### Korpus RAG (`app/corpus/`)
Menggunakan retriever TF-IDF ringan (`app/rag.py`) agar cold start cepat dan hemat memori saat deploy:
- `regulasi_korea.md` — Aturan barang terlarang/terbatas & makanan untuk koridor Korea Selatan (`KR`).
- `regulasi_malaysia.md` — Aturan barang terlarang/terbatas untuk koridor Malaysia (`MY`).
- `faq_go_saudagar.md` — Informasi koridor, estimasi pengiriman, dan alur pencatatan GO Saudagar.

---

## 6. Pengujian & Evaluasi

Jalankan seluruh unit & integration test beserta laporan coverage:
```bash
cd ai-service
.venv/bin/pytest --cov=app --cov-report=term-missing
```

Hasil pengujian lokal terakhir (menggunakan stub `LLMProvider` untuk endpoint `/chat` dan `/extract`):
- **54 passed, 0 failed** (`84%` coverage)
- **12 skenario guardrail `out_of_context`** tersedia di `tests/data/guardrail.json` (Kuliner, Politik, Pemrograman, Medis, Finansial, Obrolan umum, Manipulasi prompt, Pembocoran prompt, Olahraga, Hiburan, Akademik, Cuaca).

### Tabel Perbandingan Model / Prompt *(diisi saat evaluasi live dengan API Key)*
| Konfigurasi | JSON Valid (%) | Akurasi Field (%) | Rata-rata Latensi (ms) | Catatan |
|---|---|---|---|---|
| Gemini (`gemini-2.5-flash`) | *belum diuji live* | *belum diuji live* | *belum diuji live* | Provider utama (structured output) |
| Groq (`llama-3.3-70b-versatile`) | *belum diuji live* | *belum diuji live* | *belum diuji live* | Provider cadangan (fallback) |
