# GO Saudagar — AI & ML Service (`ai-service`)

Layanan inferensi berbasis **FastAPI (Python)** untuk sistem chatbot WhatsApp dan validasi barang kiriman **GO Saudagar** pada koridor pengiriman **Indonesia → Korea Selatan (`KR`)** dan **Indonesia → Malaysia (`MY`)**.

---

## 1. Masalah, Pengguna Sasaran, & Tujuan Layanan

**Pengguna sasaran:**
- **Admin GO Saudagar:** memeriksa, memvalidasi, dan mengekspor manifes barang kiriman di dasbor web.
- **Pelanggan (diaspora Indonesia & klien UMKM):** berinteraksi langsung via WhatsApp untuk tanya-jawab pengiriman dan mencatat pesanan.

Sebelumnya, Admin GO Saudagar mencatat rincian pengiriman pelanggan dan memeriksa kelayakan kepabeanan secara manual (menyalin chat WhatsApp satu per satu ke spreadsheet), yang lambat dan berisiko meloloskan barang terlarang atau berbahaya.

Layanan `ai-service` memproses pesan teks pelanggan WhatsApp (yang diteruskan oleh Backend Express.js) untuk:
1. **Routing Intent & Guardrail Cepat (`intent-v2`):** Mengklasifikasikan niat pesan secara lokal di CPU (`greeting`, `out_of_context`, `faq`, `order`, `escalation`, `other`). Sapaan dan pertanyaan di luar konteks langsung dijawab lokal tanpa memanggil LLM.
2. **RAG Q&A:** Menjawab pertanyaan regulasi negara tujuan (`KR`/`MY`) dan FAQ GO Saudagar berdasarkan korpus markdown lokal.
3. **Ekstraksi JSON Terstruktur & Memori Sesi:** Mengubah chat bebas menjadi data pengiriman tervalidasi dengan gaya bahasa CS WhatsApp yang natural dan kontekstual:
   - **10 field wajib:** `nama_barang`, `kategori`, `jumlah`, `satuan`, `negara_tujuan` (`KR`/`MY`), `nama_pengirim`, `alamat_pengirim`, `nama_penerima`, `alamat_tujuan` (mendukung teks Latin, Melayu, maupun Hangul Korea), dan `no_telp_penerima`.
   - **Field opsional** (diisi hanya jika disebutkan pelanggan, tidak perlu ditanyakan): `estimasi_nilai`, `berat_kg`, `no_telp_pengirim`, `kode_pos_penerima`, `pccc`, dan `brand_info`.
   Jika ada data wajib yang belum lengkap, layanan mengembalikan `missing_fields` + `partial_items` dan menyimpannya ke storage sesi lokal (`SQLite`) agar percakapan multi-turn berlanjut otomatis.
4. **Auto-Push Order ke Back-End (`Outbox Pattern`):** Ketika seluruh field wajib sudah lengkap, `ai-service` menyimpan order ke `order_outbox` lalu otomatis mengirimkannya ke endpoint Express Back-End (`POST {BACKEND_API_URL}{BACKEND_ORDER_ENDPOINT}`). Jika Back-End sedang offline, order tetap aman mengantre untuk di-retry.
5. **Eskalasi & Prediksi Risiko Barang (`POST /predict-risk`):** Menandai keluhan/permintaan khusus/barang berbahaya (`escalate = true`) dan menilai tingkat risiko barang menggunakan model hibrida (`HistGradientBoosting` + guardrail regulasi).
6. **Failover LLM 3-Lapis:** Menggunakan **9Router** (`NineRouterProvider`, OpenAI-compatible) sebagai provider utama, dengan fallback berantai otomatis ke **Google Gemini API** (`gemini-3.5-flash-lite`) dan **Groq API** (`openai/gpt-oss-20b`) saat terjadi limit (`429`), timeout, atau gangguan upstream.

---

## 2. Struktur Direktori

```text
ai-service/
├── app/
│   ├── __init__.py
│   ├── main.py          # Aplikasi FastAPI, auth X-Internal-Key, error handler, dan endpoints
│   ├── config.py        # Konfigurasi environment variable (.env)
│   ├── schemas.py       # Skema Pydantic request/response (field pengiriman wajib/opsional + risk)
│   ├── preprocess.py    # Normalisasi singkatan untuk LLM dan masking PII untuk log
│   ├── intent.py        # Loader intent-v2 (SHA-256 verified) + preprocessing & threshold routing
│   ├── llm.py           # LLMRouter 3-lapis (9Router -> Gemini -> Groq), prompt sistem, validasi JSON
│   ├── rag.py           # Retriever TF-IDF ringan atas korpus markdown
│   ├── risk.py          # Pipeline hibrida DS (HistGradientBoosting + guardrail regulasi)
│   ├── storage.py       # SQLite storage (chat_sessions, chat_logs PII-masked, order_outbox)
│   ├── backend_client.py# HTTP client (httpx) untuk push & retry order ke Express Back-End
│   ├── corpus/          # Korpus RAG (regulasi KR, regulasi MY, FAQ GO Saudagar)
│   └── models/          # Artefak model (intent_model.joblib, .sha256, intent_metrics.json, risk_model.joblib, model_meta.json)
├── tests/
│   ├── data/
│   │   └── guardrail.json                # 12 skenario uji out-of-context
│   ├── test_api_chat.py                  # Uji integrasi endpoint & guardrail
│   ├── test_intent_model.py              # Uji model intent 6 kelas & jalur hybrid
│   ├── test_intent_v2_integration.py     # Uji paritas preprocessing, robustness, & grounding intent-v2
│   ├── test_llm_fallback.py              # Uji parsing 9Router & rantai fallback 3-lapis
│   ├── test_preprocess.py                # Uji normalisasi teks & masking PII
│   ├── test_rag.py                       # Uji retrieval korpus
│   ├── test_risk_model.py                # Uji model risiko DS & guardrail
│   ├── test_schemas.py                   # Uji validasi skema 6 field pengiriman & risk
│   └── test_storage_and_backend.py       # Uji SQLite session, PII log, & outbox sync ke Back-End
├── .env.example
├── .gitignore
├── Dockerfile
├── pytest.ini
└── requirements.txt
```

---

## 3. Setup & Menjalankan Secara Lokal (macOS, Windows, Linux)

### Prasyarat
- **Python 3.11+** (teruji pada Python 3.12.10)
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
.\.venv\Scripts\Activate.ps1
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

```bash
cp .env.example .env    # Windows CMD: copy .env.example .env
```

Variabel utama di `.env`:
- `INTERNAL_API_KEY`: Kunci rahasia bersama antara Express Backend dan FastAPI (`X-Internal-Key`).
- `NINEROUTER_API_KEY`: API Key 9Router (jika diisi, otomatis dipakai sebagai provider LLM utama).
- `NINEROUTER_BASE_URL`: Endpoint OpenAI-compatible 9Router (default lokal: `http://localhost:20128/v1`).
- `NINEROUTER_MODEL`: Nama model/combo di 9Router (mis. `ag/gemini-4-hydrogen-low` atau `gemini/gemini-2.5-flash`).
- `GEMINI_API_KEY` / `GEMINI_MODEL`: Provider langsung atau cadangan lapis ke-2 (default: `gemini-3.5-flash-lite`).
- `GROQ_API_KEY` / `GROQ_MODEL`: Provider cadangan lapis ke-3 (default: `openai/gpt-oss-20b`).
- `ML_MODEL_VERSION`: Fallback label versi model risiko.
- `STORAGE_DB_PATH`: Lokasi file SQLite lokal untuk `chat_sessions`, `chat_logs`, dan `order_outbox` (default: `data/ai_service.db`, otomatis dibuat saat startup). *Catatan: pada cloud free tier seperti Render tanpa persistent disk, file SQLite lokal bersifat ephemeral dan akan ter-reset saat container restart.*
- `BACKEND_API_URL`: Base URL Express Back-End (mis. `http://localhost:3000`). Jika dikosongkan, order tetap aman tersimpan di `order_outbox` dengan status `pending`.
- `BACKEND_ORDER_ENDPOINT`: Path endpoint pembuatan order di Back-End (default: `/api/v1/orders`).
- `BACKEND_API_KEY`: Kunci rahasia yang dikirim `ai-service` lewat header `X-Internal-Key` saat menembak endpoint Back-End.

---

### Langkah 3 — Menjalankan Server

```bash
# macOS / Linux
.venv/bin/uvicorn app.main:app --reload --port 8000

# Windows (saat .venv aktif)
uvicorn app.main:app --reload --port 8000
```

- Swagger UI (OpenAPI): `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

### Menjalankan via Docker Compose (dari root repositori)
Jika menjalankan `ai-service` bersama `be-service` lewat [docker-compose.yml](../docker-compose.yml):
```bash
docker compose up -d --build ai-service
```
Container mengekspos port `8000` ke port host **`8083`** (`http://localhost:8083/health`), terhubung dalam network `saudagar-network`, dan menyimpan SQLite di volume `ai_service_data:/app/data`.

---

## 4. Ringkasan Endpoint & Autentikasi

Semua endpoint selain `/health` wajib menyertakan header:
```text
X-Internal-Key: <INTERNAL_API_KEY>
```

| Method | Endpoint | Auth | Fungsi |
|---|---|---|---|
| `GET` | `/health` | Tidak | Cek status layanan, LLM, model ML, storage, dan status `backend_sync` |
| `POST` | `/chat` | `X-Internal-Key` | Routing intent hybrid, memori sesi otomatis, RAG Q&A, ekstraksi data pengiriman, & auto-push order |
| `POST` | `/extract` | `X-Internal-Key` | Ekstraksi teks bebas ke JSON data pengiriman |
| `POST` | `/predict-risk` | `X-Internal-Key` | Prediksi risiko barang (`low`/`medium`/`high` & `ALLOWED`/`RESTRICTED`/`PROHIBITED`) |
| `GET` | `/storage/outbox` | `X-Internal-Key` | Melihat ringkasan `chat_sessions`, `chat_logs`, dan status antrean `order_outbox` |
| `POST` | `/storage/retry-sync` | `X-Internal-Key` | Mengirim ulang seluruh order berstatus `pending`/`failed` ke Back-End API |

### Contoh Panggilan `POST /chat`
*(Dengan storage sesi aktif, pemanggil cukup mengirim `session_id` dan `message` jika ingin `history` serta `pending_items` dimuat otomatis dari SQLite.)*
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

### Kontrak Payload Push ke Back-End (`POST {BACKEND_API_URL}{BACKEND_ORDER_ENDPOINT}`)
Saat `extracted_items` lengkap, `ai-service` mengirim request `POST` dengan header `X-Internal-Key: <BACKEND_API_KEY>` dan body JSON berikut:
```json
{
  "session_id": "6281234561234",
  "external_session_id": "6281234561234",
  "gross_weight_kg": null,
  "shipper": {
    "name": "Budi Santoso",
    "address": "Jl. Sudirman No. 10 Jakarta",
    "phone": null
  },
  "consignee": {
    "name": "Kim Min-jun",
    "address": "Gangnam-gu Seoul Korea Selatan",
    "phone": "+821012345678",
    "postal_code": null,
    "pccc": null
  },
  "items": [
    {
      "nama_barang": "Kimchi kemasan",
      "kategori": "Makanan",
      "brand_info": null,
      "jumlah": 1,
      "satuan": "kg",
      "estimasi_nilai": null,
      "negara_tujuan": "KR",
      "berat_kg": null
    }
  ]
}
```

---

## 5. Preprocessing & RAG Korpus

### Preprocessing (`app/preprocess.py`, `app/intent.py`, `app/risk.py`)
- **`normalize_text()` (`app/preprocess.py`):** Merapikan spasi dan memperluas singkatan umum (`brg` → `barang`, `almt` → `alamat`, `pngrm` → `pengirim`, `pnrm` → `penerima`) **tanpa menghapus nomor telepon atau karakter Unicode/Hangul** agar ekstraksi `no_telp_penerima` dan `alamat_tujuan` tetap utuh.
- **`mask_pii()` (`app/preprocess.py`):** Menyensor nomor HP (`ID`/`KR`/`MY` → `[PHONE]`), email (`[EMAIL]`), PCCC (`[PCCC]`), serta nama & alamat pengirim/penerima sebelum menyimpan `chat_logs` ke SQLite, sementara data asli tetap diteruskan ke LLM & Back-End.
- **`preprocess_intent_text()` (`app/intent.py`):** Pipeline khusus klasifikasi intent yang sama dengan pelatihan `intent-v2` (NFKC, penghapusan karakter zero-width, masking `<EMAIL>`/`<TELP>` pada salinan internal saja, normalisasi uang `450rb` → `450000`, satuan `2kilo` → `2 kg`, kamus slang WA, dan pemeliharaan `?`/`!`).
- **`_add_features()` & `_apply_guardrail()` (`app/risk.py`):** Menormalisasi kategori/arah (`ID_KR`/`KR_ID`), menghitung fitur turunan (`log_nilai`, `log_jumlah`, `wh_gt100`, `alk_gt70`, `harga_anomali`), dan menerapkan aturan guardrail pasti sebelum prediksi `HistGradientBoosting`.

### Korpus RAG (`app/corpus/`)
Menggunakan retriever TF-IDF ringan (`app/rag.py`) agar cold start cepat dan hemat memori:
- `regulasi_korea.md` — Aturan barang terlarang/terbatas & makanan untuk koridor Korea Selatan (`KR`).
- `regulasi_malaysia.md` — Aturan barang terlarang/terbatas untuk koridor Malaysia (`MY`).
- `faq_go_saudagar.md` — Informasi koridor, estimasi pengiriman, dan alur pencatatan GO Saudagar.

---

## 6. Pengujian & Evaluasi

```bash
cd ai-service
.venv/bin/pytest --cov=app --cov-report=term-missing   # Windows: pytest --cov=app --cov-report=term-missing
```

Hasil pengujian otomatis terakhir:
- **`90 passed, 0 failed`** (`88%` coverage) pada `test_api_chat.py`, `test_intent_model.py`, `test_intent_v2_integration.py`, `test_llm_fallback.py`, `test_preprocess.py`, `test_rag.py`, `test_risk_model.py`, `test_schemas.py`, dan `test_storage_and_backend.py`.
- **12 skenario guardrail `out_of_context`** di `tests/data/guardrail.json` serta simulasi failover `9Router → Gemini → Groq`.

### Model Intent Classifier (`POST /chat` Hybrid — `intent-v2`)
Dilatih pada **736 baris bersih** (`588` train/val, `148` hold-out test, `627` grup unik, bebas kebocoran grup & pasangan paralel):

| Model | Test Macro-F1 | Test Accuracy | Test Log-Loss | Status |
|---|---:|---:|---:|---|
| **`LinearSVC_Calibrated_Tuned` (`intent-v2`)** | **`0.9598`** | **`0.9527`** | **`0.3384`** | **Dipilih** |
| `LinearSVC_Calibrated` | `0.9598` | `0.9527` | `0.3382` | Kandidat |
| `LogisticRegression_Tuned` | `0.9406` | `0.9324` | `0.6909` | Kandidat |
| `LogisticRegression_Calibrated_Tuned` | `0.9393` | `0.9324` | `0.3758` | Kandidat |
| `ComplementNB` | `0.8739` | `0.8649` | `0.6554` | Kandidat |

Alur Hybrid di `POST /chat` ([app/main.py](app/main.py) + [app/intent.py](app/intent.py)):
- `out_of_context` & `greeting` dengan confidence `≥ 0.75` (`max(bypass_th, 0.75)`) dan `pending_items` kosong ditangani langsung secara lokal tanpa memanggil LLM.
- `order`, `faq`, `escalation`, pesan dengan `pending_items` aktif, atau confidence `< 0.75` diteruskan ke LLM (`9Router → Gemini → Groq`).
- Jika `ml_intent == "faq"` dengan confidence `≥ 0.45` (`route_specialist_threshold`) namun tidak ada dokumen RAG yang cocok, sistem menyisipkan instruksi `[SYSTEM_GROUNDING]` agar LLM tidak mengarang jawaban.
- Jika `ml_intent == "escalation"` dengan confidence `≥ 0.45`, flag `escalate` otomatis bernilai `true`.

### Model Deteksi Risiko Barang (`POST /predict-risk`)
Menggunakan model hibrida yang dilatih pada **21.061 baris** data (split berbasis waktu: latih Jan 2025–Jun 2026, uji `4.986` baris Jul–Nov 2026) untuk 3 kelas (`ALLOWED`, `RESTRICTED`, `PROHIBITED`):

| Model (Uji Jul–Nov 2026, `4.986` baris) | Macro-F1 | Recall `PROHIBITED` | Precision `PROHIBITED` | Status |
|---|---:|---:|---:|---|
| **Hibrida (Guardrail + `HistGradientBoosting` + ambang `0.4`)** | **`0.976`** | **`0.978`** | **`0.974`** | **Dipilih** |
| `HistGradientBoosting` | `0.977` | `0.975` | `0.979` | Kandidat |
| `RandomForest` | `0.961` | `0.959` | `0.964` | Kandidat |
| `LogisticRegression` | `0.918` | `0.969` | `0.927` | Kandidat |

Endpoint `/predict-risk` tetap kompatibel dengan 3 input minimal (`nama_barang`, `kategori`, `negara_tujuan`) maupun input detail opsional (`arah_pengiriman`, `channel`, `jumlah`, `kapasitas_baterai_wh`, `kadar_alkohol_pct`, `total_pcs_kosmetik_order`, `total_berat_pangan_order_kg`, dll.).

### Uji Live Provider LLM (`POST /chat`)
| Provider | Model | Status Uji Live | Latensi Terukur | Peran |
|---|---|---|---|---|
| **9Router** | `ag/gemini-4-hydrogen-low` | **HTTP 200 OK** | `~3.000–5.000 ms` | Provider utama (gateway lokal) |
| **Google Gemini** | `gemini-3.5-flash-lite` | **HTTP 200 OK** | `2.737 ms` | Fallback lapis ke-2 (aktif saat 9Router mati) |
| **Groq** | `openai/gpt-oss-20b` | **HTTP 200 OK** | `2.305 ms` | Fallback lapis ke-3 (aktif saat 9Router & Gemini gagal) |

---

## 7. Sumber Data, API, Pustaka, dan Artefak Model

| Kategori | Nama / Sumber | Fungsi & Keterangan |
|---|---|---|
| **Dataset Intent** | `dataset_intent.csv` (`360`), `dataset_intent_kontrasif.csv` (`233` mentah), dan `STIF-Indonesia` (`153` baris bersih pasca-filter) | Pelatihan model klasifikasi 6 intent (`736` baris bersih, tanpa data pribadi pelanggan) |
| **Dataset Risiko Barang** | `go_saudagar_barang_sintetis.csv` (`21.061` baris) | Pelatihan model hibrida risiko 3 kelas berbasis riset regulasi |
| **Sumber Regulasi Publik** | Korea Customs Service (KCS), APQA, Korea Post, PMK 96/2023 jo. 4/2025, BPOM, Permendag, JKDM/NPRA, IATA DGR 2026 | Acuan aturan pelabelan risiko dan korpus RAG (`app/corpus/`) |
| **API LLM** | 9Router (gateway lokal), Google Gemini API (`google-genai`), Groq API (`groq`) | Q&A RAG, ekstraksi data pengiriman, dan failover 3-lapis |
| **Pustaka Python** | `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `scikit-learn`, `pandas`, `joblib`, `httpx`, `pytest`, `pytest-cov` | Web serving, validasi skema, inferensi ML, dan pengujian |
| **Data Pribadi Pelanggan** | Tidak digunakan dalam dataset maupun repositori | Nomor HP hanya diproses sementara saat request dan tidak disimpan di repositori |

### Tautan Unduh Model (Google Drive)
- `intent_model.joblib` & `risk_model.joblib`: *(tambahkan tautan Google Drive sebelum pengumpulan akhir)*
