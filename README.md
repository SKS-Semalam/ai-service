# GO Saudagar — AI & ML Service (`ai-service`)

Layanan inferensi berbasis **FastAPI** untuk sistem chatbot WhatsApp dan validasi risiko barang kiriman **GO Saudagar** pada koridor pengiriman **Indonesia → Korea Selatan (`KR`)** dan **Indonesia → Malaysia (`MY`)**.

---

## 1. Model Architecture

Service ini menggabungkan tiga komponen utama:

1. **Intent Classifier (`intent-v2`)** — [`app/intent.py`](app/intent.py)
   - Arsitektur: `LinearSVC` terkalibrasi (`LinearSVC_Calibrated_Tuned`, `C=1.0`, `class_weight="balanced"`) dengan gabungan fitur TF-IDF kata (`word_tfidf`) dan karakter (`char_tfidf`, `ngram_range=(3, 5)`, `min_df=2`).
   - Kelas intent (6 kelas): `greeting`, `out_of_context`, `faq`, `order`, `escalation`, `other`.
   - Verifikasi integritas artefak menggunakan SHA-256 (`app/models/intent_model.sha256`) sebelum `joblib.load`.

2. **Risk & Dangerous Goods Classifier** — [`app/risk.py`](app/risk.py)
   - Arsitektur hibrida: **Rule-based Regulatory Guardrail** + **`HistGradientBoostingClassifier`** (`app/models/risk_model.joblib`).
   - Kelas output: `ALLOWED` (`low`), `RESTRICTED` (`medium`), dan `PROHIBITED` (`high`), dengan ambang probabilitas `0.4` untuk eskalasi ke kelas `PROHIBITED`.

3. **RAG Retriever & 3-Layer LLM Router** — [`app/rag.py`](app/rag.py), [`app/llm.py`](app/llm.py)
   - **RAG**: `CorpusRetriever` berbasis TF-IDF + cosine similarity (`min_score=0.08`, `top_k=3`) terhadap korpus markdown lokal (`app/corpus/`).
   - **LLM Failover**: `LLMRouter` dengan urutan prioritas `NineRouterProvider` (OpenAI-compatible) → `GeminiProvider` (`gemini-3.5-flash-lite`) → `GroqProvider` (`openai/gpt-oss-20b`) saat terjadi `429` (rate limit), timeout, atau gangguan upstream.

---

## 2. Installation & Configuration

### Prasyarat
- Python 3.11+ (teruji pada Python 3.12.10)
- `pip` dan `git`

### Instalasi

#### Linux / macOS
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

### Konfigurasi Environment
Salin `.env.example` menjadi `.env` dan sesuaikan nilainya (jangan commit `.env`):

```bash
cp .env.example .env
```

Variabel di `app/config.py`:

| Variabel | Default | Fungsi |
|---|---|---|
| `INTERNAL_API_KEY` | `test-internal-key` | Kunci autentikasi header `X-Internal-Key` dari backend |
| `NINEROUTER_API_KEY` | `""` | API key 9Router (provider utama jika diisi) |
| `NINEROUTER_BASE_URL` | `http://localhost:20128/v1` | Endpoint OpenAI-compatible 9Router |
| `NINEROUTER_MODEL` | `gemini/gemini-2.5-flash` | Nama model pada 9Router |
| `GEMINI_API_KEY` | `""` | API key Google Gemini (fallback lapis ke-2) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model Google Gemini |
| `GROQ_API_KEY` | `""` | API key Groq (fallback lapis ke-3) |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Model Groq |
| `LLM_TIMEOUT_SECONDS` | `20.0` | Timeout per request LLM |
| `ML_MODEL_VERSION` | `rf-v1` | Fallback label versi model risiko |

### Menjalankan Server
```bash
uvicorn app.main:app --reload --port 8000
```
- OpenAPI Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

---

## 3. Training Pipeline

Artefak model yang berada di `app/models/` dilatih secara offline pada pipeline terpisah dan dibundel ke dalam service:

### Intent Model (`intent-v2`)
- **Dataset**: `733` baris bersih (`624` grup unik, bebas overlap grup dan kebocoran pasangan paralel) yang digabungkan dari `dataset_intent.csv` (`360` baris), `dataset_intent_kontrasif.csv` (`230` baris mentah), dan `STIF-Indonesia` (`153` baris bersih pasca-filter dari `1.821` baris mentah).
- **Split**: `575` baris `train_val` dan `158` baris `test` (hold-out).
- **Preprocessing Parity**: `preprocess_intent_text()` di `app/intent.py` mereplikasi `src.preprocess.preprocess_text` (normalisasi NFKC, penghapusan karakter zero-width, masking `<EMAIL>`/`<TELP>`, normalisasi angka uang seperti `450rb` → `450000`, normalisasi satuan, kamus slang WhatsApp, dan pemeliharaan tanda baca `?`/`!`).
- **Artefak**: `app/models/intent_model.joblib`, `app/models/intent_model.sha256`, dan `app/models/intent_metrics.json`.

### Risk Model
- **Dataset**: `go_saudagar_barang_sintetis.csv` (`21.061` baris) dengan split berbasis waktu (latih Jan 2025–Jun 2026, uji `4.986` baris Jul–Nov 2026).
- **Feature Engineering**: `_add_features()` di `app/risk.py` menghitung `log_nilai`, `log_jumlah`, flag `wh_gt100`, `alk_gt70`, dan `harga_anomali`.
- **Artefak**: `app/models/risk_model.joblib` dan `app/models/model_meta.json`.

---

## 4. Inference Pipeline

### Alur `POST /chat`
1. **Normalisasi input**: `normalize_text()` (`app/preprocess.py`) merapikan spasi dan memperluas singkatan umum (`brg`, `almt`, `pngrm`, `pnrm`) tanpa menghapus nomor telepon maupun karakter Unicode/Hangul.
2. **Klasifikasi intent lokal (`intent-v2`)**: `predict_intent()` memprediksi kelas intent beserta skor probabilitas.
3. **Fast-path lokal (Bypass LLM)**: Jika `pending_items` kosong dan `confidence >= 0.60` (`bypass_llm_threshold`), pesan `greeting` atau `out_of_context` langsung dibalas secara lokal tanpa memanggil LLM.
4. **Retrieval RAG**: Untuk pesan lainnya (atau jika `pending_items` aktif), `CorpusRetriever` mengambil maksimal 3 potongan dokumen dari `app/corpus/` (`regulasi_korea.md`, `regulasi_malaysia.md`, `faq_go_saudagar.md`). Jika tidak ada dokumen yang cocok namun `ml_intent == "faq"` dengan `confidence >= 0.45` (`route_specialist_threshold`), sistem menyisipkan instruksi `[SYSTEM_GROUNDING]` agar LLM tidak mengarang informasi.
5. **Generasi & Ekstraksi LLM**: `LLMRouter.generate()` menghasilkan balasan terstruktur dan mengekstrak 6 field pengiriman (`nama_barang`, `nama_pengirim`, `alamat_pengirim`, `nama_penerima`, `alamat_tujuan`, `no_telp_penerima`). Field yang belum lengkap dikembalikan pada `missing_fields` dan `partial_items`.
6. **Eskalasi**: `escalate` bernilai `true` jika ditentukan oleh LLM atau jika `ml_intent == "escalation"` dengan `confidence >= 0.45`.

### Alur `POST /extract` & `POST /predict-risk`
- `POST /extract`: Menjalankan ekstraksi langsung 6 field pengiriman dari teks bebas melalui `LLMRouter`.
- `POST /predict-risk`: Menormalisasi payload, menerapkan guardrail regulasi pasti (`_apply_guardrail()`), lalu menjalankan prediksi `HistGradientBoosting` untuk menghasilkan `risk_level`, `risk_score`, `is_dangerous`, `ds_label`, dan `guardrail_triggered`.

---

## 5. Model Evaluation

### Intent Classifier (`intent-v2`, Hold-out Test `158` Baris)
Sumber metrik: `app/models/intent_metrics.json`.

| Model | Test Macro-F1 | Test Accuracy | OOF Macro-F1 | Test Log-Loss | Status |
|---|---:|---:|---:|---:|---|
| **`LinearSVC_Calibrated_Tuned` (`intent-v2`)** | **`0.9726`** | **`0.9747`** | **`0.9028`** | **`0.2669`** | **Dipilih** |
| `LinearSVC_Calibrated` | `0.9605` | `0.9620` | — | `0.2678` | Kandidat |
| `LogisticRegression_Tuned` | `0.9487` | `0.9494` | `0.8987` | `0.4991` | Kandidat |
| `LogisticRegression_Calibrated_Tuned` | `0.9375` | `0.9367` | `0.8942` | `0.2933` | Kandidat |
| `ComplementNB` | `0.8816` | `0.8797` | — | `0.6027` | Kandidat |

Performa threshold routing pada hold-out test:
- `bypass_llm_threshold = 0.60`: precision `97.87%`, coverage `29.75%` (`47/158` sampel).
- `route_specialist_threshold = 0.45`: accuracy `97.42%`, coverage `98.10%` (`155/158` sampel).

### Risk Model (`POST /predict-risk`, Uji Jul–Nov 2026, `4.986` Baris)

| Model | Macro-F1 | Recall `PROHIBITED` | Precision `PROHIBITED` | Status |
|---|---:|---:|---:|---|
| **Hibrida (Guardrail + `HistGradientBoosting` + ambang `0.4`)** | **`0.976`** | **`0.978`** | **`0.974`** | **Dipilih** |
| `HistGradientBoosting` | `0.977` | `0.975` | `0.979` | Kandidat |
| `RandomForest` | `0.961` | `0.959` | `0.964` | Kandidat |
| `LogisticRegression` | `0.918` | `0.969` | `0.927` | Kandidat |

---

## 6. Integration

Semua endpoint kecuali `/health` wajib menyertakan header autentikasi internal:
```text
X-Internal-Key: <INTERNAL_API_KEY>
```

| Method | Endpoint | Auth | Fungsi |
|---|---|---|---|
| `GET` | `/health` | Tidak | Status layanan, ketersediaan key LLM (`ok`/`degraded`), dan versi model risiko |
| `POST` | `/chat` | `X-Internal-Key` | Klasifikasi intent hybrid, RAG Q&A, ekstraksi 6 field pengiriman, dan eskalasi |
| `POST` | `/extract` | `X-Internal-Key` | Ekstraksi teks bebas menjadi struktur item pengiriman |
| `POST` | `/predict-risk` | `X-Internal-Key` | Prediksi risiko barang (`low`/`medium`/`high` dan `ALLOWED`/`RESTRICTED`/`PROHIBITED`) |

Contoh request `POST /chat`:
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "X-Internal-Key: test-internal-key" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "6281234561234",
    "message": "Mau kirim Kimchi 1kg, pengirim Budi Santoso Jl. Sudirman No. 10 Jakarta, penerima Kim Min-jun Gangnam-gu Seoul Korea Selatan no hp +821012345678",
    "history": [],
    "pending_items": []
  }'
```

---

## 7. Testing

Jalankan seluruh unit & integration test beserta laporan cakupan kode:
```bash
pytest --cov=app --cov-report=term-missing
```

Hasil eksekusi terakhir:
- **`87 passed, 0 failed`** di `tests/` (`test_api_chat.py`, `test_intent_model.py`, `test_intent_v2_integration.py`, `test_llm_fallback.py`, `test_preprocess.py`, `test_rag.py`, `test_risk_model.py`, `test_schemas.py`), termasuk `12` skenario `out_of_context` pada `tests/data/guardrail.json`.
- Total cakupan kode `app/`: **`86%`**.

---

## 8. Known Limitations

- **Kompatibilitas versi `scikit-learn` pada `risk_model.joblib`**: Artefak `risk_model.joblib` diserialisasi menggunakan `scikit-learn 1.9.1`, sedangkan runtime dan `intent_model.joblib` menggunakan `scikit-learn 1.7.2`, sehingga memunculkan `InconsistentVersionWarning` saat memuat model risiko.
- **Cakupan karakter `intent-v2`**: `preprocess_intent_text()` menyaring token ke rentang ASCII (`[a-z0-9<>?!-\s]`), sehingga teks non-Latin penuh (misalnya Hangul murni) akan ter-fallback ke `other` dengan confidence `0.0` dan diteruskan ke LLM.
- **Retriever RAG berbasis leksikal**: `CorpusRetriever` menggunakan pencocokan TF-IDF sederhana tanpa semantic embedding, sehingga kueri dengan sinonim yang tidak muncul di korpus dapat gagal terambil.
- **Skrip pelatihan tidak dibundel di direktori kerja ini**: Direktori `ai-service` hanya menyimpan artefak terlatih dan modul inferensi/serving.
- **Pembatasan fast-path lokal**: Bypass LLM hanya berlaku untuk `greeting` dan `out_of_context` dengan `confidence >= 0.60` ketika `pending_items` kosong.

---

## 9. Atribusi Sumber Data & Regulasi

- **Dataset Intent**: `dataset_intent.csv`, `dataset_intent_kontrasif.csv`, dan `STIF-Indonesia` (tanpa data pribadi pelanggan).
- **Dataset Risiko Barang**: `go_saudagar_barang_sintetis.csv`.
- **Acuan Regulasi Publik**: Korea Customs Service (KCS), APQA, Korea Post, PMK 96/2023 jo. 4/2025, BPOM, Permendag, JKDM/NPRA, dan IATA DGR 2026.
