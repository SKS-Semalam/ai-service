"""Merge, domain-filter, group, and freeze-split intent datasets for GO Saudagar (D4, D6, D12, D14).

Sumber data:
1. data/dataset_intent.csv (kurasi_sintetis, 360 baris, domain GO Saudagar)
2. data/dataset_intent_kontrasif.csv (kurasi_sintetis, data kontrasif OOD CS, multi-intent, EN/MS)
3. data/stif_indonesia_cleaned.csv (STIF-Indonesia formal & informal, publik MIT — READ-ONLY)

Aturan domain hygiene, anti-konflik, & anti-leakage (Playbook hal. 14 & 17):
- Membuang baris `need_review == True` pada STIF (`out_of_context` belum terverifikasi).
- Membuang pasangan paralel `informal (id)` -> `formal (id+1)` STIF yang memiliki konflik label
  atau perbedaan status `need_review`.
- Menyaring noise non-logistik (telco/pulsa/PUK, ojol, bank/EDC, aplikasi/marketplace/Spotify),
  balasan agen CS, tweet meta "cek DM", dan ucapan terima kasih yang salah berlabel `escalation`.
- Menyatukan seluruh pasangan paralel STIF & near-duplicate lintas sumber (`sim >= 0.75`)
  secara global ke dalam `group_id` yang sama sebelum membekukan kolom `split` (`train_val` / `test`).
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

from src.preprocess import preprocess_basic, preprocess_text

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

RANDOM_STATE = 42
VALID_INTENTS = ("order", "faq", "escalation", "out_of_context", "greeting", "other")

_CS_AGENT_REPLY_RE = re.compile(
    r"(\^[ ]?[a-z]{1,15}|\b-\s*(mindy|min|admin|mei|bella|rizky)\b|"
    r"~\s*[a-z]{1,15}\.?$|-\s*ds\s*-|sahabat\s+hasanah|sistem\s+kami|"
    r"ditindaklanjuti\s+ke\s+pihak\s+pos|meyda\s+wulansari|sama\s*-\s*sama,\s*bapak|"
    r"terima\s+kasih\s+moderator|"
    r"jangan ragu untuk dm|apabila ada pertanyaan atau kendala|"
    r"terima kasih telah menghubungi|mohon maaf atas ketidaknyamanan|"
    r"silakan kirimkan via dm|kami tunggu di dm|salam hangat dari kami|"
    r"kamu bisa message nomor|kamu bisa mengirim pesan nomor|udah mimin balas)",
    re.IGNORECASE,
)

_NON_CARGO_DOMAIN_RE = re.compile(
    r"\b(pulsa|kuota|simpati|telkomsel|indosat|indosar|im3|xl|axis|smartfren|puk|sinyal|4g|3g|2g|jaringan|lemot|"
    r"paketan data|paketan telpon|paketan telepon|paket data|paket internet|paketan flash|"
    r"kartu|roaming|sms|operator|nomor kartu|upgrade kartu|registrasi ke|masa tenggang|"
    r"go\s*-?\s*jek|go\s*-?\s*pay|go\s*-?\s*food|go\s*-?\s*ride|go\s*-?\s*send|grab|grabid|ojek|driver|halte|"
    r"rekening|atm|edc|kertas thermal|kartu kredit|cicilan|debit|mutasi|mandiri|bca|bri|bni|ovo|gopay|"
    r"pin\b|saldo|buku tabungan|setor tunai|satu\s+card|"
    r"aplikasi|login|log in|logout|log out|akun|account|password|situs|website|\bweb\b|browser|klik|"
    r"topads|voucher(?:nya)?|vocher|voucer|promo|promonya|cashback|flash sale|otp|suppr seller|iklan produk|"
    r"spotify|spotifynya|penipuan online|poin(?:nya)?|jugglenaut|samsung\s+a50|ired\s+order|"
    r"makan\s+siang|seribu\s+gopek|seribu\s+lima\s+ratus|sudah\s+lapar|nonton\s+sekeluarga|"
    r"perjalanan\s+motor\s+dan\s+mobil|makasih\s+choro|aufa\s+bukan\s+alfa|"
    r"bukalapak|tokopedia|shopee|lazada|blibli|freeong|gratis\s+ongk(?:ir|os\s+kirim)|"
    r"obral|salah\s+harga|seller|pembeli|toko\s+saya|biaya\s+penanganan|dana\s+saya|mendapatkan\s+uang|"
    r"grab\s*-?\s*food|shopee\s*-?\s*food|\bgb\b|google|malika|mengajarkan.*malas)\b",
    re.IGNORECASE,
)

_SOCIAL_MEDIA_DM_RE = re.compile(
    r"\b(dm(?:nya)?|mention|inbox|twitter|instagram|ig\b|follow|biar\s+bisa\s+pm|mengirim\s+pm|share\s+link)\b",
    re.IGNORECASE,
)

_LOGISTICS_CONTEXT_RE = re.compile(
    r"\b(resi|resinya|kurir|kurirnya|pengiriman|ekspedisi|jnt|j\s*&\s*t|jne|sicepat|anteraja|tiki|pos indonesia|"
    r"kargo|bea cukai|kastam|ongkir|ongkos kirim|diantar|dikirim|dikirimkan|kirimkan|pick\s*up|dc\s+[a-z]+|gudang|"
    r"paket\s+(?:saya|ku|nya|yg|yang|belum|blm|blum|sudah|udah|rusak|hilang|tertahan|nyasar|masih)|"
    r"paketan\s+(?:saya|ku|q\b)|"
    r"barang\s+(?:saya|sy|ku|nya|kiriman|pesanan|belum|blm|sudah|udah|rusak|hilang)|"
    r"barangnya|paketnya|kirim\s+(?:dokumen|barang|paket))\b",
    re.IGNORECASE,
)

_THANK_CLOSING_RE = re.compile(r"\b(terima\s*kasih|terimakasih|makasih|thank)\b", re.IGNORECASE)
_COMPLAINT_OR_Q_RE = re.compile(
    r"(\?|gimana|bagaimana|kenapa|mengapa|belum|blm|blum|tidak|gak|ga\b|komplain|rusak|hilang|tertahan|stuck|macet)",
    re.IGNORECASE,
)
_OTHER_CLEAN_RE = re.compile(
    r"\b(ok|oke|okey|siap|baik|baiklah|terima\s*kasih|terimakasih|makasih|thank|sama-sama|ditunggu|paham|mengerti)\b",
    re.IGNORECASE,
)
_ANGRY_COMPLAINT_RE = re.compile(
    r"\b(kecewa|parah|sakit hati|komplain|belum sampai|ga rela|tidak rela|lambat|rugi|bohong)\b",
    re.IGNORECASE,
)
_STIF_COMPLAINT_MISLABELED_FAQ_RE = re.compile(
    r"(dimakan tikus|status sudah diterima.*padahal belum|padahal belum|ada apa dengan kurir|"
    r"belum juga terbaharui|manifested\s+(?:hingga|sampai)\s+kapan|"
    r"tidak kunjung sampai|g(?:a|ak)\s*sampai[²2]?|blm dikirim|"
    r"belum dikirim|ngga di kirim2|tidak dikirim\s*-\s*kirim|tidak ada perkembangan|g(?:a|ak)\s*ada perkembangan|"
    r"tidak ditemukan|tidak update\d*|g(?:a|ak)\s*update\d*|belum update\d*|belum terbaharui|tidak memperbarui|"
    r"ga berubah|tidak berubah|g(?:a|ak)\s*jalan2?|tidak jalan|kelamaan|kinerjanya|klaimnya|\bclaim\b|"
    r"\bmisroute\b|unsuccessfull delivery|menyebar|masih gini aja|masih begini saja|"
    r"menghubungi kurir|sampai seminggu|nyampe\s+seminggu|masih\s+dalam\s+satu\s+kota|sudah 2 hari|udah 2 hari|2 hari masih|transaksi ini)",
    re.IGNORECASE,
)


def _union_find_groups(n: int) -> tuple[list[int], object, object]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            return True
        return False

    return parent, find, union


def _filter_stif_domain_hygiene(df_stif_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter STIF rows for GO Saudagar logistics domain alignment & zero pair-label conflicts."""
    df_all = df_stif_raw.copy()
    df_all["id"] = df_all["id"].astype(int)
    df_all["nr_bool"] = df_all["need_review"].astype(str).str.strip().str.lower().isin(["true", "1"])
    df_all = df_all.sort_values("id").reset_index(drop=True)
    df_all["_tc"] = df_all["text"].map(preprocess_text)

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    X_all = vec.fit_transform(df_all["_tc"].tolist())

    bad_pair_ids: set[int] = set()
    for i in range(len(df_all) - 1):
        r1, r2 = df_all.iloc[i], df_all.iloc[i + 1]
        if (
            int(r2["id"]) - int(r1["id"]) == 1
            and r1["sumber_data"] == "stif_indonesia_informal"
            and r2["sumber_data"] == "stif_indonesia_formal"
        ):
            sim = float(cosine_similarity(X_all[i], X_all[i + 1])[0, 0])
            if sim >= 0.12 and (r1["intent"] != r2["intent"] or bool(r1["nr_bool"]) != bool(r2["nr_bool"])):
                bad_pair_ids.add(int(r1["id"]))
                bad_pair_ids.add(int(r2["id"]))

    need_review_dropped = int(df_all["nr_bool"].sum())
    df_candidate = df_all[~df_all["nr_bool"]].copy()

    breakdown: dict[str, int] = {
        "kept": 0,
        "pair_conflict": 0,
        "cs_agent_reply": 0,
        "non_cargo_domain": 0,
        "social_media_dm": 0,
        "thank_you_as_escalation": 0,
        "complaint_mislabeled_faq": 0,
        "no_logistics_context": 0,
    }
    kept_indices: list[int] = []

    for idx, row in df_candidate.iterrows():
        rid = int(row["id"])
        txt = str(row["text"])
        intent = str(row["intent"])

        if rid in bad_pair_ids:
            breakdown["pair_conflict"] += 1
            continue
        if _CS_AGENT_REPLY_RE.search(txt):
            breakdown["cs_agent_reply"] += 1
            continue
        if _NON_CARGO_DOMAIN_RE.search(txt):
            breakdown["non_cargo_domain"] += 1
            continue
        if _SOCIAL_MEDIA_DM_RE.search(txt):
            breakdown["social_media_dm"] += 1
            continue
        if intent == "escalation" and _THANK_CLOSING_RE.search(txt) and not _COMPLAINT_OR_Q_RE.search(txt):
            breakdown["thank_you_as_escalation"] += 1
            continue
        if intent == "faq" and _STIF_COMPLAINT_MISLABELED_FAQ_RE.search(txt):
            breakdown["complaint_mislabeled_faq"] += 1
            continue
        if intent in ("escalation", "faq") and not _LOGISTICS_CONTEXT_RE.search(txt):
            breakdown["no_logistics_context"] += 1
            continue
        if (
            intent == "other"
            and (
                not _OTHER_CLEAN_RE.search(txt)
                or _ANGRY_COMPLAINT_RE.search(txt)
                or "?" in txt
                or re.search(r"\b(?:tolong|mohon)\s+(?:dipercepat|temani)\b", txt, re.IGNORECASE)
            )
        ):
            breakdown["no_logistics_context"] += 1
            continue

        breakdown["kept"] += 1
        kept_indices.append(idx)

    df_clean = df_candidate.loc[kept_indices, ["id", "text", "intent", "sumber_data"]].copy()
    df_clean["dataset_asal"] = "stif_indonesia_cleaned.csv"
    df_clean["tipe_sumber"] = "publik"
    breakdown["need_review_dropped"] = need_review_dropped
    return df_clean.reset_index(drop=True), breakdown


def _assign_global_groups(df: pd.DataFrame, global_sim_threshold: float = 0.75) -> tuple[list[str], int]:
    """Assign unified group_id across ALL merged rows (STIF parallel pairs + global near-duplicates)."""
    n = len(df)
    if n == 0:
        return [], 0

    _, find, union = _union_find_groups(n)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    X = vec.fit_transform(df["text_clean"].tolist())
    sim_mat = cosine_similarity(X)

    # 1. Pasangan paralel berurutan STIF (informal id -> formal id+1)
    stif_parallel_pairs = 0
    stif_rows = df[df["dataset_asal"] == "stif_indonesia_cleaned.csv"].sort_values("id")
    stif_positions = stif_rows.index.tolist()
    for k in range(len(stif_positions) - 1):
        i, j = stif_positions[k], stif_positions[k + 1]
        if (
            int(df.loc[j, "id"]) - int(df.loc[i, "id"]) == 1
            and df.loc[i, "sumber_data"] == "stif_indonesia_informal"
            and df.loc[j, "sumber_data"] == "stif_indonesia_formal"
            and sim_mat[i, j] >= 0.12
        ):
            if union(i, j):
                stif_parallel_pairs += 1

    # 2. Global near-duplicates across all datasets
    for i in range(n):
        for j in range(i + 1, n):
            if sim_mat[i, j] >= global_sim_threshold:
                union(i, j)

    group_ids = [f"grp_{find(i):04d}" for i in range(n)]
    return group_ids, stif_parallel_pairs


def merge_datasets() -> tuple[pd.DataFrame, dict]:
    curated_path = DATA_DIR / "dataset_intent.csv"
    kontrasif_path = DATA_DIR / "dataset_intent_kontrasif.csv"
    stif_path = DATA_DIR / "stif_indonesia_cleaned.csv"

    df_curated = pd.read_csv(curated_path, keep_default_na=False)
    df_curated["id"] = df_curated["id"].astype(int)
    df_curated = df_curated[["id", "text", "intent", "sumber_data"]].copy()
    df_curated["dataset_asal"] = "dataset_intent.csv"
    df_curated["tipe_sumber"] = "sintetis"

    kontrasif_rows_raw = 0
    if kontrasif_path.exists():
        df_kontrasif = pd.read_csv(kontrasif_path, keep_default_na=False)
        df_kontrasif["id"] = df_kontrasif["id"].astype(int)
        df_kontrasif = df_kontrasif[["id", "text", "intent", "sumber_data"]].copy()
        df_kontrasif["dataset_asal"] = "dataset_intent_kontrasif.csv"
        df_kontrasif["tipe_sumber"] = "sintetis"
        kontrasif_rows_raw = len(df_kontrasif)
        df_sintetis = pd.concat([df_curated, df_kontrasif], ignore_index=True)
    else:
        df_sintetis = df_curated

    df_stif_raw = pd.read_csv(stif_path, keep_default_na=False)
    df_stif_clean, stif_breakdown = _filter_stif_domain_hygiene(df_stif_raw)

    merged = pd.concat([df_sintetis, df_stif_clean], ignore_index=True)
    merged["text_basic"] = merged["text"].map(preprocess_basic)
    merged["text_clean"] = merged["text"].map(preprocess_text)

    # Validasi label intent & teks tidak kosong
    merged = merged[merged["intent"].isin(VALID_INTENTS)].copy()
    merged = merged[merged["text_clean"].str.len() > 0].copy()

    # Cek konflik label pada text_clean identik sebelum deduplikasi
    label_nunique = merged.groupby("text_clean")["intent"].nunique()
    label_conflicts = int((label_nunique > 1).sum())

    before_dedup = len(merged)
    merged = merged.drop_duplicates(subset=["text_clean"], keep="first")
    merged = merged.sort_values(["dataset_asal", "id"]).reset_index(drop=True)
    duplicates_dropped = before_dedup - len(merged)

    # Global grouping across all sources (use 0.70 to prevent cross-split near-duplicates >=0.75)
    group_ids, stif_parallel_pairs = _assign_global_groups(merged, global_sim_threshold=0.70)
    merged["group_id"] = group_ids

    # Bekukan split deterministik (train_val vs test) berbasis StratifiedGroupKFold
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(outer_cv.split(merged["text_clean"], merged["intent"], merged["group_id"]))
    merged["split"] = "train_val"
    merged.iloc[test_idx, merged.columns.get_loc("split")] = "test"

    tr_groups = set(merged.loc[merged["split"] == "train_val", "group_id"])
    te_groups = set(merged.loc[merged["split"] == "test", "group_id"])
    if not tr_groups.isdisjoint(te_groups):
        raise RuntimeError(f"Group leakage across frozen split: {len(tr_groups & te_groups)} groups")

    # Urutan kolom konsisten
    cols = [
        "id",
        "text",
        "intent",
        "sumber_data",
        "dataset_asal",
        "tipe_sumber",
        "text_basic",
        "text_clean",
        "group_id",
        "split",
    ]
    merged = merged[cols]

    out_path = DATA_DIR / "merged_intent_dataset.csv"
    merged.to_csv(out_path, index=False, encoding="utf-8")

    intent_counts = merged["intent"].value_counts().to_dict()
    max_c, min_c = max(intent_counts.values()), min(intent_counts.values())
    summary = {
        "curated_rows_raw": len(df_curated),
        "kontrasif_rows_raw": kontrasif_rows_raw,
        "stif_rows_raw": len(df_stif_raw),
        "stif_need_review_dropped": stif_breakdown["need_review_dropped"],
        "stif_rows_kept": len(df_stif_clean),
        "stif_hygiene_breakdown": stif_breakdown,
        "stif_parallel_pairs_grouped": stif_parallel_pairs,
        "label_conflicts_before_dedup": label_conflicts,
        "duplicates_dropped": duplicates_dropped,
        "merged_total_rows": len(merged),
        "unique_groups": int(merged["group_id"].nunique()),
        "intent_distribution": intent_counts,
        "imbalance_ratio_max_min": round(max_c / min_c, 2),
        "source_distribution": merged["sumber_data"].value_counts().to_dict(),
        "split_distribution": merged["split"].value_counts().to_dict(),
        "output_path": out_path.relative_to(ROOT_DIR).as_posix(),
    }
    return merged, summary


if __name__ == "__main__":
    _, stats = merge_datasets()
    print(json.dumps(stats, indent=2, ensure_ascii=False))
