"""Unit tests for preprocessing (15+ patterns per docs/02-teknis/03-model-ai.md) and standalone intent inference."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import warnings

import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from src.merge_data import VALID_INTENTS
from src.predict import load_intent_bundle, predict_intent
from src.preprocess import mask_pii, preprocess_text
from src.train import save_intent_bundle

ROOT_DIR = Path(__file__).resolve().parent.parent

GOLDEN_PREPROCESS_CASES: list[tuple[str, str]] = [
    ("+62 812 3456 7890", "<telp>"),
    ("0812-3456-7890", "<telp>"),
    ("+82 10 1234 5678", "<telp>"),
    ("010-1234-5678", "<telp>"),
    ("+60 12-345 6789", "<telp>"),
    ("budi@test.com", "<email>"),
    ("hubungi 08123456\n2 pcs baju", "hubungi 08123456 2 pcs baju"),
    ("hubungi 0812345678\n2 pcs baju", "hubungi <telp> 2 pcs baju"),
    ("resi 120812345678", "resi 120812345678"),
    ("resi jp 08123456789", "resi jp resi dummy"),
    ("3 bijiii", "3 pcs"),
    ("450rbbb", "450000"),
    ("1,500rb", "1500000"),
    ("1.500.000rb", "1500000000"),
    ("2kilo", "2 kg"),
    ("berat 500 g kopi", "berat 500 g kopi"),
    ("\uff48\uff41\uff4c\uff4f", "halo"),
    ("assalamu\u200balaikum", "assalamualaikum"),
    ("rp 5000", "5000"),
    ("", ""),
]


class TestPreprocessPatterns(unittest.TestCase):
    def test_pii_phone_id_local_and_intl(self):
        self.assertEqual(mask_pii("Hubungi 081234567890 sekarang"), "Hubungi <TELP> sekarang")
        self.assertEqual(mask_pii("WA ke +628123456789 ya"), "WA ke <TELP> ya")
        self.assertEqual(mask_pii("Nomor +62 812 3456 7890"), "Nomor <TELP>")

    def test_pii_email(self):
        self.assertEqual(mask_pii("Kirim resi ke budi@example.com"), "Kirim resi ke <EMAIL>")

    def test_money_normalization(self):
        self.assertIn("450000", preprocess_text("kira2 450rb ke Korea"))
        self.assertIn("1500000", preprocess_text("harga 1,5jt rupiah"))
        self.assertIn("1500000", preprocess_text("harga 1.5jt rupiah"))
        self.assertIn("450000", preprocess_text("total Rp 450.000"))
        self.assertIn("25000", preprocess_text("ongkir 25 ribu"))

    def test_unit_normalization(self):
        self.assertIn("3 pcs", preprocess_text("mau kirim 3 biji baju"))
        self.assertIn("2 pcs", preprocess_text("titip 2 buah tas"))
        self.assertIn("5 kg", preprocess_text("beratnya 5 kilo"))
        self.assertIn("4 box", preprocess_text("kirim 4 dus mie"))

    def test_slang_and_repeated_chars(self):
        out = preprocess_text("Haloooo min, brg yg kmrn udh sampe blm??")
        self.assertIn("halo", out)
        self.assertIn("admin", out)
        self.assertIn("barang", out)
        self.assertIn("yang", out)
        self.assertIn("kemarin", out)
        self.assertIn("sudah", out)
        self.assertIn("sampai", out)
        self.assertIn("belum", out)
        self.assertIn("?", out)

    def test_stopwords_preserved(self):
        out = preprocess_text("tidak bisa kirim apa ya")
        for kw in ("tidak", "bisa", "apa"):
            self.assertIn(kw, out)


class TestPreprocessGoldenEdgeCases(unittest.TestCase):
    def test_golden_edge_cases(self):
        for raw, expected in GOLDEN_PREPROCESS_CASES:
            with self.subTest(raw=raw):
                self.assertEqual(preprocess_text(raw), expected)

    def test_extremely_long_money_does_not_overflow(self):
        extreme = "harga " + ("9" * 400) + "rb"
        out = preprocess_text(extreme)
        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("harga "))

    def test_defensive_truncation_at_2000_chars(self):
        long_text = ("halo " * 500) + "ekstremtail"
        out = preprocess_text(long_text)
        self.assertLessEqual(len(out), 2000)
        self.assertNotIn("ekstremtail", out)


class TestStandaloneIntentModel(unittest.TestCase):
    def test_artifact_loads_without_version_warnings_and_has_metadata(self):
        load_intent_bundle.cache_clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bundle = load_intent_bundle()
        ver_warnings = [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
        self.assertEqual(len(ver_warnings), 0, f"Unexpected version warnings: {ver_warnings}")
        self.assertIn("model", bundle)
        self.assertEqual(bundle["model_version"], "intent-v6")
        self.assertEqual(len(bundle["labels"]), 6)
        self.assertIn("preprocess_spec", bundle)
        self.assertEqual(bundle["preprocess_spec"].get("function"), "src.preprocess.preprocess_text")

    def test_metrics_json_has_no_local_absolute_paths(self):
        metrics_text = (ROOT_DIR / "artifacts" / "intent_metrics.json").read_text(encoding="utf-8")
        for forbidden in ("B:\\", "b:\\", "b:/", "B:/", "C:\\", "c:\\"):
            self.assertNotIn(forbidden, metrics_text)
        data = json.loads(metrics_text)
        self.assertEqual(data["artifact_path"], "artifacts/intent_model.joblib")

    def test_merged_dataset_integrity_and_zero_split_leakage(self):
        df = pd.read_csv(ROOT_DIR / "data" / "merged_intent_dataset.csv", keep_default_na=False)
        self.assertIn("split", df.columns)
        self.assertEqual(set(df["split"].unique()), {"train_val", "test"})
        self.assertEqual(int(df.duplicated(subset=["text_clean"]).sum()), 0)
        tr_groups = set(df.loc[df["split"] == "train_val", "group_id"])
        te_groups = set(df.loc[df["split"] == "test", "group_id"])
        self.assertTrue(tr_groups.isdisjoint(te_groups))

    def test_predict_all_six_core_intents_pure_ml(self):
        cases = [
            ("order", "Mau kirim kimchi 3 pcs ke Seoul penerima Kim Min-jun"),
            ("faq", "Apakah boleh kirim skincare cair ke Korea Selatan?"),
            ("escalation", "Komplain paket saya rusak dan bocor saat sampai"),
            ("out_of_context", "Bagaimana resep rendang daging sapi yang enak?"),
            ("greeting", "Halo min, selamat sore"),
            ("other", "Oke siap kak, makasih banyak infonya ya"),
        ]
        for expected_intent, text in cases:
            with self.subTest(expected=expected_intent, text=text):
                pred = predict_intent(text)
                self.assertEqual(pred.intent, expected_intent)
                self.assertAlmostEqual(sum(pred.probabilities.values()), 1.0, delta=1e-3)
                self.assertEqual(pred.model_version, "intent-v6")

    def test_pure_ml_ood_non_cargo_queries_classified_as_out_of_context(self):
        ood_queries = [
            "min pulsa telkomsel saya kepotong terus padahal tidak daftar paket",
            "cara buka rekening tabungan bca lewat aplikasi gimana min?",
            "admin cara masukin kode voucher ke akun spotify gimana ya?",
            "gimana cara upgrade kartu simpati dari 3g ke 4g ya kak?",
            "tolong cek dm twitter saya ya min makasih",
            "akun shopee saya tiba-tiba keluar sendiri tidak bisa login, mohon bantuannya",
        ]
        for msg in ood_queries:
            with self.subTest(msg=msg):
                pred = predict_intent(msg)
                self.assertEqual(pred.intent, "out_of_context")

    def test_pure_ml_mixed_intent_and_boundary_cases(self):
        self.assertEqual(
            predict_intent("Halo selamat pagi min, mau tanya kalau kirim kimchi ke Korea boleh ga?").intent,
            "faq",
        )
        self.assertEqual(
            predict_intent("Kenapa baterai lithium lepas sering ditolak kargo udara?").intent,
            "faq",
        )
        self.assertEqual(
            predict_intent("Apa bedanya barang terlarang dan barang terbatas di bea cukai?").intent,
            "faq",
        )
        self.assertEqual(
            predict_intent("Siang min, buka jam berapa sampai jam berapa?").intent,
            "faq",
        )
        self.assertEqual(
            predict_intent("Terima kasih min, barangnya sudah diterima dengan aman di Seoul").intent,
            "other",
        )

    def test_empty_and_zero_known_feature_oov_fallback(self):
        for raw in ("   ", "こんにちは世界 안녕"):
            with self.subTest(raw=raw):
                pred = predict_intent(raw)
                self.assertEqual(pred.intent, "other")
                self.assertEqual(pred.confidence, 0.0)
                self.assertTrue(pred.is_low_confidence)
                self.assertTrue(all(v == 0.0 for v in pred.probabilities.values()))

    def test_sha256_mismatch_raises_before_loading(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model = Path(tmpdir) / "intent_model.joblib"
            shutil.copy2(ROOT_DIR / "artifacts" / "intent_model.joblib", tmp_model)
            tmp_model.with_suffix(".sha256").write_text("0" * 64 + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_intent_bundle(tmp_model)

    def test_save_intent_bundle_atomic_roundtrip(self):
        bundle = load_intent_bundle()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model = Path(tmpdir) / "roundtrip_model.joblib"
            sha = save_intent_bundle(bundle, tmp_model)
            self.assertEqual(len(sha), 64)
            self.assertTrue(tmp_model.with_suffix(".sha256").exists())
            reloaded = load_intent_bundle(tmp_model)
            self.assertEqual(reloaded["model_version"], bundle["model_version"])

    def test_concurrent_load_intent_bundle_is_thread_safe(self):
        load_intent_bundle.cache_clear()
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _: load_intent_bundle(), range(12)))
        self.assertEqual(len(results), 12)
        first = results[0]
        self.assertTrue(all(r is first for r in results))

    def test_prediction_to_dict_is_json_serializable_and_matches_contract(self):
        pred = predict_intent("Apakah boleh kirim kosmetik ke Malaysia?")
        payload = pred.to_dict()
        dumped = json.dumps(payload, ensure_ascii=False)
        parsed = json.loads(dumped)
        self.assertIn(parsed["intent"], VALID_INTENTS)
        self.assertGreaterEqual(parsed["confidence"], 0.0)
        self.assertLessEqual(parsed["confidence"], 1.0)
        self.assertEqual(set(parsed["probabilities"].keys()), set(VALID_INTENTS))
        self.assertIsInstance(parsed["is_low_confidence"], bool)
        self.assertEqual(parsed["model_version"], "intent-v6")


if __name__ == "__main__":
    unittest.main()
