"""Training, evaluation, calibration, and threshold selection pipeline for GO Saudagar Intent Classifier.

Memenuhi butir Checklist Asah 2026 (Next-Gen AI Engineer) & docs/02-teknis/03-model-ai.md:
- D4  : Model AI dilatih sendiri (scikit-learn, bukan model siap pakai & bukan AutoML).
- D5  : Preprocessing teks identik untuk training & serving + uji ablasi (basic vs full).
- D8  : Perbandingan kandidat model (LogReg, Calibrated LogReg, Calibrated LinearSVC, ComplementNB).
- D12 : Pemeriksaan ketidakseimbangan kelas & evaluasi class_weight='balanced'.
- D13 : Tuning hyperparameter manual (GridSearchCV + StratifiedGroupKFold) & catatan dampaknya.
- D14 : Hold-out test set beku (kolom `split`), group-aware, dibuka sekali di akhir.
- D19 : 6 intent kontrak + kalibrasi probabilitas & ambang confidence dari OOF (bukan test set).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.merge_data import ARTIFACTS_DIR, DATA_DIR, ROOT_DIR, VALID_INTENTS, merge_datasets

RANDOM_STATE = 42
MODEL_VERSION = "intent-v6"
MINORITY_INTENTS = ("order", "greeting", "out_of_context")
PREPROCESS_SPEC = {"function": "src.preprocess.preprocess_text", "max_input_chars": 2000}


def _calibration_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def build_feature_union(
    word_ngram: tuple[int, int] = (1, 2),
    char_ngram: tuple[int, int] = (2, 5),
    min_df: int = 1,
) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(ngram_range=word_ngram, min_df=min_df, sublinear_tf=True, max_features=15000),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=char_ngram,
                    min_df=min_df,
                    sublinear_tf=True,
                    max_features=25000,
                ),
            ),
        ]
    )


def build_candidate_pipelines() -> dict[str, Pipeline]:
    return {
        "LogisticRegression": Pipeline(
            [
                ("features", build_feature_union()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "LogisticRegression_Calibrated": Pipeline(
            [
                ("features", build_feature_union()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
                        cv=_calibration_cv(),
                        method="sigmoid",
                    ),
                ),
            ]
        ),
        "LinearSVC_Calibrated": Pipeline(
            [
                ("features", build_feature_union()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
                        cv=_calibration_cv(),
                        method="sigmoid",
                    ),
                ),
            ]
        ),
        "ComplementNB": Pipeline(
            [
                ("features", build_feature_union()),
                ("clf", ComplementNB(alpha=1.0)),
            ]
        ),
    }


def save_intent_bundle(bundle: dict, model_path: Path = ARTIFACTS_DIR / "intent_model.joblib") -> str:
    """Simpan bundle .joblib dan tulis .sha256 pasangannya secara konsisten (tidak pernah desinkron)."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)
    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model_path.with_suffix(".sha256").write_text(sha256 + "\n", encoding="utf-8")
    return sha256


def _compute_calibration_metrics(
    y_true: np.ndarray, probs: np.ndarray, classes: list[str], n_bins: int = 10
) -> dict[str, float]:
    n = len(y_true)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_true_idx = np.array([class_to_idx[str(lbl)] for lbl in y_true])

    one_hot = np.zeros((n, len(classes)), dtype=float)
    one_hot[np.arange(n), y_true_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    ll = float(log_loss(y_true_idx, probs, labels=list(range(len(classes)))))

    pred_idx = np.argmax(probs, axis=1)
    confs = probs[np.arange(n), pred_idx]
    correct = (pred_idx == y_true_idx).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(confs[mask].mean()))

    return {"log_loss": round(ll, 4), "ece": round(float(ece), 4), "brier": round(brier, 4)}


def _evaluate_cv_group(
    pipe: Pipeline, X: pd.Series, y: pd.Series, groups: pd.Series, n_splits: int = 5
) -> dict[str, float]:
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    macro_f1s, accs, min_f1s, train_f1s = [], [], [], []
    for tr_idx, va_idx in cv.split(X, y, groups):
        est = clone(pipe)
        est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        preds = est.predict(X.iloc[va_idx])
        tr_preds = est.predict(X.iloc[tr_idx])
        y_va = y.iloc[va_idx]
        macro_f1s.append(f1_score(y_va, preds, average="macro", zero_division=0))
        accs.append(accuracy_score(y_va, preds))
        min_f1s.append(f1_score(y_va, preds, labels=list(MINORITY_INTENTS), average="macro", zero_division=0))
        train_f1s.append(f1_score(y.iloc[tr_idx], tr_preds, average="macro", zero_division=0))
    cv_mean = float(np.mean(macro_f1s))
    tr_mean = float(np.mean(train_f1s))
    return {
        "cv_macro_f1_mean": round(cv_mean, 4),
        "cv_macro_f1_std": round(float(np.std(macro_f1s)), 4),
        "cv_accuracy_mean": round(float(np.mean(accs)), 4),
        "cv_minority_f1_mean": round(float(np.mean(min_f1s)), 4),
        "train_macro_f1_mean": round(tr_mean, 4),
        "overfitting_gap_macro_f1": round(tr_mean - cv_mean, 4),
    }


def _collect_oof_predictions(
    pipe: Pipeline, X: pd.Series, y: pd.Series, groups: pd.Series, n_splits: int = 5
) -> dict:
    """Kumpulkan prediksi & probabilitas Out-Of-Fold (OOF) menggunakan clone() per fold."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    n = len(X)
    classes: list[str] | None = None
    oof_probs: np.ndarray | None = None
    y_pred_list = [""] * n

    for tr_idx, va_idx in cv.split(X, y, groups):
        est = clone(pipe)
        est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        probs = est.predict_proba(X.iloc[va_idx])
        if classes is None:
            classes = [str(c) for c in est.classes_]
            oof_probs = np.zeros((n, len(classes)), dtype=float)
        oof_probs[va_idx] = probs
        best_idx = np.argmax(probs, axis=1)
        for pos, bi in zip(va_idx, best_idx):
            y_pred_list[pos] = classes[int(bi)]

    assert classes is not None and oof_probs is not None
    y_true_arr = y.to_numpy().astype(str)
    y_pred_arr = np.array(y_pred_list, dtype=str)
    confs_arr = np.max(oof_probs, axis=1)

    cal = _compute_calibration_metrics(y_true_arr, oof_probs, classes)
    oof_macro_f1 = round(float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4)

    return {
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
        "conf": confs_arr,
        "probs": oof_probs,
        "classes": classes,
        "oof_macro_f1": oof_macro_f1,
        "oof_log_loss": cal["log_loss"],
        "oof_ece": cal["ece"],
        "oof_brier": cal["brier"],
    }


def _build_oof_threshold_curve(y_true: np.ndarray, y_pred: np.ndarray, conf: np.ndarray) -> list[dict[str, float]]:
    rows = []
    for th in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        mask = conf >= th
        coverage = float(mask.mean())
        acc_above = float((y_true[mask] == y_pred[mask]).mean()) if mask.any() else 0.0
        rows.append(
            {
                "threshold": th,
                "coverage_pct": round(coverage * 100, 2),
                "accuracy_above_threshold_pct": round(acc_above * 100, 2),
                "low_confidence_pct": round((1.0 - coverage) * 100, 2),
            }
        )
    return rows


def _select_thresholds_from_oof(y_true: np.ndarray, y_pred: np.ndarray, conf: np.ndarray) -> tuple[dict[str, float], dict]:
    grid = [round(0.45 + 0.05 * i, 2) for i in range(10)]  # 0.45 .. 0.90
    bypass_mask_cls = np.isin(y_pred, ["greeting", "out_of_context"])

    bypass_curve = []
    selected_bypass = None
    for th in grid:
        if th < 0.55:
            continue
        m = bypass_mask_cls & (conf >= th)
        cnt = int(m.sum())
        prec = float((y_true[m] == y_pred[m]).mean()) if cnt > 0 else 0.0
        cov_pct = round(cnt / max(int(bypass_mask_cls.sum()), 1) * 100, 2)
        bypass_curve.append({"threshold": th, "count": cnt, "precision": round(prec, 4), "route_coverage_pct": cov_pct})
        if selected_bypass is None and cnt >= 10 and prec >= 0.985:
            selected_bypass = th
    if selected_bypass is None:
        selected_bypass = 0.75

    specialist_curve = []
    selected_specialist = None
    for th in grid:
        m = conf >= th
        cnt = int(m.sum())
        acc = float((y_true[m] == y_pred[m]).mean()) if cnt > 0 else 0.0
        cov_pct = round(cnt / len(y_true) * 100, 2)
        specialist_curve.append({"threshold": th, "count": cnt, "accuracy": round(acc, 4), "coverage_pct": cov_pct})
        if selected_specialist is None and cnt > 0 and acc >= 0.88:
            selected_specialist = th
    if selected_specialist is None:
        selected_specialist = 0.60

    thresholds = {
        "bypass_llm_threshold": float(selected_bypass),
        "route_specialist_threshold": float(selected_specialist),
    }
    details = {
        "note": "Ambang ini adalah rekomendasi berbasis OOF untuk AI service; model_intent tidak melakukan routing.",
        "rule": {
            "bypass": "smallest th >= 0.55 on OOF greeting/out_of_context with count >= 10 and precision >= 0.985 (fallback 0.75)",
            "route_specialist": "smallest th >= 0.45 on OOF all predictions with accuracy >= 0.88 (fallback 0.60)",
        },
        "selected": thresholds,
        "bypass_route_oof_curve": bypass_curve,
        "specialist_oof_curve": specialist_curve,
    }
    return thresholds, details


def _verify_no_stif_pair_leakage(df_train: pd.DataFrame, df_test: pd.DataFrame) -> int:
    """Pastikan nol pasangan paralel STIF (id+1, informal->formal, sim>=0.12) terbelah antar-split."""
    stif_all = pd.concat([df_train.assign(_split="train"), df_test.assign(_split="test")], ignore_index=True)
    stif_all = stif_all[stif_all["dataset_asal"] == "stif_indonesia_cleaned.csv"].sort_values("id").reset_index(drop=True)
    if stif_all.empty:
        return 0
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    X = vec.fit_transform(stif_all["text_clean"].tolist())
    ids = stif_all["id"].astype(int).tolist()
    srcs = stif_all["sumber_data"].tolist()
    splits = stif_all["_split"].tolist()
    leaked = 0
    for i in range(len(stif_all) - 1):
        if ids[i + 1] - ids[i] == 1 and srcs[i] == "stif_indonesia_informal" and srcs[i + 1] == "stif_indonesia_formal":
            sim = float(cosine_similarity(X[i], X[i + 1])[0, 0])
            if sim >= 0.12 and splits[i] != splits[i + 1]:
                leaked += 1
    if leaked > 0:
        raise RuntimeError(f"STIF parallel pair leakage detected across train/test: {leaked} pairs")
    return leaked


def load_frozen_split(remake_merged: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Muat dataset gabungan dengan kolom `split` beku, lalu kembalikan (df, df_train, df_test, merge_stats)."""
    merged_path = DATA_DIR / "merged_intent_dataset.csv"
    if remake_merged or not merged_path.exists():
        df, merge_stats = merge_datasets()
    else:
        df = pd.read_csv(merged_path, keep_default_na=False)
        if "split" not in df.columns:
            df, merge_stats = merge_datasets()
        else:
            intent_counts = df["intent"].value_counts().to_dict()
            max_c, min_c = max(intent_counts.values()), min(intent_counts.values())
            merge_stats = {
                "merged_total_rows": len(df),
                "unique_groups": int(df["group_id"].nunique()),
                "intent_distribution": intent_counts,
                "imbalance_ratio_max_min": round(max_c / min_c, 2),
                "source_distribution": df["sumber_data"].value_counts().to_dict(),
                "split_distribution": df["split"].value_counts().to_dict(),
                "output_path": merged_path.relative_to(ROOT_DIR).as_posix(),
            }

    df_train = (
        df[df["split"] == "train_val"].sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    )
    df_test = df[df["split"] == "test"].reset_index(drop=True)
    return df, df_train, df_test, merge_stats


def run_training_pipeline(remake_merged: bool = True, verbose: bool = True) -> dict:
    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df, df_train, df_test, merge_stats = load_frozen_split(remake_merged=remake_merged)
    merged_path = DATA_DIR / "merged_intent_dataset.csv"
    dataset_sha256 = hashlib.sha256(merged_path.read_bytes()).hexdigest()
    log(f"[1/6] Dataset: {len(df)} rows | train_val={len(df_train)} | test={len(df_test)} | groups={df['group_id'].nunique()}")

    # =========================================================================
    # 1. VERIFIKASI SPLIT BEKU (0 group overlap, 0 kebocoran pasangan STIF)
    # =========================================================================
    overlap = set(df_train["group_id"]).intersection(set(df_test["group_id"]))
    if overlap:
        raise RuntimeError(f"Data leakage detected! Overlapping groups: {len(overlap)}")
    stif_pair_leakage = _verify_no_stif_pair_leakage(df_train, df_test)

    X_tr, y_tr, g_tr = df_train["text_clean"], df_train["intent"], df_train["group_id"]

    # =========================================================================
    # 2. EKSPERIMEN ABLASI PREPROCESSING (D5) pada train_val
    # =========================================================================
    log("[2/6] D5 preprocessing ablation & D12 imbalance experiment...")
    ablation_basic = _evaluate_cv_group(build_candidate_pipelines()["LogisticRegression"], df_train["text_basic"], y_tr, g_tr)
    ablation_full = _evaluate_cv_group(build_candidate_pipelines()["LogisticRegression"], X_tr, y_tr, g_tr)

    # =========================================================================
    # 3. EKSPERIMEN PENANGANAN IMBALANCE (D12) pada train_val
    # =========================================================================
    logreg_unweighted = Pipeline(
        [
            ("features", build_feature_union()),
            ("clf", LogisticRegression(max_iter=2000, class_weight=None, random_state=RANDOM_STATE)),
        ]
    )
    imbalance_none = _evaluate_cv_group(logreg_unweighted, X_tr, y_tr, g_tr)
    imbalance_balanced = ablation_full

    # =========================================================================
    # 4. PERBANDINGAN 4 KANDIDAT MODEL BASELINE (D8) pada train_val
    # =========================================================================
    log("[3/6] D8 baseline candidate comparison (5-fold StratifiedGroupKFold)...")
    cv_comparison: dict[str, dict] = {}
    for name, pipe in build_candidate_pipelines().items():
        cv_comparison[name] = _evaluate_cv_group(pipe, X_tr, y_tr, g_tr)

    # =========================================================================
    # 5. TUNING HYPERPARAMETER MANUAL (D13 - GridSearchCV, bukan AutoML)
    # =========================================================================
    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    logreg_grid = GridSearchCV(
        estimator=build_candidate_pipelines()["LogisticRegression"],
        param_grid={
            "features__char_tfidf__ngram_range": [(2, 5), (3, 5)],
            "features__char_tfidf__min_df": [1, 2],
            "clf__C": [0.25, 0.5, 1.0, 2.0, 5.0],
        },
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=1,
    )
    logreg_cal_grid = GridSearchCV(
        estimator=build_candidate_pipelines()["LogisticRegression_Calibrated"],
        param_grid={
            "features__char_tfidf__ngram_range": [(2, 5), (3, 5)],
            "features__char_tfidf__min_df": [1, 2],
            "clf__estimator__C": [0.25, 0.5, 1.0, 2.0],
        },
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=1,
    )
    svc_grid = GridSearchCV(
        estimator=build_candidate_pipelines()["LinearSVC_Calibrated"],
        param_grid={
            "features__char_tfidf__ngram_range": [(2, 5), (3, 5)],
            "features__char_tfidf__min_df": [1, 2],
            "clf__estimator__C": [0.25, 0.5, 1.0, 1.5],
        },
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=1,
    )

    log("[4/6] D13 manual GridSearchCV (LogReg, Calibrated LogReg, Calibrated LinearSVC)...")
    logreg_grid.fit(X_tr, y_tr, groups=g_tr)
    logreg_cal_grid.fit(X_tr, y_tr, groups=g_tr)
    svc_grid.fit(X_tr, y_tr, groups=g_tr)

    tuned_candidates: dict[str, tuple[GridSearchCV, str]] = {
        "LogisticRegression_Tuned": (logreg_grid, "LogisticRegression"),
        "LogisticRegression_Calibrated_Tuned": (logreg_cal_grid, "LogisticRegression_Calibrated"),
        "LinearSVC_Calibrated_Tuned": (svc_grid, "LinearSVC_Calibrated"),
    }

    log("[5/6] OOF calibration, objective model selection & threshold curve (test set still locked)...")
    oof_payloads: dict[str, dict] = {}
    tuning_results: dict[str, dict] = {}
    for cand_name, (grid, base_name) in tuned_candidates.items():
        best_est = grid.best_estimator_
        oof_res = _collect_oof_predictions(best_est, X_tr, y_tr, g_tr)
        oof_payloads[cand_name] = oof_res
        full_train_f1 = float(f1_score(y_tr, best_est.predict(X_tr), average="macro", zero_division=0))
        cv_after = float(grid.best_score_)
        tuning_results[cand_name] = {
            "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in grid.best_params_.items()},
            "cv_macro_f1_before": cv_comparison[base_name]["cv_macro_f1_mean"],
            "cv_macro_f1_after": round(cv_after, 4),
            "delta_macro_f1": round(cv_after - cv_comparison[base_name]["cv_macro_f1_mean"], 4),
            "full_train_macro_f1": round(full_train_f1, 4),
            "overfitting_gap_macro_f1": round(full_train_f1 - cv_after, 4),
            "oof_macro_f1": oof_res["oof_macro_f1"],
            "oof_log_loss": oof_res["oof_log_loss"],
            "oof_ece": oof_res["oof_ece"],
            "oof_brier": oof_res["oof_brier"],
        }

    # Seleksi model objektif berbasis CV + kalibrasi OOF (SEBELUM membuka test set)
    max_cv_f1 = max(v["cv_macro_f1_after"] for v in tuning_results.values())
    within_margin = [k for k, v in tuning_results.items() if v["cv_macro_f1_after"] >= max_cv_f1 - 0.015]
    well_calibrated = [k for k in within_margin if tuning_results[k]["oof_ece"] <= 0.15]
    if well_calibrated:
        best_name = max(
            well_calibrated,
            key=lambda k: (tuning_results[k]["oof_macro_f1"], -tuning_results[k]["oof_log_loss"]),
        )
        selection_rule = "cv_within_0.015_and_oof_ece<=0.15 -> max_oof_macro_f1 (tie: min_oof_log_loss)"
    else:
        best_name = min(within_margin, key=lambda k: tuning_results[k]["oof_log_loss"])
        selection_rule = "cv_within_0.015 -> min_oof_log_loss"
    best_oof = oof_payloads[best_name]

    # =========================================================================
    # 6. AMBANG CONFIDENCE DARI OOF (D19) — rekomendasi untuk AI service
    # =========================================================================
    threshold_curve = _build_oof_threshold_curve(best_oof["y_true"], best_oof["y_pred"], best_oof["conf"])
    routing_thresholds, threshold_selection_details = _select_thresholds_from_oof(
        best_oof["y_true"], best_oof["y_pred"], best_oof["conf"]
    )

    # =========================================================================
    # 7. EVALUASI FINAL PADA HOLD-OUT TEST SET (D8, D14 - dibuka SEKALI)
    # =========================================================================
    log("[6/6] Final evaluation on frozen held-out test set (opened once)...")
    final_models: dict[str, Pipeline] = {
        **build_candidate_pipelines(),
        **{k: clone(v[0].best_estimator_) for k, v in tuned_candidates.items()},
    }
    test_comparison: dict[str, dict] = {}
    best_estimator: Pipeline | None = None
    best_test_preds = None
    best_test_probs = None
    best_classes: list[str] | None = None

    for name, pipe in final_models.items():
        est = clone(pipe)
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        train_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        preds = est.predict(df_test["text_clean"])
        infer_ms_per_sample = ((time.perf_counter() - t1) * 1000.0) / max(len(df_test), 1)
        probs = est.predict_proba(df_test["text_clean"])
        classes = [str(c) for c in est.classes_]
        cal_test = _compute_calibration_metrics(df_test["intent"].to_numpy().astype(str), probs, classes)

        tmp_path = ARTIFACTS_DIR / f"_tmp_{name}.joblib"
        try:
            joblib.dump(est, tmp_path, compress=3)
            size_kb = round(tmp_path.stat().st_size / 1024.0, 1)
        finally:
            tmp_path.unlink(missing_ok=True)

        test_comparison[name] = {
            "test_macro_f1": round(float(f1_score(df_test["intent"], preds, average="macro", zero_division=0)), 4),
            "test_weighted_f1": round(float(f1_score(df_test["intent"], preds, average="weighted", zero_division=0)), 4),
            "test_accuracy": round(float(accuracy_score(df_test["intent"], preds)), 4),
            "test_log_loss": cal_test["log_loss"],
            "test_ece": cal_test["ece"],
            "test_brier": cal_test["brier"],
            "train_time_ms": round(train_ms, 1),
            "infer_ms_per_sample": round(infer_ms_per_sample, 4),
            "model_size_kb": size_kb,
        }
        if name == best_name:
            best_estimator = est
            best_test_preds = preds
            best_test_probs = probs
            best_classes = classes

    assert best_estimator is not None and best_test_preds is not None
    assert best_test_probs is not None and best_classes is not None
    best_test_confs = np.max(best_test_probs, axis=1)
    y_test_arr = df_test["intent"].to_numpy().astype(str)
    y_pred_arr = np.array(best_test_preds, dtype=str)

    bypass_th = routing_thresholds["bypass_llm_threshold"]
    spec_th = routing_thresholds["route_specialist_threshold"]
    bypass_mask = np.isin(y_pred_arr, ["greeting", "out_of_context"]) & (best_test_confs >= bypass_th)
    spec_mask = best_test_confs >= spec_th
    test_threshold_perf = {
        "bypass_threshold": bypass_th,
        "test_bypass_count": int(bypass_mask.sum()),
        "test_bypass_coverage_pct": round(float(bypass_mask.mean() * 100), 2),
        "test_bypass_precision_pct": round(float((y_test_arr[bypass_mask] == y_pred_arr[bypass_mask]).mean() * 100), 2)
        if bypass_mask.any()
        else None,
        "specialist_threshold": spec_th,
        "test_specialist_count": int(spec_mask.sum()),
        "test_specialist_coverage_pct": round(float(spec_mask.mean() * 100), 2),
        "test_specialist_accuracy_pct": round(float((y_test_arr[spec_mask] == y_pred_arr[spec_mask]).mean() * 100), 2)
        if spec_mask.any()
        else None,
    }

    labels_sorted = list(VALID_INTENTS)
    cls_report = classification_report(
        df_test["intent"], best_test_preds, labels=labels_sorted, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(df_test["intent"], best_test_preds, labels=labels_sorted)
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels_sorted], columns=[f"pred_{l}" for l in labels_sorted])
    cm_df.to_csv(ARTIFACTS_DIR / "confusion_matrix.csv", encoding="utf-8")

    misclassified = []
    for i in np.where(y_test_arr != y_pred_arr)[0]:
        misclassified.append(
            {
                "dataset_asal": str(df_test.loc[i, "dataset_asal"]),
                "id": int(df_test.loc[i, "id"]),
                "text": str(df_test.loc[i, "text"]),
                "true": str(y_test_arr[i]),
                "pred": str(y_pred_arr[i]),
                "confidence": round(float(best_test_confs[i]), 4),
            }
        )

    # =========================================================================
    # 8. SIMPAN BUNDLE MODEL TERBAIK (atomik .joblib + .sha256) & METRIK
    # =========================================================================
    # Omit volatile trained_at from the joblib bundle so repeated runs produce an identical SHA-256
    trained_at = datetime.now(timezone.utc).isoformat()
    model_path = ARTIFACTS_DIR / "intent_model.joblib"
    bundle = {
        "model": best_estimator,
        "model_name": best_name,
        "model_version": MODEL_VERSION,
        "labels": labels_sorted,
        "preprocess_spec": PREPROCESS_SPEC,
        "routing_thresholds": routing_thresholds,
        "trained_rows": len(df_train),
        "test_rows": len(df_test),
        "test_macro_f1": test_comparison[best_name]["test_macro_f1"],
        "test_ece": test_comparison[best_name]["test_ece"],
        "sklearn_version": sklearn.__version__,
        "dataset_sha256": dataset_sha256,
        "selection_rule": selection_rule,
    }
    model_sha256 = save_intent_bundle(bundle, model_path)

    report = {
        "model_version": MODEL_VERSION,
        "selected_model": best_name,
        "selection_rule": selection_rule,
        "sklearn_version": sklearn.__version__,
        "dataset_sha256": dataset_sha256,
        "model_sha256": model_sha256,
        "trained_at": trained_at,
        "preprocess_spec": PREPROCESS_SPEC,
        "merge_summary": merge_stats,
        "split_summary": {
            "split_source": "frozen column `split` in data/merged_intent_dataset.csv",
            "train_val_rows": len(df_train),
            "test_rows": len(df_test),
            "group_overlap": len(overlap),
            "stif_parallel_pair_leakage": stif_pair_leakage,
            "train_intent_counts": df_train["intent"].value_counts().to_dict(),
            "test_intent_counts": df_test["intent"].value_counts().to_dict(),
        },
        "d5_preprocessing_ablation_cv": {
            "basic_preprocessing": ablation_basic,
            "full_preprocessing": ablation_full,
            "delta_macro_f1": round(ablation_full["cv_macro_f1_mean"] - ablation_basic["cv_macro_f1_mean"], 4),
        },
        "d12_imbalance_experiment_cv": {
            "class_weight_none": imbalance_none,
            "class_weight_balanced": imbalance_balanced,
            "delta_macro_f1": round(imbalance_balanced["cv_macro_f1_mean"] - imbalance_none["cv_macro_f1_mean"], 4),
            "delta_minority_f1": round(
                imbalance_balanced["cv_minority_f1_mean"] - imbalance_none["cv_minority_f1_mean"], 4
            ),
        },
        "d8_baseline_cv_comparison": cv_comparison,
        "d13_hyperparameter_tuning_cv": tuning_results,
        "d19_oof_confidence_threshold_curve": threshold_curve,
        "d19_routing_threshold_selection": threshold_selection_details,
        "routing_thresholds": routing_thresholds,
        "d8_d14_holdout_test_comparison": test_comparison,
        "d14_best_model_calibration_test": {
            "test_log_loss": test_comparison[best_name]["test_log_loss"],
            "test_ece": test_comparison[best_name]["test_ece"],
            "test_brier": test_comparison[best_name]["test_brier"],
            "threshold_performance": test_threshold_perf,
        },
        "d14_best_model_per_class_test": {
            lbl: {
                "precision": round(float(cls_report[lbl]["precision"]), 4),
                "recall": round(float(cls_report[lbl]["recall"]), 4),
                "f1": round(float(cls_report[lbl]["f1-score"]), 4),
                "support": int(cls_report[lbl]["support"]),
            }
            for lbl in labels_sorted
        },
        "d14_error_analysis_misclassified_test": misclassified,
        "artifact_path": model_path.relative_to(ROOT_DIR).as_posix(),
        "artifact_size_kb": round(model_path.stat().st_size / 1024.0, 1),
    }

    metrics_path = ARTIFACTS_DIR / "intent_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_training_pipeline()
    print("=== TRAINING COMPLETE ===")
    print("Selected model:", res["selected_model"], "| Rule:", res["selection_rule"])
    print("Recommended thresholds:", res["routing_thresholds"])
    print("Artifact size (KB):", res["artifact_size_kb"])
    print("\n--- D13 Hyperparameter Tuning & OOF Calibration ---")
    print(json.dumps(res["d13_hyperparameter_tuning_cv"], indent=2))
    print("\n--- D8 & D14 Hold-Out Test Comparison ---")
    print(json.dumps(res["d8_d14_holdout_test_comparison"], indent=2))
    print("\n--- D14 Best Model Per-Class Test ---")
    print(json.dumps(res["d14_best_model_per_class_test"], indent=2))
    print("\n--- D14 Misclassified Test Rows ---")
    print(json.dumps(res["d14_error_analysis_misclassified_test"], indent=2, ensure_ascii=False))
