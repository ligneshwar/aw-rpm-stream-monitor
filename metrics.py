import math
import time
import tracemalloc
from typing import Dict, List, Callable, Any
import pandas as pd

try:
    from sklearn.metrics import precision_score, recall_score, f1_score, ndcg_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def _calc_prf(y_true: List[int], y_pred: List[int]):
    if HAS_SKLEARN:
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        return float(p), float(r), float(f1)

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def _calc_ndcg(y_true_rel: List[int], y_scores: List[float], k: int = 10) -> float:
    if not y_true_rel:
        return 0.0
    if HAS_SKLEARN and len(y_true_rel) > 1:
        return float(ndcg_score([y_true_rel], [y_scores], k=k))
    # Pure-Python NDCG@k fallback
    paired = sorted(zip(y_scores, y_true_rel), key=lambda x: x[0], reverse=True)[:k]
    dcg = sum(rel / math.log2(i + 2) for i, (_, rel) in enumerate(paired))
    ideal = sorted(y_true_rel, reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_method(
    name: str,
    runner_fn: Callable[[], Dict[str, Any]],
    df: pd.DataFrame,
    gt_df: pd.DataFrame | None = None,
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    Execute a miner while profiling throughput and peak memory, then compute all 5
    IEEE evaluation metric groups.
    """
    tracemalloc.start()
    t0 = time.perf_counter()
    out = runner_fn()
    elapsed = max(1e-6, time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    y_true = df["is_anomaly"].astype(int).tolist()
    y_pred = out["record_preds"]
    y_scores = out["record_scores"]

    precision, recall, f1 = _calc_prf(y_true, y_pred)

    # 2. Earliness: Detection Delay (records from anomaly start_idx to first flagged record)
    delays = []
    if gt_df is not None:
        anom_gt = gt_df[gt_df["is_anomaly"] == 1]
        for _, row in anom_gt.iterrows():
            s_idx = int(row["start_idx"]) - 1
            e_idx = int(row["end_idx"])
            first_hit = next((i for i in range(s_idx, min(e_idx, len(y_pred))) if y_pred[i] == 1), None)
            if first_hit is not None:
                delays.append(first_hit - s_idx)
    avg_delay = sum(delays) / len(delays) if delays else float("nan")

    # 3. Window behavior: % of rare patterns lost after shrink
    lost_ratios = out.get("lost_on_shrink_ratios", [])
    avg_lost_pct = (sum(lost_ratios) / len(lost_ratios) * 100.0) if lost_ratios else 0.0

    # 4. Ranking quality: Precision@k and NDCG@k over top-k scored records
    ranked_idx = sorted(range(len(y_scores)), key=lambda i: y_scores[i], reverse=True)[:top_k]
    p_at_k = sum(y_true[i] for i in ranked_idx) / top_k if top_k > 0 else 0.0
    ndcg_at_k = _calc_ndcg(y_true, y_scores, k=top_k)

    # 5. Resources & Benign Surge False Flags
    throughput = len(df) / elapsed
    peak_mb = peak_bytes / (1024 * 1024)
    benign_false_flags = 0
    if "pattern_id" in df.columns:
        benign_mask = df["pattern_id"].astype(str).str.startswith("B")
        benign_false_flags = sum(1 for is_b, yp in zip(benign_mask, y_pred) if is_b and yp == 1)

    return {
        "Method": name,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "Avg_Delay_Records": round(avg_delay, 1) if not math.isnan(avg_delay) else None,
        "Lost_On_Shrink_%": round(avg_lost_pct, 2),
        f"Precision@{top_k}": round(p_at_k, 4),
        f"NDCG@{top_k}": round(ndcg_at_k, 4),
        "Throughput_rec_s": round(throughput, 1),
        "Peak_Mem_MB": round(peak_mb, 2),
        "Benign_False_Flags": benign_false_flags,
        "_raw": out,
    }
