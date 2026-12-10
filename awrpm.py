import math
from collections import Counter, defaultdict
from itertools import combinations
from typing import Dict, List, Set, Tuple, Any
import pandas as pd


def discretize_dataframe(
    df: pd.DataFrame,
    exclude_cols: Tuple[str, ...] = ("record_id", "timestamp", "is_anomaly", "pattern_id"),
    bins: int = 4,
) -> List[Set[str]]:
    """
    Convert a tabular DataFrame into a list of itemsets (one set of 'col=val' strings per row).
    Numeric columns are discretized into quantile bins so any real dataset (e.g., NSL-KDD,
    Credit Card Fraud) works seamlessly alongside synthetic streams.
    """
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    work = df[feature_cols].copy()

    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(work[col]):
            try:
                work[col] = pd.qcut(work[col], q=bins, labels=False, duplicates="drop")
            except ValueError:
                work[col] = work[col].astype(str)
            work[col] = work[col].apply(lambda v: f"{col}_bin{v}")
        else:
            work[col] = work[col].astype(str).apply(lambda v: f"{col}={v}")

    records: List[Set[str]] = []
    for row in work.itertuples(index=False, name=None):
        records.append(set(row))
    return records


def extract_rare_patterns(
    window_records: List[Set[str]],
    min_sup: float,
    min_len: int = 2,
    max_len: int = 3,
    min_count: int = 2,
) -> Dict[Tuple[str, ...], float]:
    """
    Extract rare itemsets of length [min_len, max_len] with 0 < sup(p) < min_sup
    and occurrence count >= min_count.
    """
    w = len(window_records)
    if w == 0:
        return {}

    counts: Counter = Counter()
    for rec in window_records:
        sorted_items = sorted(rec)
        for k in range(min_len, min(max_len, len(sorted_items)) + 1):
            for comb in combinations(sorted_items, k):
                counts[comb] += 1

    rare: Dict[Tuple[str, ...], float] = {}
    for pat, cnt in counts.items():
        if cnt < min_count:
            continue
        sup = cnt / w
        if 0.0 < sup < min_sup:
            rare[pat] = sup
    return rare


class AWRPM:
    """
    Adaptive-Window Rare Pattern Mining (AW-RPM) framework:
      1. Rare-pattern-aware window adaptation (Eqs. 3-7)
      2. Per-pattern lifecycle tracking: New, Emerging, Fading, Expired (Table I)
      3. Multi-criteria tri-factor ranking: Rarity, Recency, Persistence (Eqs. 8-11)
      4. Preventive decision layer with graded reversible actions
    """

    def __init__(
        self,
        min_sup: float = 0.04,
        c_min: int = 2,
        w_init: int = 250,
        w_max: int = 600,
        theta_lo: float = 0.25,
        theta_hi: float = 0.55,
        eta: float = 0.15,
        m_trend: int = 2,
        m_persist: int = 5,
        decay_lambda: float = 0.35,
        alpha: float = 0.30,
        beta: float = 0.40,
        gamma: float = 0.30,
        top_k: int = 10,
        step_size: int = 100,
        benign_context_tokens: Tuple[str, ...] = ("app_version=app_v2.1_update",),
    ):
        self.min_sup = min_sup
        self.c_min = c_min
        self.w_min = max(50, math.ceil(c_min / min_sup))
        self.w_max = max(self.w_min, w_max)
        self.w_t = max(self.w_min, min(w_init, self.w_max))

        self.theta_lo = theta_lo
        self.theta_hi = theta_hi
        self.eta = eta
        self.m_trend = m_trend
        self.m_persist = m_persist
        self.decay_lambda = decay_lambda
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.top_k = top_k
        self.step_size = step_size
        self.benign_context_tokens = set(benign_context_tokens)

        # State across windows
        self.prev_rare: Dict[Tuple[str, ...], float] = {}
        self.history: Dict[Tuple[str, ...], List[float]] = defaultdict(list)
        self.presence_history: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
        self.last_seen: Dict[Tuple[str, ...], int] = {}
        self.stages: Dict[Tuple[str, ...], str] = {}
        self.rise_streak: Dict[Tuple[str, ...], int] = defaultdict(int)
        self.fall_streak: Dict[Tuple[str, ...], int] = defaultdict(int)
        self.absent_streak: Dict[Tuple[str, ...], int] = defaultdict(int)

        # Trace logs for evaluation
        self.window_trace: List[Dict[str, Any]] = []
        self.lost_on_shrink_ratios: List[float] = []

    def _compute_fluctuation(
        self, curr_rare: Dict[Tuple[str, ...], float]
    ) -> float:
        union_pats = set(curr_rare.keys()) | set(self.prev_rare.keys())
        if not union_pats:
            return 0.0
        total_d = 0.0
        for p in union_pats:
            s_curr = curr_rare.get(p, 0.0)
            s_prev = self.prev_rare.get(p, 0.0)
            denom = s_curr + s_prev
            d_p = abs(s_curr - s_prev) / denom if denom > 0 else 0.0
            total_d += d_p
        return total_d / len(union_pats)

    def _adapt_window(self, f_t: float) -> Tuple[int, str]:
        if f_t > self.theta_hi:
            new_w = max(self.w_min, math.floor(self.w_t * (1.0 - self.eta)))
            return new_w, "shrink"
        if f_t < self.theta_lo:
            new_w = min(self.w_max, math.ceil(self.w_t * (1.0 + self.eta)))
            return new_w, "grow"
        return self.w_t, "hold"

    def _update_lifecycle(
        self, t: int, curr_rare: Dict[Tuple[str, ...], float]
    ) -> None:
        tracked = set(self.stages.keys()) | set(curr_rare.keys())
        expired_pats = []

        for p in tracked:
            s_curr = curr_rare.get(p, 0.0)
            s_prev = self.prev_rare.get(p, 0.0)

            self.history[p].append(s_curr)
            if len(self.history[p]) > max(self.m_trend, self.m_persist) + 2:
                self.history[p].pop(0)

            is_present = 1 if p in curr_rare else 0
            self.presence_history[p].append(is_present)
            if len(self.presence_history[p]) > self.m_persist:
                self.presence_history[p].pop(0)

            if is_present:
                self.last_seen[p] = t
                self.absent_streak[p] = 0
                delta = s_curr - s_prev
                if delta > 0:
                    self.rise_streak[p] += 1
                    self.fall_streak[p] = 0
                elif delta < 0:
                    self.fall_streak[p] += 1
                    self.rise_streak[p] = 0
                else:
                    self.rise_streak[p] = 0
                    self.fall_streak[p] = 0

                if p not in self.stages:
                    self.stages[p] = "New"
                elif self.rise_streak[p] >= self.m_trend:
                    self.stages[p] = "Emerging"
                elif self.fall_streak[p] >= self.m_trend:
                    self.stages[p] = "Fading"
            else:
                self.absent_streak[p] += 1
                self.rise_streak[p] = 0
                self.fall_streak[p] += 1
                if self.absent_streak[p] >= self.m_trend:
                    self.stages[p] = "Expired"
                    expired_pats.append(p)
                elif p in self.stages and self.stages[p] == "Emerging":
                    self.stages[p] = "Fading"

        for p in expired_pats:
            self.stages.pop(p, None)
            self.history.pop(p, None)
            self.presence_history.pop(p, None)
            self.last_seen.pop(p, None)
            self.rise_streak.pop(p, None)
            self.fall_streak.pop(p, None)
            self.absent_streak.pop(p, None)

    def _score_patterns(
        self, t: int, curr_rare: Dict[Tuple[str, ...], float]
    ) -> List[Dict[str, Any]]:
        scored = []
        for p, stage in self.stages.items():
            sup = curr_rare.get(p, 0.0)
            rarity = max(0.0, 1.0 - (sup / self.min_sup)) if sup > 0 else 0.0
            recency = math.exp(-self.decay_lambda * (t - self.last_seen[p]))
            pres = self.presence_history[p]
            persistence = sum(pres) / len(pres) if pres else 0.0

            score = (
                self.alpha * rarity
                + self.beta * recency
                + self.gamma * persistence
            )

            # Prevention Layer (graded, reversible action + plain-language reason)
            has_benign_context = any(item in self.benign_context_tokens for item in p)
            if stage == "Emerging" and score >= 0.55 and not has_benign_context:
                action = "Soft step-up (extra verification)"
                reason = f"Support rising for >= {self.m_trend} windows (score={score:.2f}); no benign campaign context."
            elif stage == "Emerging" and has_benign_context:
                action = "Watch (benign context dampened)"
                reason = f"Rising pattern matches known update/campaign context ({', '.join(p)})."
            elif stage == "New":
                action = "Watch closely"
                reason = f"First appearance at support {sup:.4f} (< minSup={self.min_sup})."
            elif stage == "Fading":
                action = "Release restriction"
                reason = f"Support declining; auto-releasing any prior step-up."
            else:
                action = "Monitor"
                reason = f"Stage={stage}, score={score:.2f}."

            scored.append(
                {
                    "pattern": p,
                    "pattern_str": " & ".join(p),
                    "stage": stage,
                    "support": sup,
                    "rarity": rarity,
                    "recency": recency,
                    "persistence": persistence,
                    "score": score,
                    "action": action,
                    "reason": reason,
                    "is_flagged_emerging": int(stage == "Emerging" and not has_benign_context),
                    "is_flagged_any": int(stage in ("New", "Emerging") and not has_benign_context),
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[: self.top_k]

    def run_stream(self, records: List[Set[str]]) -> Dict[str, Any]:
        """
        Process the stream window-by-window, returning per-record anomaly predictions
        and window-level diagnostics.
        """
        n = len(records)
        record_preds = [0] * n
        record_scores = [0.0] * n
        window_outputs: List[Dict[str, Any]] = []

        t = 0
        idx = self.w_t
        prev_action = "hold"

        while idx <= n:
            t += 1
            start_idx = max(0, idx - self.w_t)
            window_slice = records[start_idx:idx]

            curr_rare = extract_rare_patterns(
                window_slice, min_sup=self.min_sup, min_count=self.c_min
            )

            # Measure patterns lost if previous step shrank the window
            if prev_action == "shrink" and self.prev_rare:
                lost = len(set(self.prev_rare.keys()) - set(curr_rare.keys()))
                self.lost_on_shrink_ratios.append(lost / len(self.prev_rare))

            f_t = self._compute_fluctuation(curr_rare)
            self._update_lifecycle(t, curr_rare)
            top_patterns = self._score_patterns(t, curr_rare)

            # Map flagged patterns back to records in the newest step_size slice
            flagged_pats = {
                item["pattern"]: item["score"]
                for item in top_patterns
                if item["is_flagged_any"] == 1
            }
            step_start = max(0, idx - self.step_size)
            for r_i in range(step_start, idx):
                rec = records[r_i]
                best_s = 0.0
                for pat, sc in flagged_pats.items():
                    if all(item in rec for item in pat):
                        best_s = max(best_s, sc)
                if best_s > 0.0:
                    record_preds[r_i] = 1
                    record_scores[r_i] = best_s

            next_w, action = self._adapt_window(f_t)

            self.window_trace.append(
                {
                    "window_id": t,
                    "end_record": idx,
                    "window_size": self.w_t,
                    "fluctuation_Ft": round(f_t, 4),
                    "rare_count": len(curr_rare),
                    "resize_action": action,
                }
            )
            window_outputs.append(
                {
                    "window_id": t,
                    "end_record": idx,
                    "window_size": self.w_t,
                    "fluctuation_Ft": f_t,
                    "top_k": top_patterns,
                }
            )

            self.prev_rare = curr_rare
            self.w_t = next_w
            prev_action = action
            idx += self.step_size

        return {
            "record_preds": record_preds,
            "record_scores": record_scores,
            "window_trace": self.window_trace,
            "window_outputs": window_outputs,
            "lost_on_shrink_ratios": self.lost_on_shrink_ratios,
        }
