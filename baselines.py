import math
from typing import Dict, List, Set, Tuple, Any
from awrpm import extract_rare_patterns, AWRPM

try:
    from river.drift import ADWIN as RiverADWIN
    HAS_RIVER = True
except ImportError:
    HAS_RIVER = False


class _FallbackADWIN:
    """Minimal Hoeffding-style mean-shift detector if river is not installed."""

    def __init__(self, delta: float = 0.002):
        self.delta = delta
        self.window: List[float] = []
        self.drift_detected = False

    def update(self, value: float) -> None:
        self.drift_detected = False
        self.window.append(value)
        n = len(self.window)
        if n < 40:
            return
        mid = n // 2
        m1 = sum(self.window[:mid]) / mid
        m2 = sum(self.window[mid:]) / (n - mid)
        eps = math.sqrt((1.0 / (2 * mid) + 1.0 / (2 * (n - mid))) * math.log(4.0 / self.delta))
        if abs(m1 - m2) > eps:
            self.window = self.window[mid:]
            self.drift_detected = True

    @property
    def width(self) -> int:
        return len(self.window)


class FixedWindowMiner:
    """Baseline 1: Constant sliding window w with binary minSup threshold."""

    def __init__(self, w: int = 250, min_sup: float = 0.04, c_min: int = 2, top_k: int = 10, step_size: int = 100):
        self.w = w
        self.min_sup = min_sup
        self.c_min = c_min
        self.top_k = top_k
        self.step_size = step_size

    def run_stream(self, records: List[Set[str]]) -> Dict[str, Any]:
        n = len(records)
        record_preds = [0] * n
        record_scores = [0.0] * n
        window_trace = []
        window_outputs = []

        t = 0
        idx = self.w
        while idx <= n:
            t += 1
            curr_rare = extract_rare_patterns(
                records[max(0, idx - self.w) : idx], min_sup=self.min_sup, min_count=self.c_min
            )
            ranked = sorted(curr_rare.items(), key=lambda x: x[1])[: self.top_k]
            top_pats = {pat: (1.0 - sup / self.min_sup) for pat, sup in ranked}

            step_start = max(0, idx - self.step_size)
            for r_i in range(step_start, idx):
                rec = records[r_i]
                best_s = 0.0
                for pat, sc in top_pats.items():
                    if all(item in rec for item in pat):
                        best_s = max(best_s, sc)
                if best_s > 0.0:
                    record_preds[r_i] = 1
                    record_scores[r_i] = best_s

            window_trace.append({"window_id": t, "end_record": idx, "window_size": self.w, "rare_count": len(curr_rare)})
            window_outputs.append({
                "window_id": t,
                "end_record": idx,
                "window_size": self.w,
                "top_k": [
                    {"pattern": p, "stage": "Static", "score": 1.0 - s / self.min_sup, "is_flagged_emerging": 0}
                    for p, s in ranked
                ],
            })
            idx += self.step_size

        return {
            "record_preds": record_preds,
            "record_scores": record_scores,
            "window_trace": window_trace,
            "window_outputs": window_outputs,
            "lost_on_shrink_ratios": [],
        }


class ADWINWindowMiner:
    """Baseline 2: ADWIN-style global-statistic adaptive window with binary minSup threshold."""

    def __init__(self, min_sup: float = 0.04, c_min: int = 2, w_min: int = 80, w_max: int = 600, top_k: int = 10, step_size: int = 100):
        self.min_sup = min_sup
        self.c_min = c_min
        self.w_min = w_min
        self.w_max = w_max
        self.top_k = top_k
        self.step_size = step_size
        self.adwin = RiverADWIN() if HAS_RIVER else _FallbackADWIN()

    def run_stream(self, records: List[Set[str]]) -> Dict[str, Any]:
        n = len(records)
        record_preds = [0] * n
        record_scores = [0.0] * n
        window_trace = []
        window_outputs = []
        lost_ratios = []
        prev_rare: Dict[Tuple[str, ...], float] = {}
        prev_w = self.w_min

        t = 0
        for idx, rec in enumerate(records, start=1):
            # Monitor global record statistic (number of unique tokens / normalized length)
            global_stat = len(rec) / 15.0
            self.adwin.update(global_stat)

            if idx >= self.w_min and idx % self.step_size == 0:
                t += 1
                w_curr = max(self.w_min, min(self.w_max, int(self.adwin.width) or self.w_min))
                curr_rare = extract_rare_patterns(
                    records[max(0, idx - w_curr) : idx], min_sup=self.min_sup, min_count=self.c_min
                )
                if w_curr < prev_w and prev_rare:
                    lost = len(set(prev_rare.keys()) - set(curr_rare.keys()))
                    lost_ratios.append(lost / len(prev_rare))

                ranked = sorted(curr_rare.items(), key=lambda x: x[1])[: self.top_k]
                top_pats = {pat: (1.0 - sup / self.min_sup) for pat, sup in ranked}

                step_start = max(0, idx - self.step_size)
                for r_i in range(step_start, idx):
                    r_set = records[r_i]
                    best_s = 0.0
                    for pat, sc in top_pats.items():
                        if all(item in r_set for item in pat):
                            best_s = max(best_s, sc)
                    if best_s > 0.0:
                        record_preds[r_i] = 1
                        record_scores[r_i] = best_s

                window_trace.append({"window_id": t, "end_record": idx, "window_size": w_curr, "rare_count": len(curr_rare)})
                window_outputs.append({
                    "window_id": t,
                    "end_record": idx,
                    "window_size": w_curr,
                    "top_k": [
                        {"pattern": p, "stage": "Static", "score": 1.0 - s / self.min_sup, "is_flagged_emerging": 0}
                        for p, s in ranked
                    ],
                })
                prev_rare = curr_rare
                prev_w = w_curr

        return {
            "record_preds": record_preds,
            "record_scores": record_scores,
            "window_trace": window_trace,
            "window_outputs": window_outputs,
            "lost_on_shrink_ratios": lost_ratios,
        }


class SupportOnlyAWRPM(AWRPM):
    """Baseline 3 (Ablation): AW-RPM windowing, but patterns ranked by rarity/support alone."""

    def __init__(self, **kwargs):
        kwargs.update({"alpha": 1.0, "beta": 0.0, "gamma": 0.0})
        super().__init__(**kwargs)
