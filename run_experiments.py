import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt

from awrpm import AWRPM, discretize_dataframe
from baselines import FixedWindowMiner, ADWINWindowMiner, SupportOnlyAWRPM
from metrics import evaluate_method


def main():
    parser = argparse.ArgumentParser(description="Run AW-RPM vs Baselines Benchmark")
    parser.add_argument(
        "--csv",
        default="/working_dir/c_59c56ea77e323ef5/artifacts/file_generation/ttl=63d/output/awrpm_synthetic_10k.csv",
        help="Path to stream CSV",
    )
    parser.add_argument(
        "--gt",
        default="/working_dir/c_59c56ea77e323ef5/artifacts/file_generation/ttl=63d/output/awrpm_ground_truth_10k.csv",
        help="Optional path to ground-truth events CSV",
    )
    parser.add_argument(
        "--out_dir",
        default="/working_dir/c_59c56ea77e323ef5/artifacts/file_generation/ttl=63d/output",
        help="Directory to save results CSV and plots",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    gt_df = pd.read_csv(args.gt) if args.gt and os.path.exists(args.gt) else None
    records = discretize_dataframe(df)

    common_params = dict(min_sup=0.04, c_min=2, step_size=100, top_k=10)

    runners = [
        ("AW-RPM (Full)", lambda: AWRPM(**common_params, w_init=250, w_max=600).run_stream(records)),
        ("Fixed Window (w=250)", lambda: FixedWindowMiner(w=250, **common_params).run_stream(records)),
        ("ADWIN Baseline", lambda: ADWINWindowMiner(**common_params, w_min=80, w_max=600).run_stream(records)),
        ("Support-Only (Ablation)", lambda: SupportOnlyAWRPM(**common_params, w_init=250, w_max=600).run_stream(records)),
    ]

    results = []
    traces = {}
    for name, fn in runners:
        res = evaluate_method(name, fn, df, gt_df=gt_df, top_k=10)
        traces[name] = res.pop("_raw")["window_trace"]
        results.append(res)

    res_df = pd.DataFrame(results)
    print("\n=== AW-RPM Benchmark Results ===")
    print(res_df.to_string(index=False))

    res_csv = os.path.join(args.out_dir, "awrpm_benchmark_results.csv")
    res_df.to_csv(res_csv, index=False)

    # Plot 1: Window-size trace (w_t over time) & Plot 2: Precision/Recall/F1 comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for name in ["AW-RPM (Full)", "Fixed Window (w=250)", "ADWIN Baseline"]:
        tr = pd.DataFrame(traces[name])
        axes[0].plot(tr["end_record"], tr["window_size"], label=name, linewidth=2)
    axes[0].set_title("Sliding Window Size ($w_t$) Over Stream")
    axes[0].set_xlabel("Stream Record Index")
    axes[0].set_ylabel("Window Size ($w_t$)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    plot_df = res_df.set_index("Method")[["Precision", "Recall", "F1"]]
    plot_df.plot(kind="bar", ax=axes[1], rot=15)
    axes[1].set_title("Detection Quality Comparison")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(args.out_dir, "awrpm_paper_figures.png")
    plt.savefig(fig_path, dpi=200)
    print(f"\nSaved results table to: {res_csv}")
    print(f"Saved paper figures to: {fig_path}")


if __name__ == "__main__":
    main()
