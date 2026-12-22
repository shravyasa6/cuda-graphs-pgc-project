
import pandas as pd
import os

BASE = r"C:\PGC_Project"
RESULTS = os.path.join(BASE, "04_Results")

# Read statistical benchmark
stats = pd.read_csv(
    os.path.join(RESULTS, "statistical_results.csv")
)

# Keep only actual numeric run rows
stats["Run"] = pd.to_numeric(stats["Run"], errors="coerce")
stats["Normal_ms"] = pd.to_numeric(stats["Normal_ms"], errors="coerce")
stats["Graph_ms"] = pd.to_numeric(stats["Graph_ms"], errors="coerce")

stats = stats.dropna(subset=["Run", "Normal_ms", "Graph_ms"])

normal_avg = stats["Normal_ms"].mean()
graph_avg = stats["Graph_ms"].mean()

# Read inference benchmark
inference = pd.read_csv(
    os.path.join(RESULTS, "inference_results.csv")
)

inf = dict(zip(inference["Metric"], inference["Value"]))

normal_stream = float(inf["Normal_Stream_ms"])
graph_stream = float(inf["Graph_Stream_ms"])

# Consolidated summary
summary = pd.DataFrame([
    [
        "Statistical Benchmark",
        normal_avg,
        graph_avg,
        normal_avg / graph_avg
    ],
    [
        "AI Inference Stream",
        normal_stream,
        graph_stream,
        normal_stream / graph_stream
    ]
], columns=[
    "Experiment",
    "Normal_CUDA_ms",
    "CUDA_Graph_ms",
    "Speedup"
])

output = os.path.join(RESULTS, "final_results_summary.csv")
summary.to_csv(output, index=False)

print("\nFINAL EXPERIMENT SUMMARY")
print("------------------------")
print(summary.to_string(index=False))
print("\nSaved successfully:", output)
