
import pandas as pd
import matplotlib.pyplot as plt
import os

BASE_DIR = r"C:\PGC_Project"
CSV_FILE = os.path.join(BASE_DIR, "04_Results", "statistical_results.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "05_Graphs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_FILE)
df = df[pd.to_numeric(df["Run"], errors="coerce").notna()].copy()

df["Normal_ms"] = pd.to_numeric(df["Normal_ms"])
df["Graph_ms"] = pd.to_numeric(df["Graph_ms"])

normal_avg = df["Normal_ms"].mean()
graph_avg = df["Graph_ms"].mean()
speedup = normal_avg / graph_avg

print("Normal CUDA Average:", round(normal_avg, 3), "ms")
print("CUDA Graph Average:", round(graph_avg, 3), "ms")
print("Average Speedup:", round(speedup, 2), "x")

# Graph 1: Run comparison
plt.figure(figsize=(9, 5))
plt.plot(df["Run"], df["Normal_ms"], marker="o", label="Normal CUDA")
plt.plot(df["Run"], df["Graph_ms"], marker="s", label="CUDA Graph")
plt.xlabel("Run Number")
plt.ylabel("Stream Elapsed Time (ms)")
plt.title("Normal CUDA vs CUDA Graph - 10 Runs")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "graph_01_run_comparison.png"), dpi=300)
plt.close()

# Graph 2: Average execution time
plt.figure(figsize=(8, 5))
plt.bar(["Normal CUDA", "CUDA Graph"], [normal_avg, graph_avg])
plt.ylabel("Average Stream Elapsed Time (ms)")
plt.title("Average Execution Time Comparison")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "graph_02_average_time.png"), dpi=300)
plt.close()

# Graph 3: Speedup
plt.figure(figsize=(7, 5))
plt.bar(["CUDA Graph"], [speedup])
plt.ylabel("Speedup (times)")
plt.title("CUDA Graph Speedup")
plt.text(0, speedup, f"{speedup:.2f}x", ha="center", va="bottom")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "graph_03_speedup.png"), dpi=300)
plt.close()

print("\nAll three graphs saved successfully!")
print("Folder:", OUTPUT_DIR)
