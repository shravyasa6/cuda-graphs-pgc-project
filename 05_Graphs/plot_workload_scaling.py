
import pandas as pd
import matplotlib.pyplot as plt
import os

BASE = r"C:\PGC_Project"
CSV = os.path.join(BASE, "04_Results", "workload_scaling.csv")
OUT = os.path.join(BASE, "05_Graphs")

df = pd.read_csv(CSV)

# Graph 1: Execution time vs workload
plt.figure(figsize=(9, 5))
plt.plot(df["Iterations"], df["Normal_Stream_ms"],
         marker="o", label="Normal CUDA")
plt.plot(df["Iterations"], df["Graph_Stream_ms"],
         marker="s", label="CUDA Graph")

plt.xlabel("Number of Iterations")
plt.ylabel("Stream Elapsed Time (ms)")
plt.title("Workload Scaling: Execution Time Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "graph_08_workload_execution.png"), dpi=300)
plt.close()

# Graph 2: Speedup vs workload
plt.figure(figsize=(9, 5))
plt.plot(df["Iterations"], df["Stream_Speedup"],
         marker="o", label="Stream Speedup")

plt.xlabel("Number of Iterations")
plt.ylabel("Speedup (times)")
plt.title("CUDA Graph Speedup Across Workload Sizes")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "graph_09_workload_speedup.png"), dpi=300)
plt.close()

print("Both workload-scaling graphs saved successfully!")
print("Output folder:", OUT)
