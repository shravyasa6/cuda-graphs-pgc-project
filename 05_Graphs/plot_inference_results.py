
import pandas as pd
import matplotlib.pyplot as plt
import os

BASE = r"C:\PGC_Project"
CSV = os.path.join(BASE, "04_Results", "inference_results.csv")
OUT = os.path.join(BASE, "05_Graphs")

data = pd.read_csv(CSV)
results = dict(zip(data["Metric"], data["Value"]))

normal_stream = float(results["Normal_Stream_ms"])
graph_stream = float(results["Graph_Stream_ms"])

normal_cpu = float(results["Normal_CPU_Submission_ms"])
graph_cpu = float(results["Graph_CPU_Submission_ms"])

capture = float(results["Capture_ms"])
instantiate = float(results["Instantiate_ms"])

stream_speedup = normal_stream / graph_stream
cpu_speedup = normal_cpu / graph_cpu

# Graph 1: Stream elapsed comparison
plt.figure(figsize=(8, 5))
plt.bar(["Normal CUDA", "CUDA Graph"],
        [normal_stream, graph_stream])
plt.ylabel("Stream Elapsed Time (ms)")
plt.title("AI Inference: Stream Elapsed Comparison")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "graph_04_inference_stream.png"), dpi=300)
plt.close()

# Graph 2: CPU submission comparison
plt.figure(figsize=(8, 5))
plt.bar(["Normal CUDA", "CUDA Graph"],
        [normal_cpu, graph_cpu])
plt.ylabel("CPU Submission Time (ms)")
plt.title("AI Inference: CPU Submission Comparison")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "graph_05_inference_cpu.png"), dpi=300)
plt.close()

# Graph 3: Speedup comparison
plt.figure(figsize=(8, 5))
plt.bar(["Stream elapsed", "CPU submission"],
        [stream_speedup, cpu_speedup])
plt.ylabel("Speedup (times)")
plt.title("AI Inference: CUDA Graph Speedup")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "graph_06_inference_speedup.png"), dpi=300)
plt.close()

# Graph 4: Graph setup overhead
plt.figure(figsize=(8, 5))
plt.bar(["Capture", "Instantiation"], [capture, instantiate])
plt.ylabel("Time (ms)")
plt.title("CUDA Graph Setup Overhead")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "graph_07_setup_overhead.png"), dpi=300)
plt.close()

print("All four inference graphs saved!")
print("Stream speedup:", round(stream_speedup, 3), "x")
print("CPU submission speedup:", round(cpu_speedup, 3), "x")
print("Output folder:", OUT)
