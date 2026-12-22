# Reducing AI Inference Overhead with CUDA Graphs

## PGC Course Project – Team 5

**Institution:** KLE Technological University  
**Department:** Computer Science and Engineering (Artificial Intelligence)  
**Academic Year:** 2026–27

### Team Members

| Name | USN |
|---|---|
| Shravya S A | 01FE24BCI001 |
| Mansi D | 01FE24BCI115 |
| Tanmayee K | 01FE24BCI007 |

---

## 1. Project Overview

This project investigates how NVIDIA CUDA Graphs can reduce CPU launch overhead and improve the execution efficiency of repeated GPU workloads.

In conventional CUDA programming, every kernel launch requires CPU-side submission overhead. CUDA Graphs address this by capturing a sequence of GPU operations, instantiating the graph and replaying it with reduced launch overhead.

The project compares conventional CUDA kernel launches with CUDA Graph execution across different workloads.

## 2. Objectives

- Understand CUDA Graphs and their execution model.
- Implement conventional CUDA kernel execution.
- Implement CUDA Graph capture, instantiation and replay.
- Compare execution performance across different workload sizes.
- Measure CPU submission overhead and execution time.
- Verify computational correctness.
- Visualize experimental results through graphs and a dashboard.

## 3. Technologies Used

- C++
- NVIDIA CUDA Toolkit 13.5
- NVIDIA GeForce RTX 3050 Laptop GPU
- Python
- Streamlit
- Pandas
- Matplotlib
- Visual Studio Build Tools

## 4. Project Structure

```text
cuda-graphs-pgc-project/
│
├── 01_Research/
│
├── 02_Code/
│   ├── hello_cuda.cu
│   ├── vector_add.cu
│   ├── cuda_graph_benchmark.cu
│   ├── workload_scaling.cu
│   ├── benchmark_statistics.cu
│   └── inference_cuda_graph.cu
│
├── 03_Experiments/
│
├── 04_Results/
│   ├── final_results_summary.csv
│   ├── inference_results.csv
│   ├── statistical_results.csv
│   └── workload_scaling.csv
│
├── 05_Graphs/
│
├── 06_Report/
│
├── 07_Presentation/
│
└── 08_Interface/
    ├── app.py
    └── requirements.txt
```

## 5. Implementation

The project includes the following implementations:

1. Basic CUDA program execution.
2. Vector addition using CUDA.
3. Comparison of normal CUDA kernel launches and CUDA Graph replay.
4. Workload scaling experiments using different iteration counts.
5. Repeated statistical benchmarking.
6. Inference-style workload using multiple CUDA operations.

The inference-style workload uses a simulated two-layer neural network computation. It is a synthetic inference workload, not a trained neural network.

## 6. Experimental Results

### Statistical Benchmark

| Metric | Result |
|---|---:|
| Normal CUDA average time | 33.724881 ms |
| CUDA Graph average time | 8.286195 ms |
| Speedup | 4.07× |

### Workload Scaling

The experiments were performed using 100, 500, 1,000, 5,000 and 10,000 iterations.

| Iterations | CUDA Graph Speedup |
|---:|---:|
| 100 | 3.714× |
| 500 | 3.828× |
| 1,000 | 4.038× |
| 5,000 | 3.942× |
| 10,000 | 4.716× |

### Inference-Style Workload

| Metric | Result |
|---|---:|
| Normal CUDA stream time | 132.3131 ms |
| CUDA Graph stream time | 101.0913 ms |
| Stream speedup | 1.3088× |
| CPU submission speedup | 1.6451× |
| Maximum output difference | 0.0000 |
| Correctness | PASSED |

All reported correctness checks passed.

## 7. Streamlit Dashboard

A Streamlit-based interface was developed to visualize the experimental results.

The dashboard includes:

- Overview
- Benchmark Analysis
- Workload Scaling
- Inference Analysis
- Project Details
- Experiment Files

### Running the Dashboard

Navigate to the interface directory:

```bash
cd 08_Interface
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Start the dashboard:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, normally:

```text
http://localhost:8501
```

The dashboard displays previously generated CSV results and graphs. CUDA experiments are executed separately using the CUDA programs.

## 8. Key Observations

- CUDA Graphs reduce repeated CPU-side kernel submission overhead.
- Graph replay can improve performance for workloads containing repeated operations.
- Performance improvements vary depending on workload size and execution characteristics.
- Graph capture and instantiation introduce initial setup costs.
- Correctness is maintained between conventional CUDA execution and graph-based execution in the tested workloads.

## 9. Conclusion

This project demonstrates the use of NVIDIA CUDA Graphs to reduce CPU launch overhead and improve execution efficiency for repeated GPU workloads.

The experimental results show measurable performance improvements in both benchmark and inference-style workloads.

## 10. Repository Contents

This repository contains the CUDA source code, experimental CSV results, generated graphs, project report and Streamlit dashboard.

---

**Project:** Reducing AI Inference Overhead with CUDA Graphs  
**PGC Team:** 5  
**Academic Year:** 2026–27
