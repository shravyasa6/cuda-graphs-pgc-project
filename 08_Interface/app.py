
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(r"C:\PGC_Project")
RESULTS_DIR = BASE_DIR / "04_Results"
GRAPHS_DIR = BASE_DIR / "05_Graphs"

st.set_page_config(
    page_title="CUDA Graph Performance Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #f3f6fc;
}

[data-testid="stSidebar"] {
    background-color: #101d38;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    color: #14264a;
    font-size: 34px;
    font-weight: 800;
}

.sub-title {
    color: #64748b;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e2e8f0;
    padding: 18px;
    border-radius: 12px;
}

h1, h2, h3 {
    color: #14264a;
}

.stButton button {
    border-radius: 8px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# CSV READING FUNCTION
# =====================================================

def load_csv(filename):

    path = RESULTS_DIR / filename

    if not path.exists():
        st.warning(f"File not found: {filename}")
        return None

    try:
        df = pd.read_csv(
            path,
            skipinitialspace=True,
            engine="python",
            on_bad_lines="skip"
        )

        df.columns = df.columns.astype(str).str.strip()

        # Remove repeated header rows
        if len(df.columns) > 0:
            first_column = df.columns[0]

            df = df[
                df[first_column].astype(str).str.strip()
                != first_column
            ]

        # Remove completely empty rows
        df = df.dropna(how="all")

        return df.reset_index(drop=True)

    except Exception as error:
        st.error(f"Could not read {filename}: {error}")
        return None


# =====================================================
# GRAPH DISPLAY FUNCTION
# =====================================================

def show_graph(filename, caption):

    path = GRAPHS_DIR / filename

    if path.exists():
        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )
    else:
        st.info(f"Graph not found: {filename}")


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.markdown(
    """
    <h2 style="color:white;">⚡ CUDA ANALYZER</h2>
    <p style="color:#aab8d0;">GPU PERFORMANCE MONITORING SYSTEM</p>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Benchmark Analysis",
        "Workload Scaling",
        "Inference Analysis",
        "Project Details",
        "Experiment Files"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("""
<div style="
    color: #ffffff;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 18px;
">
    SYSTEM INFORMATION
</div>

<div style="
    background-color: #173b35;
    color: #b9f6d2;
    padding: 16px;
    border-radius: 10px;
    margin-bottom: 12px;
    font-weight: 600;
">
    🖥️ NVIDIA GeForce RTX 3050
</div>

<div style="
    background-color: #1d3155;
    color: #dbeafe;
    padding: 16px;
    border-radius: 10px;
    font-weight: 600;
">
    ⚡ CUDA Toolkit 13.5
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

st.sidebar.caption("KLE Technological University")
st.sidebar.caption("Team 5 | Academic Year 2026–27")


# =====================================================
# COMMON HEADER
# =====================================================

st.markdown(
    '<div class="main-title">⚡ CUDA Graph Performance Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Reducing AI Inference Overhead with CUDA Graphs</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# PAGE 1: OVERVIEW
# =====================================================

if page == "Overview":

    st.header("Project Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Repeated Benchmark Speedup",
        "4.07×"
    )

    c2.metric(
        "Maximum Workload Speedup",
        "4.716×"
    )

    c3.metric(
        "Inference Stream Speedup",
        "1.3088×"
    )

    st.divider()

    st.subheader("Project Description")

    st.write("""
    This project compares traditional CUDA kernel launches
    with CUDA Graph execution.

    CUDA Graphs capture, instantiate and replay a sequence
    of GPU operations to reduce repeated CPU-side launch
    and submission overhead.
    """)

    st.subheader("Average Execution Time Comparison")

    show_graph(
        "graph_02_average_time.png",
        "Normal CUDA vs CUDA Graph - Average Execution Time"
    )

    st.divider()

    st.subheader("Workload Scaling Performance")

    show_graph(
        "graph_08_workload_execution.png",
        "Execution Time Across Different Workload Sizes"
    )


# =====================================================
# PAGE 2: REPEATED BENCHMARK
# =====================================================

elif page == "Benchmark Analysis":

    st.header("Repeated Benchmark Analysis")

    df = load_csv("statistical_results.csv")

    if df is not None:

        required = ["Normal_ms", "Graph_ms"]

        if all(col in df.columns for col in required):

            df["Normal_ms"] = pd.to_numeric(
                df["Normal_ms"], errors="coerce"
            )

            df["Graph_ms"] = pd.to_numeric(
                df["Graph_ms"], errors="coerce"
            )

            df = df.dropna(subset=required)

            if not df.empty:

                normal = df["Normal_ms"].mean()
                graph = df["Graph_ms"].mean()
                speedup = normal / graph

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Normal CUDA Average",
                    f"{normal:.3f} ms"
                )

                c2.metric(
                    "CUDA Graph Average",
                    f"{graph:.3f} ms"
                )

                c3.metric(
                    "Average Speedup",
                    f"{speedup:.2f}×"
                )

                st.divider()

                st.subheader("Execution Time Comparison")

                chart_data = pd.DataFrame({
                    "Execution Time (ms)": [normal, graph]
                }, index=["Normal CUDA", "CUDA Graph"])

                st.bar_chart(chart_data)

                st.subheader("Performance Across 10 Runs")

                if "Run" in df.columns:
                    run_data = df.copy()
                    run_data["Run"] = pd.to_numeric(
                        run_data["Run"], errors="coerce"
                    )
                    run_data = run_data.dropna(subset=["Run"])
                    run_data = run_data.set_index("Run")

                    st.line_chart(
                        run_data[["Normal_ms", "Graph_ms"]]
                    )

                st.subheader("Benchmark Results Table")
                st.dataframe(df, use_container_width=True)

            else:
                st.error("No valid numerical benchmark rows found.")

        else:
            st.error(
                "Expected columns Normal_ms and Graph_ms were not found."
            )
            st.write("Available columns:", list(df.columns))


# =====================================================
# PAGE 3: WORKLOAD SCALING
# =====================================================

elif page == "Workload Scaling":

    st.header("Workload Scaling Analysis")

    df = load_csv("workload_scaling.csv")

    if df is not None:

        required = [
            "Iterations",
            "Normal_Stream_ms",
            "Graph_Stream_ms",
            "Stream_Speedup"
        ]

        if all(col in df.columns for col in required):

            for col in required:
                df[col] = pd.to_numeric(
                    df[col], errors="coerce"
                )

            df = df.dropna(subset=required)

            if not df.empty:

                max_speedup = df["Stream_Speedup"].max()
                max_iterations = df["Iterations"].max()

                c1, c2 = st.columns(2)

                c1.metric(
                    "Maximum Stream Speedup",
                    f"{max_speedup:.3f}×"
                )

                c2.metric(
                    "Largest Workload",
                    f"{int(max_iterations):,} iterations"
                )

                st.divider()

                st.subheader("Execution Time Comparison")

                chart_data = df.set_index("Iterations")[
                    ["Normal_Stream_ms", "Graph_Stream_ms"]
                ]

                st.line_chart(chart_data)

                st.subheader("Speedup by Workload Size")

                speedup_data = df.set_index("Iterations")[
                    ["Stream_Speedup"]
                ]

                st.bar_chart(speedup_data)

                st.subheader("Workload Scaling Results")

                st.dataframe(
                    df,
                    use_container_width=True
                )

                st.success(
                    "All workload correctness checks were passed "
                    "in the recorded experiment."
                )

            else:
                st.error("No valid workload rows were found.")

        else:
            st.error("Required workload columns are missing.")
            st.write("Available columns:", list(df.columns))


# =====================================================
# PAGE 4: INFERENCE ANALYSIS
# =====================================================

elif page == "Inference Analysis":

    st.header("Inference-Style Workload Analysis")

    c1, c2 = st.columns(2)

    c1.metric(
        "Stream Execution Speedup",
        "1.3088×"
    )

    c2.metric(
        "CPU Submission Speedup",
        "1.6451×"
    )

    st.success("Maximum Output Difference: 0.0000")
    st.success("Correctness Validation: PASSED")

    st.divider()

    st.subheader("Stream Execution Time")

    show_graph(
        "graph_04_inference_stream.png",
        "Normal CUDA vs CUDA Graph - Stream Execution Time"
    )

    st.subheader("CPU Submission Time")

    show_graph(
        "graph_05_inference_cpu.png",
        "CPU Submission Time Comparison"
    )

    st.subheader("Inference Speedup")

    show_graph(
        "graph_06_inference_speedup.png",
        "Inference Workload Speedup"
    )

    df = load_csv("inference_results.csv")

    if df is not None:
        st.subheader("Inference Results Table")
        st.dataframe(df, use_container_width=True)

    st.info(
        "This is a simulated inference-style workload using CUDA "
        "kernels. It is not a trained neural network."
    )


# =====================================================
# PAGE 5: PROJECT DETAILS
# =====================================================

elif page == "Project Details":

    st.header("Project Information")

    st.subheader("Project Title")

    st.write(
        "Reducing AI Inference Overhead with CUDA Graphs"
    )

    st.subheader("Team Information")

    team = pd.DataFrame({
        "Name": [
            "Shravya S A",
            "Mansi D",
            "Tanmayee K"
        ],
        "USN": [
            "01FE24BCI001",
            "01FE24BCI115",
            "01FE24BCI007"
        ]
    })

    st.dataframe(team, use_container_width=True)

    st.subheader("Institution")

    st.write("KLE Technological University")
    st.write("Department of Computer Science and Engineering (Artificial Intelligence)")
    st.write("Team Number: 5")
    st.write("Academic Year: 2026–27")

    st.subheader("Tools and Technologies")

    technologies = [
        "CUDA C++",
        "NVIDIA CUDA Toolkit 13.5",
        "NVIDIA GeForce RTX 3050",
        "Python",
        "Streamlit",
        "Pandas",
        "Matplotlib"
    ]

    for item in technologies:
        st.write("• " + item)

    st.subheader("Project Modules")

    st.write("""
    1. Basic CUDA execution
    2. Vector addition
    3. Normal CUDA kernel launch benchmark
    4. CUDA Graph capture and replay
    5. Workload scaling analysis
    6. Repeated statistical benchmarking
    7. Inference-style workload comparison
    """)

    st.info(
        "The project evaluates the reduction in repeated "
        "CPU-side GPU operation submission overhead using CUDA Graphs."
    )


# =====================================================
# PAGE 6: EXPERIMENT FILES
# =====================================================

elif page == "Experiment Files":

    st.header("Experiment Files and Graphs")

    st.subheader("Available Result Files")

    csv_files = [
        "statistical_results.csv",
        "workload_scaling.csv",
        "inference_results.csv",
        "final_results_summary.csv"
    ]

    for filename in csv_files:

        path = RESULTS_DIR / filename

        if path.exists():

            with st.expander(filename):

                df = load_csv(filename)

                if df is not None:
                    st.dataframe(
                        df,
                        use_container_width=True
                    )

        else:
            st.caption(f"{filename} is not available.")

    st.divider()

    st.subheader("Performance Graphs")

    graphs = [
        ("graph_01_run_comparison.png", "Repeated Run Comparison"),
        ("graph_02_average_time.png", "Average Execution Time"),
        ("graph_03_speedup.png", "Repeated Benchmark Speedup"),
        ("graph_04_inference_stream.png", "Inference Stream Time"),
        ("graph_05_inference_cpu.png", "Inference CPU Time"),
        ("graph_06_inference_speedup.png", "Inference Speedup"),
        ("graph_07_setup_overhead.png", "Graph Setup Overhead"),
        ("graph_08_workload_execution.png", "Workload Execution Time"),
        ("graph_09_workload_speedup.png", "Workload Speedup")
    ]

    for filename, caption in graphs:

        path = GRAPHS_DIR / filename

        if path.exists():

            with st.expander(caption):
                st.image(
                    str(path),
                    use_container_width=True
                )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    "<center>⚡ CUDA Graph Performance Analyzer | Team 5 | "
    "KLE Technological University | 2026–27</center>",
    unsafe_allow_html=True
)
