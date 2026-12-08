#!/usr/bin/env python3
import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.signal import savgol_filter

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# Resolve project paths relative to SCRIPT_DIR
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

# Project-local directory defaults
DEFAULT_ANNOT_DIR = os.path.join(PROJECT_ROOT, "Annotations")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Output", "Smoothed_Takai")
GLOBAL_INPUTS_ANNOT_DIR = "/home/pablen_unix/CRG/Inputs/Annotations"

# Standard human chromosome order
CHROM_ORDER = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]

def load_chrom_sizes(chrom_sizes_path):
    """Loads chromosome sizes to enforce sequence boundaries."""
    chrom_sizes = {}
    if os.path.exists(chrom_sizes_path):
        with open(chrom_sizes_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0] in CHROM_ORDER:
                    chrom_sizes[parts[0]] = int(parts[1])
    return chrom_sizes

def run_smoothed_shelf_to_shelf_dbscan(
    islands_bed_path, 
    chrom_sizes_path, 
    max_eps=100000, 
    step_eps=500, 
    min_samples=1,
    window_len=15, 
    poly_order=2
):
    """
    Expands core Takai-Jones islands by +/- 4,000 bp (2kb Shore + 2kb Shelf), merges overlapping 
    complexes, sweeps Open Sea gaps using 1D DBSCAN (with min_samples threshold), 
    and applies Savitzky-Golay smoothing to velocity in Clusters/Step (-dN/dStep).
    """
    df_islands = pd.read_csv(
        islands_bed_path, 
        sep="\t", 
        header=None, 
        usecols=[0, 1, 2], 
        names=["chrom", "start", "end"]
    )
    
    df_islands = df_islands[df_islands["chrom"].isin(CHROM_ORDER)]
    chrom_sizes = load_chrom_sizes(chrom_sizes_path)
    eps_range = np.array(list(range(0, max_eps + step_eps, step_eps)))
    results = []

    # Ensure Savitzky-Golay window length is odd and does not exceed data points
    if window_len > len(eps_range):
        window_len = len(eps_range) if len(eps_range) % 2 != 0 else len(eps_range) - 1
    if window_len % 2 == 0:
        window_len -= 1

    for chrom in CHROM_ORDER:
        group = df_islands[df_islands["chrom"] == chrom]
        if group.empty:
            continue
            
        group_sorted = group.sort_values(by="start")
        max_len = chrom_sizes.get(chrom, float("inf"))

        # 1. Expand core islands by +/- 4,000 bp (Shore=2kb, Shelf=2kb)
        raw_starts = np.maximum(0, group_sorted["start"].values - 4000)
        raw_ends = np.minimum(max_len, group_sorted["end"].values + 4000)

        # 2. Merge overlapping CpG Complexes at baseline (0 bp Open Sea)
        merged_starts = [raw_starts[0]]
        merged_ends = [raw_ends[0]]

        for i in range(1, len(raw_starts)):
            if raw_starts[i] <= merged_ends[-1]:
                merged_ends[-1] = max(merged_ends[-1], raw_ends[i])
            else:
                merged_starts.append(raw_starts[i])
                merged_ends.append(raw_ends[i])

        m_starts = np.array(merged_starts)
        m_ends = np.array(merged_ends)
        n_complexes = len(m_starts)

        # 3. Perform 1D DBSCAN sweep across Open Sea distance (epsilon) with min_samples threshold
        cluster_counts = []
        for eps in eps_range:
            cluster_count = 0
            current_cluster_size = 1
            current_end = m_ends[0]

            for i in range(1, n_complexes):
                # Check if gap exceeds epsilon
                if m_starts[i] - current_end > eps:
                    # Validate previous cluster size against min_samples
                    if current_cluster_size >= min_samples:
                        cluster_count += 1
                    
                    # Reset counter for new cluster candidate
                    current_cluster_size = 1
                    current_end = m_ends[i]
                else:
                    current_cluster_size += 1
                    if m_ends[i] > current_end:
                        current_end = m_ends[i]

            # Validate final trailing cluster candidate
            if current_cluster_size >= min_samples:
                cluster_count += 1

            cluster_counts.append(cluster_count)

        cluster_counts = np.array(cluster_counts)
        
        # 4. Calculate raw velocity (Clusters / Step) and apply Savitzky-Golay smoothing
        raw_velocity = -np.gradient(cluster_counts)
        smooth_velocity = savgol_filter(raw_velocity, window_length=window_len, polyorder=poly_order)
        smooth_velocity = np.maximum(0, smooth_velocity)  # Enforce non-negative rate

        for eps, count, r_vel, s_vel in zip(eps_range, cluster_counts, raw_velocity, smooth_velocity):
            results.append({
                "chrom": chrom,
                "epsilon_open_sea": eps,
                "complex_cluster_count": count,
                "velocity_raw": r_vel,
                "velocity_smoothed": s_vel,
                "initial_cpg_complexes": n_complexes,
                "total_core_islands": len(group),
                "min_samples": min_samples
            })

    return pd.DataFrame(results)

def plot_static_grid_paired(df_results, output_path):
    """Generates a 12x4 Matplotlib grid (Left: Complex Count, Right: Velocity in Clusters/Step)."""
    fig, axes = plt.subplots(12, 4, figsize=(22, 28), dpi=300)

    for idx, chrom in enumerate(CHROM_ORDER):
        group = df_results[df_results["chrom"] == chrom]
        if group.empty:
            continue

        row = idx // 2
        col_offset = (idx % 2) * 2

        ax_count = axes[row, col_offset]
        ax_vel = axes[row, col_offset + 1]

        x = group["epsilon_open_sea"]
        y_count = group["complex_cluster_count"]
        y_vel_raw = group["velocity_raw"]
        y_vel_smooth = group["velocity_smoothed"]
        n_complex = group["initial_cpg_complexes"].iloc[0]
        n_islands = group["total_core_islands"].iloc[0]

        # 1. Complex Count Plot (Blue)
        ax_count.plot(x, y_count, color="#1E40AF", linewidth=1.8)
        ax_count.set_title(f"{chrom} — Takai-Jones Connectivity (n={n_complex:,} complexes / {n_islands:,} CGIs)", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_count.set_ylabel("Complex Clusters", fontsize=8.5, color="#0F172A", fontweight="bold")

        # 2. Merging Velocity Plot (Faint raw background + Solid smoothed line)
        ax_vel.plot(x, y_vel_raw, color="#A7F3D0", linewidth=1.0, alpha=0.7, label="Raw")
        ax_vel.plot(x, y_vel_smooth, color="#059669", linewidth=2.0, label="Savitzky-Golay")
        ax_vel.set_title(f"{chrom} — Merging Velocity (-dN/dStep)", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_vel.set_ylabel("Clusters / Step", fontsize=8.5, color="#0F172A", fontweight="bold")

        # Frame and tick styling
        for ax in (ax_count, ax_vel):
            ax.set_facecolor("#FAFAFA")
            ax.grid(True, linestyle="--", linewidth=0.5, color="#E2E8F0")
            ax.tick_params(colors="#334155", labelsize=8)
            ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#94A3B8")
                spine.set_linewidth(0.8)
            
            if row == 11:
                ax.set_xlabel("Open Sea Distance (bp)", fontsize=8.5, color="#0F172A", fontweight="bold")

        ax_count.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax_vel.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    plt.suptitle("Takai-Jones CpG Complex Open Sea Connectivity & Smoothed Merging Velocity (-dN/dStep)", fontsize=18, fontweight="bold", color="#0F172A", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Paired static grid saved to: {output_path}")

def generate_html_dashboard_paired(df_results, output_path):
    """Generates an interactive Plotly HTML dashboard with smoothed velocity curves."""
    if not HAS_PLOTLY:
        print("[WARNING] Plotly is not installed. Skipping HTML dashboard generation.")
        return

    titles = []
    for idx, chrom in enumerate(CHROM_ORDER):
        sub = df_results[df_results["chrom"] == chrom]
        if not sub.empty:
            n_comp = sub["initial_cpg_complexes"].iloc[0]
            n_cgi = sub["total_core_islands"].iloc[0]
            titles.append(f"<b>{chrom}</b> — Complexes <span style='font-size:10px; color:#64748B;'>(n={n_comp:,} comp / {n_cgi:,} Takai CGIs)</span>")
            titles.append(f"<b>{chrom}</b> — Merging Velocity (-dN/dStep)")
        else:
            titles.extend([f"<b>{chrom}</b> — Complexes", f"<b>{chrom}</b> — Velocity"])

    fig = make_subplots(
        rows=12, cols=4,
        subplot_titles=titles,
        shared_xaxes=False,
        vertical_spacing=0.035,
        horizontal_spacing=0.04
    )

    for idx, chrom in enumerate(CHROM_ORDER):
        group = df_results[df_results["chrom"] == chrom]
        if group.empty:
            continue

        row = (idx // 2) + 1
        col_count = ((idx % 2) * 2) + 1
        col_vel = col_count + 1

        # 1. Complex Cluster Count Trace
        fig.add_trace(
            go.Scatter(
                x=group["epsilon_open_sea"],
                y=group["complex_cluster_count"],
                mode="lines",
                name=f"{chrom} Clusters",
                line=dict(width=2, color="#1E40AF"),
                hovertemplate=f"<b>{chrom}</b><br>Open Sea Gap: <b>%{{x:,}} bp</b><br>Complex Clusters: <b>%{{y:,}}</b><extra></extra>"
            ),
            row=row, col=col_count
        )

        # 2. Raw Velocity Trace (Faint)
        fig.add_trace(
            go.Scatter(
                x=group["epsilon_open_sea"],
                y=group["velocity_raw"],
                mode="lines",
                name=f"{chrom} Raw Velocity",
                line=dict(width=1, color="rgba(5, 150, 105, 0.3)"),
                hovertemplate=f"<b>{chrom} (Raw)</b><br>Open Sea Gap: <b>%{{x:,}} bp</b><br>Raw Velocity: <b>%{{y:.2f}} clusters/step</b><extra></extra>"
            ),
            row=row, col=col_vel
        )

        # 3. Smoothed Velocity Trace (Solid Emerald)
        fig.add_trace(
            go.Scatter(
                x=group["epsilon_open_sea"],
                y=group["velocity_smoothed"],
                mode="lines",
                name=f"{chrom} Smoothed Velocity",
                line=dict(width=2.5, color="#059669"),
                hovertemplate=f"<b>{chrom} (Smoothed)</b><br>Open Sea Gap: <b>%{{x:,}} bp</b><br>Smoothed Velocity: <b>%{{y:.2f}} clusters/step</b><extra></extra>"
            ),
            row=row, col=col_vel
        )

        # Axis formatting
        for r_idx, c_idx in [(row, col_count), (row, col_vel)]:
            fig.update_xaxes(
                title_text="Open Sea Distance (bp)", row=r_idx, col=c_idx,
                showgrid=True, gridcolor="#E2E8F0",
                showline=True, linewidth=1, linecolor="#94A3B8", mirror=True,
                tickfont=dict(size=8)
            )

        fig.update_yaxes(
            title_text="Complex Clusters", row=row, col=col_count,
            showgrid=True, gridcolor="#E2E8F0",
            showline=True, linewidth=1, linecolor="#94A3B8", mirror=True,
            tickfont=dict(size=8)
        )

        fig.update_yaxes(
            title_text="Clusters / Step", row=row, col=col_vel,
            showgrid=True, gridcolor="#E2E8F0",
            showline=True, linewidth=1, linecolor="#94A3B8", mirror=True,
            tickfont=dict(size=8)
        )

    fig.update_layout(
        title=dict(
            text="<b>Takai-Jones CpG Complex Open Sea Connectivity & Smoothed Merging Velocity (-dN/dStep) Dashboard</b>",
            x=0.01, y=0.99,
            font=dict(size=18, color="#0F172A")
        ),
        height=3200,
        width=1700,
        showlegend=False,
        template="plotly_white",
        margin=dict(l=50, r=50, t=100, b=50),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFAFA"
    )

    fig.write_html(output_path)
    print(f"[SUCCESS] Paired HTML dashboard saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Takai-Jones Open Sea Connectivity & Smoothed Velocity Dashboard.")
    parser.add_argument("--max_eps", type=int, default=100000, help="Max Open Sea distance threshold in bp (default: 100000)")
    parser.add_argument("--step_eps", type=int, default=1000, help="Epsilon step size in bp (default: 500)")
    parser.add_argument("--min_samples", type=int, default=1, help="Minimum cluster size in complexes (default: 1)")
    parser.add_argument("--window", type=int, default=15, help="Savitzky-Golay window length (default: 15)")
    parser.add_argument("--poly", type=int, default=2, help="Savitzky-Golay polynomial order (default: 2)")
    parser.add_argument("--annot_dir", type=str, default=DEFAULT_ANNOT_DIR, help="Directory containing annotation files")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Directory to save output files")
    args = parser.parse_args()

    annot_dir = os.path.abspath(args.annot_dir)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    takai_islands_bed = os.path.join(annot_dir, "hg38_takai_jones_cpg_islands.bed")
    
    # Check local Annotations first for chrom sizes, fallback to global Inputs/Annotations if missing
    chrom_sizes_path = os.path.join(annot_dir, "hg38.chrom.sizes")
    if not os.path.exists(chrom_sizes_path):
        chrom_sizes_path = os.path.join(GLOBAL_INPUTS_ANNOT_DIR, "hg38.chrom.sizes")

    if not os.path.exists(takai_islands_bed):
        print(f"Error: {takai_islands_bed} not found.")
        return

    if not os.path.exists(chrom_sizes_path):
        print(f"Error: Chromosome sizes file not found at {chrom_sizes_path}.")
        return

    print(f"Annotations source: {annot_dir}")
    print(f"Chromosome sizes source: {chrom_sizes_path}")
    print(f"Saving output to: {output_dir}")
    print(f"Running per-chromosome Open Sea DBSCAN sweep on Takai-Jones islands (0 to {args.max_eps} bp in steps of {args.step_eps} bp, min_samples={args.min_samples})...")
    print(f"Applying Savitzky-Golay filter (window_length={args.window}, polyorder={args.poly})...")
    
    df_results = run_smoothed_shelf_to_shelf_dbscan(
        takai_islands_bed, chrom_sizes_path, 
        max_eps=args.max_eps, step_eps=args.step_eps, 
        min_samples=args.min_samples,
        window_len=args.window, poly_order=args.poly
    )

    # Output distinct files in output directory
    csv_out = os.path.join(output_dir, "takai_open_sea_cluster_merging_and_velocity_smoothed.csv")
    df_results.to_csv(csv_out, index=False)
    print(f"[SUCCESS] CSV data saved to: {csv_out}")

    png_out = os.path.join(output_dir, "takai_cpg_chromosome_grid_smoothed.png")
    html_out = os.path.join(output_dir, "takai_cpg_chromosome_dashboard_smoothed.html")

    plot_static_grid_paired(df_results, png_out)
    generate_html_dashboard_paired(df_results, html_out)

if __name__ == "__main__":
    main()
