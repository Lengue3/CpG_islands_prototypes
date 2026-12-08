#!/usr/bin/env python3
import os
import sys
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

# Automatically resolve paths relative to project root (one level up from Scripts/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_INPUT_DIR = os.path.join(PROJECT_ROOT, "takai_bed")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Results")

def compute_1d_cluster_counts(pos_array, eps_range):
    """
    Computes exact 1D connected component counts across all epsilon values 
    in O(N log N) time using sorted gap vectorization (Equivalent to 1D DBSCAN).
    """
    if len(pos_array) == 0:
        return np.zeros_like(eps_range, dtype=int)
    if len(pos_array) == 1:
        return np.ones_like(eps_range, dtype=int)

    pos = np.sort(pos_array)
    gaps = np.diff(pos)
    sorted_gaps = np.sort(gaps)

    # In 1D, number of merged edges at eps = number of gaps <= eps
    n_bridged = np.searchsorted(sorted_gaps, eps_range, side='right')
    
    # Total clusters = Total points - Total merged gaps
    return len(pos) - n_bridged

def run_dbscan_and_decay(bed_path, output_dir=DEFAULT_OUTPUT_DIR):
    if not os.path.exists(bed_path):
        print(f"Warning: File {bed_path} does not exist. Skipping.")
        return

    # Read first 3 columns regardless of total columns in BED file
    df = pd.read_csv(
        bed_path, 
        sep='\t', 
        header=None, 
        usecols=[0, 1, 2], 
        names=['chrom', 'start', 'end']
    )
    if df.empty:
        print(f"Warning: BED file {bed_path} is empty. Skipping.")
        return

    df['midpoint'] = (df['start'] + df['end']) // 2

    base_name = os.path.splitext(os.path.basename(bed_path))[0]
    if base_name.endswith('_cpg_features'):
        base_name = base_name[:-13]
    elif base_name.endswith('_cpg_islands'):
        base_name = base_name[:-12]

    # Strict Epsilon Grid: Starts at 100 bp, steps by 100 bp, up to 200 kb
    eps_range = np.arange(100, 200100, 100)

    print(f"Running DBSCAN sweep for {base_name}...")

    sub_df = df.drop_duplicates(subset=['chrom', 'midpoint']).copy()

    counts = np.zeros_like(eps_range, dtype=int)
    for chrom, group in sub_df.groupby('chrom'):
        counts += compute_1d_cluster_counts(group['midpoint'].values, eps_range)

    # Raw derivative calculation without Gaussian filtering
    decay_rate = -np.gradient(counts, eps_range / 1000.0)
    decay_rate = np.clip(decay_rate, a_min=0, a_max=None)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    plot_color = '#2563eb'

    formatter = ScalarFormatter()
    formatter.set_scientific(False)

    # Left Panel: Cluster Count Decay (Log Scale)
    ax1.plot(eps_range / 1000.0, counts, linewidth=1.5, color=plot_color)
    ax1.set_title(f"Cluster Count Decay: {base_name}", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Epsilon (kb) [Log Scale]", fontsize=10)
    ax1.set_ylabel("Total Number of Clusters", fontsize=10)
    ax1.set_xscale('log')
    #ax1.set_xscale('linear')
    ax1.set_xlim(left=0.1, right=200.0)
    ax1.xaxis.set_major_formatter(formatter)
    ax1.grid(True, linestyle='--', alpha=0.5, which='both')

    # Right Panel: Inter-Locus Merging Velocity (Log Scale)
    ax2.plot(eps_range / 1000.0, decay_rate, linewidth=1.5, color=plot_color)
    ax2.set_title(f"Merging Velocity (-dN/dEps): {base_name}", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Epsilon (kb) [Log Scale]", fontsize=10)
    ax2.set_ylabel("Clusters Merged / 1 kb ΔEpsilon", fontsize=10)
    ax2.set_xscale('log')
    #ax2.set_xscale('linear')
    ax2.set_xlim(left=0.1, right=200.0)
    ax2.xaxis.set_major_formatter(formatter)
    
    max_decay = np.max(decay_rate) if len(decay_rate) > 0 else 1.0
    ax2.set_ylim(bottom=0, top=max(max_decay * 1.05, 1.0))
    ax2.grid(True, linestyle='--', alpha=0.5, which='both')

    plt.suptitle(f"CpG Dynamics (0.1–200 kb): {base_name}", fontsize=13, y=0.98)
    plt.tight_layout()

    output_png = os.path.join(output_dir, f"{base_name}_dbscan.png")
    plt.savefig(output_png, dpi=300)
    plt.close()
    print(f"  Saved plot: {output_png}")

def main():
    parser = argparse.ArgumentParser(description="1D Inter-Locus Spatial Cluster Sweep.")
    parser.add_argument("bed_inputs", nargs="*", help="Optional BED file(s).")
    parser.add_argument("--input_dir", default=DEFAULT_INPUT_DIR, help="Directory containing BED files")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, help="Directory to save plots")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not args.bed_inputs:
        files_to_process = glob.glob(os.path.join(args.input_dir, "*_cpg_features.bed"))
        files_to_process.sort()
        if not files_to_process:
            print(f"No BED files found in {args.input_dir}.")
            sys.exit(1)
    else:
        files_to_process = args.bed_inputs

    for bed_file in files_to_process:
        run_dbscan_and_decay(bed_file, output_dir=args.output_dir)

if __name__ == "__main__":
    main()
