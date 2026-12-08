#!/usr/bin/env python3
import os
import sys
import glob
import time
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from matplotlib.ticker import ScalarFormatter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_INPUT_DIR = os.path.join(PROJECT_ROOT, "gardiner_bed")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Results")
DEFAULT_GC_DIR = os.path.join(PROJECT_ROOT, "gc_tracks")

DEFAULT_N_REPS = 500
DEFAULT_SEED = 42

def compute_1d_cluster_counts(pos_array, eps_range):
    if len(pos_array) == 0:
        return np.zeros_like(eps_range, dtype=int)
    if len(pos_array) == 1:
        return np.ones_like(eps_range, dtype=int)

    pos = np.sort(pos_array)
    gaps = np.diff(pos)
    sorted_gaps = np.sort(gaps)

    n_bridged = np.searchsorted(sorted_gaps, eps_range, side='right')
    return len(pos) - n_bridged

def merging_velocity(counts, eps_range):
    raw = -np.gradient(counts, eps_range / 1000.0)
    raw = np.clip(raw, a_min=0, a_max=None)
    return gaussian_filter1d(raw, sigma=30)

def load_gc_cdf_specs(gc_dir, island_df):
    """
    Reads GC tracks in chunks, extracts target chromosomes, builds 32-bit CDF arrays,
    and drops raw data immediately to keep peak RAM under 1.5 GB.
    """
    target_chroms = set(island_df['chrom'].unique())
    gc_files = sorted(glob.glob(os.path.join(gc_dir, "*.bed")))
    
    if not gc_files:
        print(f"[ERROR] No GC track BED files found in '{gc_dir}'.", flush=True)
        sys.exit(1)

    print(f"[INFO] Streaming GC tracks from '{gc_dir}' for {len(target_chroms)} chromosome(s)...", flush=True)
    t0 = time.time()

    gc_data = {chrom: {'pos': [], 'gc': []} for chrom in target_chroms}

    # Stream file in 5M-row chunks to prevent RAM spikes
    for f in gc_files:
        print(f"  Reading track file: {os.path.basename(f)}...", flush=True)
        for chunk in pd.read_csv(
            f, sep='\t', header=None, usecols=[0, 1, 3],
            names=['chrom', 'start', 'gc_frac'],
            dtype={'chrom': str, 'start': np.int32, 'gc_frac': np.float32},
            chunksize=5_000_000
        ):
            chunk = chunk[chunk['chrom'].isin(target_chroms)]
            if chunk.empty:
                continue

            for chrom, group in chunk.groupby('chrom'):
                gc_data[chrom]['pos'].append(group['start'].values)
                gc_data[chrom]['gc'].append(group['gc_frac'].values)

    cdf_specs = {}
    
    # Pre-build normalized cumulative distribution functions per chromosome
    for chrom, group in island_df.groupby('chrom'):
        n_pts = len(group)
        real_mid = np.sort(group['midpoint'].values.astype(float))

        if chrom not in gc_data or len(gc_data[chrom]['pos']) == 0:
            cdf_specs[chrom] = {'real': real_mid, 'n': n_pts}
            continue

        pos = np.concatenate(gc_data[chrom]['pos'])
        gc = np.concatenate(gc_data[chrom]['gc'])

        sort_idx = np.argsort(pos)
        pos = pos[sort_idx]
        gc = gc[sort_idx]

        # Lambda intensity formulation
        lambda_x = np.where(gc >= 0.50, gc, gc * 0.1).astype(np.float32)
        total_intensity = lambda_x.sum(dtype=np.float64)
        
        if total_intensity <= 0:
            lambda_x = np.ones_like(lambda_x)
            total_intensity = lambda_x.sum(dtype=np.float64)

        cdf = (np.cumsum(lambda_x, dtype=np.float64) / total_intensity).astype(np.float32)

        cdf_specs[chrom] = {
            'n': n_pts,
            'real': real_mid,
            'positions': pos,
            'cdf': cdf
        }

    # Free raw chunk buffer memory
    del gc_data
    print(f"[INFO] Built CDF specifications in {time.time() - t0:.2f}s (RAM < 1.5 GB)\n", flush=True)
    return cdf_specs

def draw_ipp_continuous_positions(spec, rng):
    if 'cdf' not in spec:
        return spec['real']

    u = rng.uniform(0.0, 1.0, size=spec['n'])
    simulated_pos = np.interp(u, spec['cdf'], spec['positions'])
    return np.sort(simulated_pos)

def run_dbscan_and_decay(bed_path, cdf_specs, output_dir=DEFAULT_OUTPUT_DIR,
                         n_reps=DEFAULT_N_REPS, seed=DEFAULT_SEED):
    
    raw_df = pd.read_csv(bed_path, sep='\t', header=None, dtype={0: str})
    
    if len(raw_df.columns) >= 5:
        df = raw_df.iloc[:, :5].copy()
        df.columns = ['chrom', 'start', 'end', 'feature', 'midpoint']
        df['feature'] = df['feature'].astype(str)
        df = df.dropna(subset=['feature'])
    elif len(raw_df.columns) >= 3:
        df = raw_df.iloc[:, :3].copy()
        df.columns = ['chrom', 'start', 'end']
        df['feature'] = 'Island'
        df['midpoint'] = (df['start'] + df['end']) // 2
    else:
        print(f"Warning: File {bed_path} has fewer than 3 columns. Skipping.", flush=True)
        return

    base_name = os.path.splitext(os.path.basename(bed_path))[0]
    for suffix in ['_cpg_features', '_cpg_islands']:
        if base_name.endswith(suffix):
            base_name = base_name[:-len(suffix)]

    eps_range = np.arange(100, 200100, 100)
    print(f"Running Continuous IPP Spatial Cluster Sweep for {base_name} ({n_reps} reps, seed={seed})...", flush=True)

    island_df = df[df['feature'] == 'Island'].copy()
    if island_df.empty:
        print(f"  No 'Island' features found in {base_name}. Skipping.", flush=True)
        return

    island_df = island_df.drop_duplicates(subset=['chrom', 'midpoint']).copy()
    color = '#2563eb'

    # Real Data Clustering
    real_counts = np.zeros_like(eps_range, dtype=int)
    for chrom, group in island_df.groupby('chrom'):
        real_counts += compute_1d_cluster_counts(group['midpoint'].values, eps_range)
    real_decay = merging_velocity(real_counts, eps_range)

    # IPP Control Replicates
    rng = np.random.default_rng(seed)
    rep_counts = np.zeros((n_reps, len(eps_range)), dtype=float)
    rep_decay = np.zeros((n_reps, len(eps_range)), dtype=float)

    for r in range(n_reps):
        counts = np.zeros_like(eps_range, dtype=int)
        for chrom, spec in cdf_specs.items():
            counts += compute_1d_cluster_counts(draw_ipp_continuous_positions(spec, rng), eps_range)
        rep_counts[r] = counts
        rep_decay[r] = merging_velocity(counts, eps_range)
        if (r + 1) % 100 == 0 or (r + 1) == n_reps:
            print(f"  Replicate {r + 1}/{n_reps} done", flush=True)

    counts_lo, counts_med, counts_hi = np.percentile(rep_counts, [2.5, 50, 97.5], axis=0)
    decay_lo, decay_med, decay_hi = np.percentile(rep_decay, [2.5, 50, 97.5], axis=0)

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    x = eps_range / 1000.0
    band_label = f"Continuous IPP Control 95% envelope (n={n_reps})"

    # Left Panel: Cluster Count Decay
    ax1.fill_between(x, counts_lo, counts_hi, color='#64748b', alpha=0.3, linewidth=0, label=band_label)
    ax1.plot(x, counts_med, linewidth=1.5, color='#64748b', linestyle='--', label="IPP Control median")
    ax1.plot(x, real_counts, linewidth=2, color=color, label="Real Islands")
    ax1.set_title(f"Cluster Count Decay: {base_name}", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Epsilon (kb) [Log Scale]", fontsize=10)
    ax1.set_ylabel("Total Number of Clusters", fontsize=10)
    ax1.set_xscale('log')
    ax1.set_xlim(left=0.1, right=200.0)
    ax1.xaxis.set_major_formatter(formatter)
    ax1.grid(True, linestyle='--', alpha=0.5, which='both')
    ax1.legend()

    # Right Panel: Merging Velocity
    ax2.fill_between(x, decay_lo, decay_hi, color='#64748b', alpha=0.3, linewidth=0, label=band_label)
    ax2.plot(x, decay_med, linewidth=1.5, color='#64748b', linestyle='--', label="IPP Control median")
    ax2.plot(x, real_decay, linewidth=2, color=color, label="Real Islands")
    ax2.set_title(f"Merging Velocity (-dN/dEps): {base_name}", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Epsilon (kb) [Log Scale]", fontsize=10)
    ax2.set_ylabel("Clusters Merged / 1 kb ΔEpsilon", fontsize=10)
    ax2.set_xscale('log')
    ax2.set_xlim(left=0.1, right=200.0)
    ax2.xaxis.set_major_formatter(formatter)
    
    max_y = max(np.max(real_decay) * 1.05, np.max(decay_hi) * 1.05, 1.0)
    ax2.set_ylim(bottom=0, top=max_y)
    ax2.grid(True, linestyle='--', alpha=0.5, which='both')
    ax2.legend()

    plt.suptitle(f"Continuous IPP CpG Dynamics: {base_name}", fontsize=13, y=0.98)
    plt.tight_layout()

    output_png = os.path.join(output_dir, f"{base_name}_dbscan_islands_ipp.png")
    plt.savefig(output_png, dpi=300)
    plt.close()
    print(f"  [SUCCESS] Saved plot -> {output_png}\n", flush=True)

def main():
    parser = argparse.ArgumentParser(description="1D Cluster Sweep using Continuous IPP Background Control.")
    parser.add_argument("bed_inputs", nargs="*", help="Optional BED file(s).")
    parser.add_argument("--input_dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gc_dir", default=DEFAULT_GC_DIR)
    parser.add_argument("--n_reps", type=int, default=DEFAULT_N_REPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    files_to_process = args.bed_inputs or sorted(glob.glob(os.path.join(args.input_dir, "*.bed")))
    if not files_to_process:
        print(f"No BED files found in {args.input_dir}.", flush=True)
        sys.exit(1)

    # First load target BED islands to identify required chromosomes
    first_bed = pd.read_csv(files_to_process[0], sep='\t', header=None, dtype={0: str})
    first_bed.columns = ['chrom', 'start', 'end', 'feature', 'midpoint'] if len(first_bed.columns) >= 5 else ['chrom', 'start', 'end']
    if 'feature' in first_bed.columns:
        first_bed = first_bed[first_bed['feature'] == 'Island']
    
    # Load GC track into lightweight 32-bit CDFs
    cdf_specs = load_gc_cdf_specs(args.gc_dir, first_bed)

    for bed_file in files_to_process:
        run_dbscan_and_decay(bed_file, cdf_specs, output_dir=args.output_dir, n_reps=args.n_reps, seed=args.seed)

if __name__ == "__main__":
    main()
