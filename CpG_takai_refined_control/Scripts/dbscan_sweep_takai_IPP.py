#!/usr/bin/env python3
import os
import sys
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from matplotlib.ticker import ScalarFormatter

# Automatically resolve paths relative to project root (one level up from Scripts/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_INPUT_DIR = os.path.join(PROJECT_ROOT, "takai_bed")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Results")
DEFAULT_GC_DIR = os.path.join(PROJECT_ROOT, "gc_tracks")

DEFAULT_N_REPS = 500
DEFAULT_SEED = 42

def compute_1d_cluster_counts(pos_array, eps_range):
    """
    Computes exact 1D connected component counts across all epsilon values 
    in O(N log N) time using sorted gap vectorization.
    """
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

def build_ipp_continuous_cdf(df, gc_track_df):
    """
    Builds a continuous cumulative density function (CDF) for IPP sampling per chromosome.
    Intensity lambda(x) is derived directly from the continuous GC track with Takai & Jones
    weighting (min_gc >= 0.55).
    """
    cdf_specs = {}

    for chrom, group in df.groupby('chrom'):
        n_pts = len(group)
        real_mid = np.sort(group['midpoint'].values.astype(float))

        chrom_gc = gc_track_df[gc_track_df['chrom'] == chrom] if gc_track_df is not None else None

        if chrom_gc is None or chrom_gc.empty or n_pts == 0:
            cdf_specs[chrom] = {'real': real_mid}
            continue

        # Sort coordinates along chromosome
        chrom_gc = chrom_gc.sort_values('start').reset_index(drop=True)
        positions = chrom_gc['start'].values.astype(float)
        gc_intensity = chrom_gc['gc_frac'].values.astype(float)

        # Takai & Jones biological threshold: primary weight for GC >= 0.55
        lambda_x = np.where(gc_intensity >= 0.55, gc_intensity, gc_intensity * 0.1)

        total_intensity = lambda_x.sum()
        if total_intensity <= 0:
            lambda_x = np.ones_like(lambda_x)
            total_intensity = lambda_x.sum()

        # Continuous Cumulative Distribution Function (CDF)
        cdf = np.cumsum(lambda_x) / total_intensity

        cdf_specs[chrom] = {
            'n': n_pts,
            'positions': positions,
            'cdf': cdf
        }

    return cdf_specs

def draw_ipp_continuous_positions(spec, rng):
    """
    Draws n independent points from a continuous IPP using Inverse CDF Transform Sampling:
    U ~ Uniform(0, 1) -> X = InverseCDF(U)
    """
    if 'cdf' not in spec:
        return spec['real']

    u = rng.uniform(0.0, 1.0, size=spec['n'])
    # Fast linear interpolation across the continuous CDF
    simulated_pos = np.interp(u, spec['cdf'], spec['positions'])
    return np.sort(simulated_pos)

def run_dbscan_and_decay(bed_path, output_dir=DEFAULT_OUTPUT_DIR, gc_track_df=None,
                         n_reps=DEFAULT_N_REPS, seed=DEFAULT_SEED):
    if not os.path.exists(bed_path):
        print(f"Warning: File {bed_path} does not exist. Skipping.")
        return

    # Dynamic file reading to accommodate both 3-column and 5-column BED files
    raw_df = pd.read_csv(bed_path, sep='\t', header=None, dtype={0: str})
    
    if len(raw_df.columns) >= 5:
        # 5-column BED from find_cpg_takai.py
        df = raw_df.iloc[:, :5].copy()
        df.columns = ['chrom', 'start', 'end', 'feature', 'midpoint']
        df['feature'] = df['feature'].astype(str)
        df = df.dropna(subset=['feature'])
    elif len(raw_df.columns) >= 3:
        # Standard 3-column BED file
        df = raw_df.iloc[:, :3].copy()
        df.columns = ['chrom', 'start', 'end']
        df['feature'] = 'Island'
        df['midpoint'] = (df['start'] + df['end']) // 2
    else:
        print(f"Warning: File {bed_path} has fewer than 3 columns. Skipping.")
        return

    base_name = os.path.splitext(os.path.basename(bed_path))[0]
    for suffix in ['_cpg_features', '_cpg_islands']:
        if base_name.endswith(suffix):
            base_name = base_name[:-len(suffix)]

    # Expanded sweep starting at 0.1 kb (100 bp) to match fine continuous resolution
    eps_range = np.arange(100, 200100, 100)

    print(f"Running Continuous IPP Spatial Cluster Sweep for {base_name} ({n_reps} reps, seed={seed})...")

    # Isolate only the Islands and drop duplicates
    island_df = df[df['feature'] == 'Island'].copy()
    if island_df.empty:
        print(f"  No 'Island' features found in {base_name}. Skipping.")
        return

    island_df = island_df.drop_duplicates(subset=['chrom', 'midpoint']).copy()
    color = '#2563eb'

    if gc_track_df is None:
        raise ValueError("A GC track dataframe must be provided.")
    
    # Precompute continuous IPP CDFs
    cdf_specs = build_ipp_continuous_cdf(island_df, gc_track_df)

    # Compute Real Data Clustering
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
            print(f"  replicate {r + 1}/{n_reps}")

    counts_lo, counts_med, counts_hi = np.percentile(rep_counts, [2.5, 50, 97.5], axis=0)
    decay_lo, decay_med, decay_hi = np.percentile(rep_decay, [2.5, 50, 97.5], axis=0)

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    x = eps_range / 1000.0
    band_label = f"Continuous IPP Control 95% envelope (n={n_reps})"

    # Left Panel: Cluster Count Decay (Log Scale)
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

    # Right Panel: Merging Velocity (Log Scale)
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

    plt.suptitle(f"Takai CpG Continuous IPP Dynamics (0.1–200 kb): {base_name}", fontsize=13, y=0.98)
    plt.tight_layout()

    output_png = os.path.join(output_dir, f"{base_name}_dbscan_islands_ipp.png")
    plt.savefig(output_png, dpi=300)
    plt.close()
    print(f"  Saved plot: {output_png}")

def main():
    parser = argparse.ArgumentParser(description="1D Inter-Locus Spatial Cluster Sweep with Continuous IPP Background Control (Takai).")
    parser.add_argument("bed_inputs", nargs="*", help="Optional BED file(s).")
    parser.add_argument("--input_dir", default=DEFAULT_INPUT_DIR, help="Directory containing BED files")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, help="Directory to save plots")
    parser.add_argument("--gc_dir", default=DEFAULT_GC_DIR, help="Directory containing GC track BED files")
    parser.add_argument("--n_reps", type=int, default=DEFAULT_N_REPS, help="Number of GC-control replicates (200-1000 recommended)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for reproducible control draws")
    args = parser.parse_args()

    if args.n_reps < 1:
        print("Error: --n_reps must be >= 1.")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    if not args.bed_inputs:
        files_to_process = glob.glob(os.path.join(args.input_dir, "*.bed"))
        files_to_process.sort()
        if not files_to_process:
            print(f"No BED files found in {args.input_dir}.")
            sys.exit(1)
    else:
        files_to_process = args.bed_inputs

    gc_files = glob.glob(os.path.join(args.gc_dir, "*.bed"))
    if not gc_files:
        print(f"Error: No GC track BED files found in {args.gc_dir}. Please run the GC track generator first.")
        sys.exit(1)
    
    print(f"Loading {len(gc_files)} GC background tracks from {args.gc_dir}...")
    gc_dfs = []
    for f in gc_files:
        tmp = pd.read_csv(f, sep='\t', header=None, names=['chrom', 'start', 'end', 'gc_frac'], dtype={'chrom': str})
        gc_dfs.append(tmp)
    gc_df = pd.concat(gc_dfs, ignore_index=True)

    for bed_file in files_to_process:
        run_dbscan_and_decay(bed_file, output_dir=args.output_dir, gc_track_df=gc_df,
                             n_reps=args.n_reps, seed=args.seed)

if __name__ == "__main__":
    main()