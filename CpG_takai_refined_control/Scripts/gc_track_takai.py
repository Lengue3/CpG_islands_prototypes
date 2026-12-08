#!/usr/bin/env python3
import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
from Bio import SeqIO
from scipy.ndimage import gaussian_filter1d

# Automatically resolve paths relative to project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "Data")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "gc_tracks")

def resolve_fasta_files(inputs, data_dir=DEFAULT_DATA_DIR):
    """Resolves input list or defaults to all .fa/.fasta files in data_dir."""
    if inputs:
        resolved = []
        for inp in inputs:
            if os.path.exists(inp):
                resolved.append(inp)
            elif os.path.exists(os.path.join(data_dir, inp)):
                resolved.append(os.path.join(data_dir, inp))
            else:
                print(f"Error: Specified FASTA file '{inp}' not found.")
                sys.exit(1)
        return resolved
    
    patterns = [os.path.join(data_dir, "*.fa"), os.path.join(data_dir, "*.fasta")]
    found = []
    for p in patterns:
        found.extend(glob.glob(p))
    found.sort()
    
    if not found:
        print(f"Error: No FASTA files (*.fa, *.fasta) found in '{data_dir}'.")
        sys.exit(1)
        
    print(f"Automatically processing {len(found)} files in '{data_dir}'...")
    return found

def generate_continuous_gc_track(fasta_path, output_dir=DEFAULT_OUTPUT_DIR, sigma=100.0, step_size=20):
    """
    Computes continuous GC intensity lambda(x) using Gaussian kernel convolution.
    sigma=100 bp matches the ~200 bp fundamental resolution of CpG island detection.
    step_size=20 bp provides a dense grid for fast, accurate continuous interpolation.
    """
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(fasta_path))[0]
    out_bed = os.path.join(output_dir, f"{base_name}_gc_track.bed")

    records = list(SeqIO.parse(fasta_path, "fasta"))
    features = []

    for record in records:
        chrom = record.id
        seq_str = str(record.seq).upper()
        seq_len = len(seq_str)
        if seq_len == 0:
            continue

        # Convert sequence to binary arrays for vector convolution
        seq_arr = np.frombuffer(seq_str.encode('ascii'), dtype=np.int8)
        gc_mask = (seq_arr == ord('G')) | (seq_arr == ord('C'))
        valid_mask = (seq_arr != ord('N'))

        # Continuous 1D Gaussian kernel convolution
        gc_smooth = gaussian_filter1d(gc_mask.astype(float), sigma=sigma, mode='constant', cval=0.0)
        valid_smooth = gaussian_filter1d(valid_mask.astype(float), sigma=sigma, mode='constant', cval=0.0)

        # Continuous local GC intensity profile lambda(x)
        gc_intensity = np.where(valid_smooth > 1e-5, gc_smooth / valid_smooth, 0.0)

        # Sample fine evaluation grid
        grid_coords = np.arange(0, seq_len, step_size)
        grid_intensity = gc_intensity[grid_coords]

        for start_pos, val in zip(grid_coords, grid_intensity):
            end_pos = min(start_pos + step_size, seq_len)
            features.append({
                'chrom': chrom,
                'start': start_pos,
                'end': end_pos,
                'gc_frac': round(float(val), 5)
            })

    df = pd.DataFrame(features)
    if not df.empty:
        df.to_csv(out_bed, sep='\t', index=False, header=False)
        print(f"[CONTINUOUS_GC] Generated intensity track -> {out_bed}")
    else:
        print(f"Warning: No valid sequences found in {fasta_path}")

def main():
    parser = argparse.ArgumentParser(description="Generate continuous Gaussian-smoothed GC track from FASTA(s).")
    parser.add_argument("fasta_inputs", nargs="*", help="Optional FASTA file(s). If omitted, scans Data/")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR, help="Directory containing FASTA files")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, help="Directory for output GC BED files")
    parser.add_argument("--sigma", type=float, default=100.0, help="Gaussian kernel standard deviation in bp (default: 100)")
    parser.add_argument("--step_size", type=int, default=20, help="Grid sampling step size in bp (default: 20)")
    args = parser.parse_args()

    fasta_files = resolve_fasta_files(args.fasta_inputs, data_dir=args.data_dir)

    for fasta_file in fasta_files:
        generate_continuous_gc_track(
            fasta_file, 
            output_dir=args.output_dir, 
            sigma=args.sigma,
            step_size=args.step_size
        )

if __name__ == "__main__":
    main()