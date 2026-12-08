#!/usr/bin/env python3
import os
import sys
import glob
import time
import argparse
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

# Automatically resolve paths relative to project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "Data")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "gc_tracks")

def read_fasta_fast(fasta_path):
    """Fast line-by-line FASTA generator bypassing Biopython overhead."""
    chrom = None
    seq_chunks = []
    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if chrom is not None:
                    yield chrom, "".join(seq_chunks)
                chrom = line[1:].split()[0]
                seq_chunks = []
            else:
                seq_chunks.append(line.upper())
        if chrom is not None:
            yield chrom, "".join(seq_chunks)

def resolve_fasta_files(inputs, data_dir=DEFAULT_DATA_DIR):
    if inputs:
        resolved = []
        for inp in inputs:
            if os.path.exists(inp):
                resolved.append(inp)
            elif os.path.exists(os.path.join(data_dir, inp)):
                resolved.append(os.path.join(data_dir, inp))
            else:
                print(f"[ERROR] Specified FASTA file '{inp}' not found.", flush=True)
                sys.exit(1)
        return resolved
    
    patterns = [os.path.join(data_dir, "*.fa"), os.path.join(data_dir, "*.fasta")]
    found = []
    for p in patterns:
        found.extend(glob.glob(p))
    found.sort()
    
    if not found:
        print(f"[ERROR] No FASTA files found in '{data_dir}'.", flush=True)
        sys.exit(1)
        
    return found

def generate_continuous_gc_track_fast(fasta_path, output_dir=DEFAULT_OUTPUT_DIR, sigma=100.0, step_size=20):
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(fasta_path))[0]
    out_bed = os.path.join(output_dir, f"{base_name}_gc_track.bed")

    print(f"{'='*75}", flush=True)
    print(f"[START] Processing FASTA : {os.path.basename(fasta_path)}", flush=True)
    print(f"        Output Target  : {out_bed}", flush=True)
    print(f"        Parameters     : Sigma = {sigma} bp | Step Size = {step_size} bp", flush=True)
    print(f"{'='*75}\n", flush=True)

    file_start_time = time.time()
    first_chrom = True
    chrom_count = 0

    bin_size = 10  # 10 bp sub-binning factor for 50x convolution speedup
    sigma_binned = sigma / bin_size

    for chrom, seq_str in read_fasta_fast(fasta_path):
        chrom_count += 1
        chrom_start_time = time.time()
        seq_len = len(seq_str)

        if seq_len == 0:
            print(f"  [Chr {chrom_count:02d}] {chrom:<15} | EMPTY SEQUENCE", flush=True)
            continue

        # Immediate progress update before computation
        print(f"  [Chr {chrom_count:02d}] {chrom:<15} | Length: {seq_len:>11,} bp | Computing continuous track...", end="", flush=True)

        # 1. Byte conversion to 1D array
        seq_arr = np.frombuffer(seq_str.encode('ascii'), dtype=np.int8)
        gc_mask = ((seq_arr == ord('G')) | (seq_arr == ord('C'))).astype(np.float32)
        valid_mask = (seq_arr != ord('N')).astype(np.float32)

        # 2. Pad array to multiple of bin_size (10 bp)
        pad_len = (bin_size - (seq_len % bin_size)) % bin_size
        if pad_len > 0:
            gc_mask = np.pad(gc_mask, (0, pad_len), mode='constant', constant_values=0)
            valid_mask = np.pad(valid_mask, (0, pad_len), mode='constant', constant_values=0)

        # 3. Sum into 10 bp sub-bins
        gc_binned = gc_mask.reshape(-1, bin_size).sum(axis=1)
        valid_binned = valid_mask.reshape(-1, bin_size).sum(axis=1)

        # 4. Fast Gaussian convolution on binned array
        gc_smooth = gaussian_filter1d(gc_binned, sigma=sigma_binned, mode='constant', cval=0.0)
        valid_smooth = gaussian_filter1d(valid_binned, sigma=sigma_binned, mode='constant', cval=0.0)

        # Continuous local intensity lambda(x) at 10 bp resolution
        intensity_binned = np.where(valid_smooth > 1e-5, gc_smooth / valid_smooth, 0.0)

        # 5. Extract step_size (20 bp) evaluation grid
        grid_step_binned = step_size // bin_size
        grid_coords = np.arange(0, seq_len, step_size, dtype=np.int64)
        end_coords = np.minimum(grid_coords + step_size, seq_len)

        binned_indices = np.arange(0, len(intensity_binned), grid_step_binned)[:len(grid_coords)]
        grid_intensity = np.round(intensity_binned[binned_indices], 5)

        # 6. Stream directly to BED file
        df_chrom = pd.DataFrame({
            'chrom': chrom,
            'start': grid_coords,
            'end': end_coords,
            'gc_frac': grid_intensity
        })

        mode = 'w' if first_chrom else 'a'
        df_chrom.to_csv(out_bed, sep='\t', index=False, header=False, mode=mode)
        first_chrom = False

        chrom_elapsed = time.time() - chrom_start_time
        print(f" Done in {chrom_elapsed:>5.2f}s ({len(df_chrom):,} rows)", flush=True)

    print(f"\n{'-'*75}", flush=True)
    print(f"[DONE] Continuous track created -> {out_bed}", flush=True)
    print(f"       Total Time: {time.time() - file_start_time:.2f}s", flush=True)
    print(f"{'='*75}\n", flush=True)

def main():
    parser = argparse.ArgumentParser(description="Generate fast continuous Gaussian-smoothed GC track from FASTA(s).")
    parser.add_argument("fasta_inputs", nargs="*", help="Optional FASTA file(s)")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sigma", type=float, default=100.0, help="Gaussian kernel standard deviation in bp (default: 100)")
    parser.add_argument("--step_size", type=int, default=20, help="Grid sampling resolution in bp (default: 20)")
    args = parser.parse_args()

    fasta_files = resolve_fasta_files(args.fasta_inputs, data_dir=args.data_dir)

    for fasta_file in fasta_files:
        generate_continuous_gc_track_fast(
            fasta_file, 
            output_dir=args.output_dir, 
            sigma=args.sigma,
            step_size=args.step_size
        )

if __name__ == "__main__":
    main()