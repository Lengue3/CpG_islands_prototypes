#!/usr/bin/env python3
import os
import sys
import glob
import argparse
import pandas as pd
from Bio import SeqIO

# Automatically resolve paths relative to project root (one level up from Scripts/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "Data")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "gardiner_bed")

def calc_cpg_stats(seq):
    seq_str = str(seq).upper()
    c_count = seq_str.count('C')
    g_count = seq_str.count('G')
    cpg_count = seq_str.count('CG')
    
    valid_len = len(seq_str) - seq_str.count('N')
    if valid_len == 0 or c_count == 0 or g_count == 0:
        return valid_len, 0.0, 0.0

    gc_content = (c_count + g_count) / valid_len
    obs_exp = (cpg_count * valid_len) / (c_count * g_count)

    return valid_len, gc_content, obs_exp

def find_cpg_islands(fasta_path, output_dir=DEFAULT_OUTPUT_DIR, window_size=200, step_size=100):
    os.makedirs(output_dir, exist_ok=True)
    
    # Gardiner-Frommer criteria
    min_length = 200
    min_gc = 0.50
    min_oe = 0.60

    base_name = os.path.splitext(os.path.basename(fasta_path))[0]
    out_bed = os.path.join(output_dir, f"{base_name}_cpg_features.bed")

    records = list(SeqIO.parse(fasta_path, "fasta"))
    if not records:
        print(f"Error: No FASTA records found in {fasta_path}")
        return None

    features = []

    for record in records:
        chrom = record.id
        seq = str(record.seq).upper()
        seq_len = len(seq)

        islands = []
        i = 0
        while i <= seq_len - window_size:
            subseq = seq[i : i + window_size]
            valid_len, gc_content, obs_exp = calc_cpg_stats(subseq)

            if valid_len >= window_size * 0.5 and gc_content >= min_gc and obs_exp >= min_oe:
                start = i
                end = i + window_size
                while end + step_size <= seq_len:
                    ext_subseq = seq[start : end + step_size]
                    _, ext_gc, ext_oe = calc_cpg_stats(ext_subseq)
                    if ext_gc >= min_gc and ext_oe >= min_oe:
                        end += step_size
                    else:
                        break

                if (end - start) >= min_length:
                    islands.append((start, end))
                    i = end
                else:
                    i += step_size
            else:
                i += step_size

        merged_islands = []
        for start, end in islands:
            if not merged_islands:
                merged_islands.append([start, end])
            else:
                if start <= merged_islands[-1][1]:
                    merged_islands[-1][1] = max(merged_islands[-1][1], end)
                else:
                    merged_islands.append([start, end])

        for idx, (start, end) in enumerate(merged_islands):
            mid = (start + end) // 2
            features.append({'chrom': chrom, 'start': start, 'end': end, 'feature': 'Island', 'midpoint': mid})

            # Calculate strict boundary with the PREVIOUS island to prevent overlapping North Shores
            if idx > 0:
                prev_end = merged_islands[idx - 1][1]
                prev_bound = (prev_end + start) // 2
            else:
                prev_bound = 0
            
            # North Shore: capped at 2kb or the midpoint between islands
            n_start = max(prev_bound, start - 2000)
            if n_start < start:
                features.append({
                    'chrom': chrom, 'start': n_start, 'end': start, 
                    'feature': 'North_Shore', 'midpoint': (n_start + start) // 2
                })

            # Calculate strict boundary with the NEXT island to prevent overlapping South Shores
            if idx + 1 < len(merged_islands):
                next_start = merged_islands[idx + 1][0]
                next_bound = (end + next_start) // 2
            else:
                next_bound = seq_len
                
            # South Shore: capped at 2kb or the midpoint between islands
            s_end = min(next_bound, end + 2000)
            if end < s_end:
                features.append({
                    'chrom': chrom, 'start': end, 'end': s_end, 
                    'feature': 'South_Shore', 'midpoint': (end + s_end) // 2
                })

    df = pd.DataFrame(features)
    if not df.empty:
        # Enforce standard BED sorting logic
        df = df.sort_values(by=['chrom', 'start']).reset_index(drop=True)
    
    # Save standard BED format (tab-separated, no header, zero-indexed)
    df.to_csv(out_bed, sep='\t', index=False, header=False)
    print(f"[GARDINER_FROMMER] Extracted {len(df)} CpG features -> {out_bed}")
    return out_bed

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
        
    print(f"No specific FASTA files passed. Automatically processing {len(found)} files in '{data_dir}'...")
    return found

def main():
    parser = argparse.ArgumentParser(description="Find CpG Islands and Shores (Gardiner-Frommer).")
    parser.add_argument("fasta_inputs", nargs="*", help="Optional FASTA file(s). If omitted, scans Data/")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR, help="Directory containing FASTA files")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, help="Directory for output BED file")
    parser.add_argument("--window_size", type=int, default=200, help="Custom sliding window size (bp)")
    parser.add_argument("--step_size", type=int, default=100, help="Custom step size (bp)")
    args = parser.parse_args()

    fasta_files = resolve_fasta_files(args.fasta_inputs, data_dir=args.data_dir)

    for fasta_file in fasta_files:
        find_cpg_islands(
            fasta_file, 
            output_dir=args.output_dir, 
            window_size=args.window_size,
            step_size=args.step_size
        )

if __name__ == "__main__":
    main()
