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
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "HB_results")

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

def find_cpg_islands(fasta_path, output_dir=DEFAULT_OUTPUT_DIR, window_size=None, step_size=None):
    os.makedirs(output_dir, exist_ok=True)
    
    # Standard Gardiner-Garden & Frommer criteria
    min_length = 200
    min_gc = 0.50
    min_oe = 0.60
    w_size = window_size if window_size is not None else 200
    s_size = step_size if step_size is not None else 100

    base_name = os.path.splitext(os.path.basename(fasta_path))[0]
    out_bed = os.path.join(output_dir, f"{base_name}_cpg_islands.bed")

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
        while i <= seq_len - w_size:
            subseq = seq[i : i + w_size]
            valid_len, gc_content, obs_exp = calc_cpg_stats(subseq)

            if valid_len >= w_size * 0.5 and gc_content >= min_gc and obs_exp >= min_oe:
                start = i
                end = i + w_size
                while end + s_size <= seq_len:
                    ext_subseq = seq[start : end + s_size]
                    _, ext_gc, ext_oe = calc_cpg_stats(ext_subseq)
                    if ext_gc >= min_gc and ext_oe >= min_oe:
                        end += s_size
                    else:
                        break

                if (end - start) >= min_length:
                    islands.append((start, end))
                    i = end
                else:
                    i += s_size
            else:
                i += s_size

        merged_islands = []
        for start, end in islands:
            if not merged_islands:
                merged_islands.append([start, end])
            else:
                if start <= merged_islands[-1][1]:
                    merged_islands[-1][1] = max(merged_islands[-1][1], end)
                else:
                    merged_islands.append([start, end])

        for start, end in merged_islands:
            # Strictly proper 3-column BED format for islands only
            features.append({'chrom': chrom, 'start': start, 'end': end})

    df = pd.DataFrame(features, columns=['chrom', 'start', 'end'])
    if not df.empty:
        df = df.sort_values(by=['chrom', 'start']).reset_index(drop=True)
    
    # Save as standard BED: tab-separated, no header, no index
    df.to_csv(out_bed, sep='\t', index=False, header=False)
    print(f"[GGF] Extracted {len(df)} CpG islands -> {out_bed}")
    return out_bed

def resolve_fasta_files(inputs, data_dir=DEFAULT_DATA_DIR):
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
    parser = argparse.ArgumentParser(description="Find CpG Islands.")
    parser.add_argument("fasta_inputs", nargs="*", help="Optional FASTA file(s). If omitted, scans Data/")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR, help="Directory containing FASTA files")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, help="Directory for output BED file")
    parser.add_argument("--window_size", type=int, default=None, help="Custom sliding window size (bp)")
    parser.add_argument("--step_size", type=int, default=None, help="Custom step size (bp)")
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
