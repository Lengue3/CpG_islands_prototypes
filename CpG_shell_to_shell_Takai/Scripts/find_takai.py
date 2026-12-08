#!/usr/bin/env python3
import os
import glob
import pybedtools
from pyfaidx import Fasta

# Resolve paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
ANNOT_DIR = os.path.join(PROJECT_ROOT, "Annotations")

# Updated input path for per-chromosome FASTAs
FASTA_DIR = "/home/pablen_unix/CRG/Inputs/Data"

chrom_sizes = os.path.join(ANNOT_DIR, "/home/pablen_unix/CRG/Inputs/Annotations/hg38.chrom.sizes")
islands_bed = os.path.join(ANNOT_DIR, "hg38_takai_jones_cpg_islands.bed")

def calculate_cpg_features(seq):
    """Calculates GC content and Observed/Expected CpG ratio."""
    seq = seq.upper()
    length = len(seq)
    c_count = seq.count('C')
    g_count = seq.count('G')
    cg_count = seq.count('CG')
    
    if length == 0 or c_count == 0 or g_count == 0:
        return 0.0, 0.0
        
    gc_content = (c_count + g_count) / length
    oe_ratio = (cg_count * length) / (c_count * g_count)
    
    return gc_content, oe_ratio

def find_takai_jones_islands(fasta_dir, output_bed, window_size=500, step_size=100):
    """Scans a directory of chromosome FASTA files for Takai-Jones CpG islands."""
    fasta_files = glob.glob(os.path.join(fasta_dir, "*.fa"))
    if not fasta_files:
        raise FileNotFoundError(f"No .fa files found in {fasta_dir}")
        
    print(f"Scanning {len(fasta_files)} FASTA files in {fasta_dir} for Takai-Jones CpG Islands...")
    
    with open(output_bed, 'w') as out_bed:
        for fasta_path in fasta_files:
            print(f"Processing {os.path.basename(fasta_path)}...")
            genome = Fasta(fasta_path)
            
            for chrom in genome.keys():
                seq = str(genome[chrom])
                seq_len = len(seq)
                
                # Sliding window approach
                for start in range(0, seq_len - window_size + 1, step_size):
                    end = start + window_size
                    window_seq = seq[start:end]
                    
                    if 'N' in window_seq.upper():
                        continue
                        
                    gc_content, oe_ratio = calculate_cpg_features(window_seq)
                    
                    if gc_content >= 0.55 and oe_ratio >= 0.65:
                        out_bed.write(f"{chrom}\t{start}\t{end}\n")
                        
    print(f"Raw islands saved to {output_bed}")

if __name__ == "__main__":
    os.makedirs(ANNOT_DIR, exist_ok=True)
    
    # 1. Generate the Takai-Jones islands dynamically from directory
    if not os.path.exists(islands_bed):
        find_takai_jones_islands(FASTA_DIR, islands_bed)
    
    # Load BED tools and merge overlapping Takai-Jones windows into continuous islands
    raw_islands = pybedtools.BedTool(islands_bed)
    islands = raw_islands.sort().merge()
    islands.saveas(islands_bed)
    
    print("Calculating Shores and Shelves...")
    
    # 2. Calculate Shores (0-2000 bp flanking, minus islands)[cite: 1]
    shores = (
        islands.flank(g=chrom_sizes, b=2000)
        .subtract(islands)
        .sort()
        .merge()
    )
    
    # 3. Calculate Shelves (2000-4000 bp flanking, minus shores and islands)[cite: 1]
    shelves = (
        islands.flank(g=chrom_sizes, b=4000)
        .subtract(shores)
        .subtract(islands)
        .sort()
        .merge()
    )
    
    # Save outputs[cite: 1]
    shores.saveas(os.path.join(ANNOT_DIR, "hg38_takai_jones_cpg_shores.bed"))
    shelves.saveas(os.path.join(ANNOT_DIR, "hg38_takai_jones_cpg_shelves.bed"))
    
    print(f"[SUCCESS] Takai-Jones annotations saved to {ANNOT_DIR}")
