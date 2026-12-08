#!/usr/bin/env python3
import os
import pybedtools

# Resolve paths relative to project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
ANNOT_DIR = os.path.join(PROJECT_ROOT, "Annotations")

islands_bed = os.path.join(ANNOT_DIR, "hg38_cpg_islands.bed")
chrom_sizes = os.path.join(ANNOT_DIR, "hg38.chrom.sizes")

# Load BED tools
islands = pybedtools.BedTool(islands_bed)

# 1. Calculate Shores (0-2000 bp flanking, minus islands)
# .sort() is placed AFTER .subtract() so bedtools merge receives sorted input
shores = (
    islands.flank(g=chrom_sizes, b=2000)
    .subtract(islands)
    .sort()
    .merge()
)

# 2. Calculate Shelves (2000-4000 bp flanking, minus shores and islands)
shelves = (
    islands.flank(g=chrom_sizes, b=4000)
    .subtract(shores)
    .subtract(islands)
    .sort()
    .merge()
)

# Save outputs
shores.saveas(os.path.join(ANNOT_DIR, "hg38_cpg_shores.bed"))
shelves.saveas(os.path.join(ANNOT_DIR, "hg38_cpg_shelves.bed"))

print(f"[SUCCESS] Annotations saved to {ANNOT_DIR}")
