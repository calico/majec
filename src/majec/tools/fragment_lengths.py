#!/usr/bin/env python
# get_cDNA_fragment_stats.py
"""
Estimate cDNA fragment-length statistics (mean, SD) from BAM files.

DEPRECATED (removed in 0.4.0, with majec_run_pipeline --frag_stats_dir). Since
0.2.0 the pipeline measures the fragment-length distribution itself during the
EqC builder's BAM scan, in transcript coordinates, which is better than this
tool's genomic TLEN for spliced libraries. Single-end data has nothing to
measure (use --mean_fragment_length), and pre-0.2.0 TPM cannot be reproduced in
0.2.x anyway (counts and the effective-length model both changed).

It samples properly paired, unspliced alignments from a genome BAM and uses
their template length (TLEN), restricted to [min_len, max_len]. Pairs whose
mates lie in different exons can include intron length in TLEN, so on spliced
libraries its estimates can differ from transcript-coordinate measurements
(see docs/algorithm_details.md, "Effective length and TPM").
"""

import logging
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from pathlib import Path
import fileinput

import pysam

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


DEPRECATION = (
    "majec_calc_frag_len is deprecated and will be removed in 0.4.0. "
    "majec_run_pipeline measures the fragment-length distribution during its BAM "
    "scan (paired-end data); for single-end data use --mean_fragment_length."
)


def get_cDNA_fragment_stats(
    bam_path: Path,
    output_dir: Path,
    num_pairs_to_sample: int,
    min_len: int,
    max_len: int,
    burn_in_fraction: float = 0.1,
):
    """
    Calculates the mean and standard deviation of the cDNA fragment length on intra-exonic read pairs from a BAM file.

    Reads the BAM with pysam in file order. A record counts when it is properly
    paired (flag 0x2), its CIGAR has no N (unspliced) and min_len < TLEN <
    max_len; only the leftmost mate has a positive TLEN, so each pair counts
    once. The first burn_in_fraction x num_pairs_to_sample qualifying pairs are
    skipped (sorted BAMs start in one region), and the next num_pairs_to_sample
    are used. (Until 0.3.0 this was a samtools | awk shell pipeline; the filters
    are the same, and the statistics are no longer rounded to 6 digits.)

    Returns:
        A tuple of (output_path, success_boolean, error_message_or_None).
    """
    output_path = output_dir / f"{bam_path.stem}_cDNA_frag_stats.json"
    num_to_skip = int(num_pairs_to_sample * burn_in_fraction)

    lengths = []
    qualifying = 0
    try:
        with pysam.AlignmentFile(str(bam_path), "rb") as bam:
            for read in bam.fetch(until_eof=True):
                if not read.flag & 0x2:
                    continue
                if "N" in (read.cigarstring or ""):
                    continue
                tlen = read.template_length
                if not (min_len < tlen < max_len):
                    continue
                qualifying += 1
                if qualifying <= num_to_skip:
                    continue
                lengths.append(tlen)
                if len(lengths) >= num_pairs_to_sample:
                    break
    except (OSError, ValueError) as e:
        error_message = f"Error reading {bam_path.name}: {e}"
        logging.error(error_message)
        return output_path, False, error_message

    if not lengths:
        logging.warning(
            f"No valid intra-exonic pairs found for {bam_path.name} within the range [{min_len}, {max_len}]. Cannot calculate stats."
        )
        return (
            output_path,
            False,
            f"No valid pairs found in range [{min_len}, {max_len}]",
        )

    n = len(lengths)
    mean = sum(lengths) / n
    # population SD, with the same 1e-9 guard as the original awk
    std_dev = math.sqrt(sum(x * x for x in lengths) / n - mean**2 + 1e-9)

    stats = {
        "sample_name": bam_path.stem,
        "bam_path": str(bam_path),
        "pairs_in_reservoir": num_pairs_to_sample,
        "min_length_filter": min_len,
        "max_length_filter": max_len,
        "mean": mean,
        "std_dev": std_dev,
    }

    # Write to a structured JSON file for easy parsing later
    with open(output_path, "w") as f:
        json.dump(stats, f, indent=2)

    return output_path, True, None


def process_bam_list(
    bam_list_file: str,
    output_dir: str,
    num_samples: int,
    num_workers: int,
    min_frag_len: int,
    max_frag_len: int,
    burn_in_fraction: float,
):
    """Process multiple BAM files in parallel with pre-flight checks."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Use the robust stdin/file input method
    input_source = bam_list_file if bam_list_file is not None else "-"
    bam_paths = [
        Path(line.strip())
        for line in fileinput.input(files=input_source)
        if line.strip()
    ]

    # Pre-flight check: ensure files exist
    valid_bams = [bam for bam in bam_paths if bam.exists()]
    if len(valid_bams) != len(bam_paths):
        logging.warning(f"Found {len(bam_paths) - len(valid_bams)} missing BAM files.")

    if not valid_bams:
        logging.error("No valid BAM files found to process. Exiting.")
        return []

    logging.info(
        f"Found {len(valid_bams)} BAM files. Processing with {num_workers} parallel workers."
    )

    results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(
                get_cDNA_fragment_stats,
                bam,
                output_path,
                num_samples,
                min_frag_len,
                max_frag_len,
                burn_in_fraction,
            ): bam
            for bam in valid_bams
        }

        for future in as_completed(futures):
            bam_path = futures[future]
            out_path, success, error = future.result()
            if success:
                logging.info(f"Successfully processed: {bam_path.name}")

    # After all jobs are done, run the summary script
    logging.info("\n" + "=" * 80)
    logging.info("All samples processed. Generating summary report...")
    # Use your awk one-liner, but modified to parse JSON with a tool like `jq`
    summary_cmd = (
        """
    jq -s '
      def avg(stream): stream as $s | reduce $s as $x (0; . + $x) / ($s|length);
      .[] | select(.mean != null) |
      {sample: .sample_name, mean: .mean, std_dev: .std_dev}
    ' """
        + str(output_path)
        + """/*_stats.json | \
    (echo "Sample\tMean Frag Len\tStd Dev"; column -t -s $'\t')
    """
    )
    # Note: This summary part requires `jq` to be installed. A pure awk version is also possible.
    # For simplicity, we can also just print a message telling the user where to find the files.
    logging.info(f"Individual JSON statistics files are located in: {output_path}")
    logging.info("=" * 80)


def main():
    import fileinput  # Import here as it's part of the main logic now

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    parser = argparse.ArgumentParser(
        description="DEPRECATED (removed in 0.4.0): majec_run_pipeline measures "
        "fragment lengths during its BAM scan; use --mean_fragment_length for "
        "single-end data. Calculates cDNA fragment length stats from BAM files by "
        "sampling intra-exonic reads."
    )
    parser.add_argument(
        "bam_list",
        nargs="?",
        default=None,
        help="A text file with BAM paths, one per line (reads from stdin if omitted).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        required=True,
        help="Output directory for the generated JSON stats files.",
    )
    parser.add_argument(
        "-n",
        "--num-pairs",
        type=int,
        default=1000000,
        help="Number of intra-exonic read pairs to sample (default: 1,000,000).",
    )
    parser.add_argument(
        "-t",
        "--threads",
        type=int,
        default=4,
        help="Number of BAM files to process in parallel (default: 4).",
    )
    parser.add_argument(
        "--min_frag_len",
        type=int,
        default=50,
        help="Minimum fragment length to consider (default: 50).",
    )
    parser.add_argument(
        "--max_frag_len",
        type=int,
        default=1000,
        help="Maximum fragment length to consider (default: 1000).",
    )
    parser.add_argument(
        "--burn_in_fraction",
        type=float,
        default=0.1,
        help="fraction of -n to skip at beginng (helps avoid positional effects on sorted BAMs)  (default: .1).",
    )

    args = parser.parse_args()
    logging.warning(DEPRECATION)
    process_bam_list(
        args.bam_list,
        args.output_dir,
        args.num_pairs,
        args.threads,
        args.min_frag_len,
        args.max_frag_len,
        args.burn_in_fraction,
    )
    logging.info("Processing complete.")


if __name__ == "__main__":
    main()
