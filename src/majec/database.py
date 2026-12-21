#!/usr/bin/env python


import os
import sqlite3
import numpy as np
import pandas as pd
import pickle
import gzip
import sys
import polars as pl
import subprocess
import tempfile
import argparse
import json
from textwrap import dedent

from majec.utils.pipeline_utils import correct_transcript_lengths
from majec.sample_qc import (
    TE_CTX_NAMES,
    classify_te_genomic_context,
    cohort_qc_warnings,
)

# --- SCHEMA DEFINITIONS (Constants) ---
# Type overrides for columns that need explicit typing. Columns not listed
# here will be inferred by Polars from the file data. The first (unnamed index)
# column is read as the header and renamed to 'transcript_id_str' after loading.

PRIORS_TYPE_OVERRIDES = {
    "initial_count": pl.Float64,
    "junction_boost": pl.Float64,
    "raw_junction_evidence": pl.Float64,
    "junction_weight": pl.Float64,
    "post_junction_count": pl.Float64,
    "tsl": pl.Utf8,
    "tsl_penalty": pl.Float64,
    "n_expected_junctions": pl.Int64,
    "n_observed_junctions": pl.Int64,
    "junction_observation_rate": pl.Float64,
    "completeness_penalty": pl.Float64,
    "completeness_model": pl.Utf8,
    "worst_junction_position": pl.Int64,
    "z_score": pl.Float64,
    "n_worst_junctions": pl.Int64,
    "worst_junction_positions": pl.Utf8,
    "worst_junction_counts": pl.Utf8,
    "worst_junction_z_scores": pl.Utf8,
    "recovery_point": pl.Float64,
    "worst_expected_vs_actual": pl.Utf8,
    "median_coverage": pl.Float64,
    "n_competing_junctions": pl.Int64,
    "post_completeness_count": pl.Float64,
    "original_subset_penalty": pl.Float64,
    "subset_z_score": pl.Float64,
    "adjusted_subset_penalty": pl.Float64,
    "penalty_combination_strategy": pl.Utf8,
    "final_count": pl.Float64,
    "total_penalty": pl.Float64,
    "subset_penalty": pl.Float64,
    "total_prior_adjustment": pl.Float64,
    "penalty_types": pl.Utf8,
}

COUNTS_WITH_CONFIDENCE_TYPE_OVERRIDES = {
    "count": pl.Float64,
    "entropy": pl.Float64,
    "confidence_score": pl.Float64,
    "n_sources": pl.Int64,
    "unique_fraction": pl.Float64,
    "normalized_entropy": pl.Float64,
    "total_count": pl.Float64,
    "shared_read_fraction": pl.Float64,
    "unique_multimapper_fraction": pl.Float64,
    "ambiguous_fraction_distinguishability": pl.Float64,
    "n_unique_competitors": pl.Float64,
    "min_distinguishability": pl.Float64,
    "n_competitive_classes": pl.Float64,
    "hardest_competitor": pl.Utf8,
    "competition_type": pl.Utf8,
    "hardest_competitor_gene": pl.Utf8,
    "dominant_reads": pl.Float64,
    "hardest_competitor_weight_frac": pl.Float64,
    "ambiguous_fraction_abs_inter_dist": pl.Float64,
    "intra_gene_competition_frac": pl.Float64,
    "inter_gene_competition_frac": pl.Float64,
    "junction_evidence_fraction": pl.Float64,
    "junction_confidence_category": pl.Utf8,
    "discord_score": pl.Float64,
    "overall_confidence": pl.Utf8,
    "dominant_fraction": pl.Float64,
    "strong_evidence_fraction": pl.Float64,
    "distinguishability_score": pl.Float64,
    "abs_inter_dist": pl.Float64,
}


FINAL_COUNTS_SCHEMA = [
    {"name": "sample_id_int", "dtype": "INTEGER"},
    {"name": "transcript_id_int", "dtype": "INTEGER"},
    {"name": "count", "dtype": "REAL"},
    {"name": "tpm", "dtype": "REAL"},
]

AGGREGATED_COUNTS_SCHEMA = [
    {"name": "sample_id_int", "dtype": "INTEGER"},
    {"name": "group_id", "dtype": "TEXT"},
    {"name": "count", "dtype": "REAL"},
    {"name": "tpm", "dtype": "REAL"},
]

DISTINGUISHABILITY_SCHEMA = [
    {"name": "sample_id_int", "dtype": "INTEGER"},
    {"name": "transcript_id_int", "dtype": "INTEGER"},
    {"name": "distinguishability_score", "dtype": "REAL"},
    {"name": "min_distinguishability", "dtype": "REAL"},
    {"name": "n_competitive_classes", "dtype": "INTEGER"},
    {"name": "n_unique_competitors", "dtype": "INTEGER"},
    {"name": "hardest_competitor_int", "dtype": "INTEGER"},
    {"name": "hardest_competitor_gene", "dtype": "TEXT"},
    {"name": "competition_type", "dtype": "TEXT"},
    {"name": "my_gene", "dtype": "TEXT"},
    {"name": "transcript_type", "dtype": "TEXT"},
    {"name": "count", "dtype": "REAL"},
]

GROUP_CONFIDENCE_SCHEMA = [
    {"name": "sample_id_int", "dtype": "INTEGER"},
    {"name": "group_id", "dtype": "TEXT"},
    {"name": "aggregated_count", "dtype": "REAL"},
    {"name": "n_expressed_transcripts", "dtype": "INTEGER"},
    {"name": "n_total_transcripts", "dtype": "INTEGER"},
    {"name": "weighted_confidence", "dtype": "REAL"},
    {"name": "weighted_unique_fraction", "dtype": "REAL"},
    {"name": "weighted_dominant_reads_fraction", "dtype": "REAL"},
    {"name": "weighted_shared_fraction", "dtype": "REAL"},
    {"name": "ambiguous_fraction_group_distinguishability", "dtype": "REAL"},
    {"name": "holistic_group_distinguishability", "dtype": "REAL"},
    {"name": "holistic_group_external_distinguishability", "dtype": "REAL"},
    {"name": "ambiguous_fraction_external_distinguishability", "dtype": "REAL"},
    {"name": "high_conf_fraction", "dtype": "REAL"},
    {"name": "gini_coefficient", "dtype": "REAL"},
    {"name": "effective_copies", "dtype": "REAL"},
    {"name": "dominant_transcript", "dtype": "TEXT"},
    {"name": "strong_evidence_fraction", "dtype": "REAL"},
    {"name": "dominant_fraction", "dtype": "REAL"},
    {"name": "has_junction_validation", "dtype": "INTEGER"},
    {"name": "group_type", "dtype": "TEXT"},
    {"name": "intra_group_competition", "dtype": "REAL"},
    {"name": "inter_group_competition", "dtype": "REAL"},
    {"name": "main_external_competitor", "dtype": "TEXT"},
    {"name": "is_dominated", "dtype": "INTEGER"},
]


# --- DATABASE FUNCTIONS ---


def connect_db(db_path, force=False):
    """Connects to the SQLite database, handling overwriting."""
    if os.path.exists(db_path) and not force:
        print(
            f"WARNNING: Database '{db_path}' already exists. Use --force to overwrite.",
            file=sys.stderr,
        )
        # sys.exit(1)
    elif os.path.exists(db_path) and force:
        print(f"WARNING: Overwriting existing database '{db_path}'.")
        os.remove(db_path)

    con = sqlite3.connect(db_path)
    cur = con.cursor()

    print("Setting PRAGMA for faster bulk loading...")
    cur.execute("PRAGMA synchronous = OFF")
    cur.execute("PRAGMA journal_mode = MEMORY")
    cur.execute("PRAGMA cache_size = 100000")  # Increased cache size
    return con, cur


def create_schema(cur):
    """Creates all tables and schemas in the database."""
    print("Creating database schema...")

    # --- Main Data Tables ---
    def create_table_from_schema(table_name, schema):
        columns_sql = [f"{col['name']} {col['dtype']}" for col in schema]
        create_sql = (
            f"CREATE TABLE IF NOT EXISTS {table_name} ({', '.join(columns_sql)})"
        )
        cur.execute(create_sql)

    create_table_from_schema("group_confidence", GROUP_CONFIDENCE_SCHEMA)

    # --- Metadata and Junction Tables ---
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sample_metadata (
            sample_id_int INTEGER PRIMARY KEY, sample_id TEXT UNIQUE,
            cell_line TEXT, genotype TEXT, compound TEXT, rep TEXT, sID TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS transcript_junction_summary (
            sample_id_int INTEGER, transcript_id_int INTEGER, total_junction_reads REAL,
            unique_junction_reads REAL, shared_junction_reads REAL,
            n_unique_junctions INTEGER, n_shared_junctions INTEGER
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS junction_counts (
            sample_id_int INTEGER,
            junction_id INTEGER,
            read_count REAL,
            PRIMARY KEY (sample_id_int, junction_id) -- New, simpler key
        )
    """)

    # --- Annotation Mapping Tables (for a self-contained DB) ---
    cur.execute("""
        CREATE TABLE IF NOT EXISTS transcript_id_map (
            transcript_id_int INTEGER PRIMARY KEY, transcript_id_str TEXT UNIQUE
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS junction_id_map (
            junction_id_int INTEGER PRIMARY KEY, junction_id_str TEXT UNIQUE
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS transcript_annotations (
            transcript_id_int INTEGER PRIMARY KEY,
            transcript_id_str TEXT UNIQUE,
            gene_id TEXT,
            chr TEXT,
            strand TEXT,
            start INTEGER,
            end INTEGER,
            transcript_length INTEGER,
            n_exons INTEGER,
            feature_type TEXT,
            tsl TEXT,
            is_subset INTEGER,
            n_supersets INTEGER
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS subset_supersets (
            subset_transcript_id_int INTEGER,
            superset_transcript_id_int INTEGER,
            FOREIGN KEY(subset_transcript_id_int) REFERENCES transcript_annotations(transcript_id_int),
            FOREIGN KEY(superset_transcript_id_int) REFERENCES transcript_annotations(transcript_id_int)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS transcript_junctions (
            transcript_id_int INTEGER,
            junction_id_int INTEGER,
            junction_order INTEGER,
            PRIMARY KEY (transcript_id_int, junction_id_int)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS junction_annotations (
            junction_id_int INTEGER PRIMARY KEY,
            junction_id_str TEXT UNIQUE,
            n_transcripts_sharing INTEGER,
            is_unique INTEGER
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS final_counts_tpm (
            sample_id_int INTEGER,
            transcript_id_int INTEGER,
            count REAL,
            tpm REAL,
            PRIMARY KEY (sample_id_int, transcript_id_int)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS aggregated_counts_tpm (
            sample_id_int INTEGER,
            group_id TEXT,
            count REAL,
            tpm REAL,
            PRIMARY KEY (sample_id_int, group_id)
        )
    """)

    print("Schema creation complete.")


def extract_manifest_metadata(con, cur, sample_names_from_manifest):
    """
    falls back to using the sample names directly from the run manifest.
    """
    print(
        "creating minimal sample metadata from manifest. no downstream statistics will be enabled ..."
    )
    df = pd.DataFrame({"sample_id": sample_names_from_manifest})

    # Add integer IDs and insert into the DB
    df["sample_id_int"] = df.index
    for col in ["cell_line", "genotype", "compound", "rep", "sID"]:
        if col not in df.columns:
            df[col] = None  # Add placeholder columns if they don't exist

    # Useing 'replace' to ensure the table is clean before inserting
    df.to_sql("sample_metadata", con, if_exists="replace", index=False)
    con.commit()

    sample_string_to_int = dict(zip(df["sample_id"], df["sample_id_int"]))
    print(f"  Ingested metadata for {len(sample_string_to_int)} samples.")
    return sample_string_to_int


def merge_manifests(manifest_paths):
    """
    Merge multiple manifests from chunked runs, validating compatibility.
    Returns a unified manifest structure with lists for summary files.
    """
    print(f"Merging {len(manifest_paths)} manifest files...")

    merged = {
        "annotation_file": None,
        "samples": [],
        "cache_files": {},
        "per_sample_files": {},
        "summary_files": {
            "transcript_counts": [],
            "transcript_tpm": [],
            "aggregated_counts": [],
            "aggregated_tpm": [],
            "junction_counts": [],
            "group_confidence": [],
            "sample_qc": [],
        },
        "runs": [],  # one record per manifest, for the run_info table
        "source_manifests": manifest_paths,  # Track provenance
    }

    for idx, manifest_path in enumerate(manifest_paths):
        print(f"  Processing manifest {idx+1}/{len(manifest_paths)}: {manifest_path}")

        if not os.path.exists(manifest_path):
            print(f"ERROR: Manifest file not found: {manifest_path}", file=sys.stderr)
            sys.exit(1)

        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        # Validate annotation consistency
        if merged["annotation_file"] is None:
            merged["annotation_file"] = manifest["annotation_file"]
            print(f"    Using annotation: {merged['annotation_file']}")
        elif merged["annotation_file"] != manifest["annotation_file"]:
            print(f"ERROR: Annotation file mismatch!", file=sys.stderr)
            print(f"  Expected: {merged['annotation_file']}", file=sys.stderr)
            print(f"  Found:    {manifest['annotation_file']}", file=sys.stderr)
            sys.exit(1)

        # Samples: the explicit list (0.3.0+), else whatever older manifests name
        samples = manifest.get("samples") or sorted(
            set(manifest.get("cache_files", {}))
            | set(manifest.get("per_sample_files", {}))
        )
        overlap = set(merged["samples"]) & set(samples)
        if overlap:
            print(
                f"ERROR: Samples appear in more than one manifest: {sorted(overlap)}",
                file=sys.stderr,
            )
            sys.exit(1)
        merged["samples"].extend(samples)
        merged["runs"].append(
            {"manifest": manifest_path, "samples": samples, **manifest}
        )

        # Merge the dictionaries
        merged["cache_files"].update(manifest.get("cache_files", {}))
        merged["per_sample_files"].update(manifest.get("per_sample_files", {}))

        # Collect summary files
        for key in merged["summary_files"]:
            if key in manifest.get("summary_files", {}):
                file_path = manifest["summary_files"][key]
                if os.path.exists(file_path):
                    merged["summary_files"][key].append(file_path)
                else:
                    print(f"    WARNING: Summary file not found: {file_path}")

        print(f"    Added {len(samples)} samples from this manifest")

    # Validate we have at least some data
    total_samples = len(merged["samples"])
    if total_samples == 0:
        print("ERROR: No samples found across all manifests!", file=sys.stderr)
        sys.exit(1)

    print(
        f"Merge complete: {total_samples} total samples from {len(manifest_paths)} manifests"
    )
    return merged


def parse_and_ingest_metadata(db_path, metadata_file, sample_names_from_manifest):
    """
    Parses the special two-header metadata file, validates it, and ingests
    it into the MAJEC database with an "all text" approach.
    """
    print(f"--- Ingesting metadata from: {metadata_file} ---")

    # --- Step 1: Read the special header lines to get the variable types ---
    experimental_vars = []
    id_vars = []
    try:
        with open(metadata_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("#experimental_variables:"):
                    experimental_vars = [
                        v.strip() for v in line.split(":", 1)[1].split(",")
                    ]
                elif line.startswith("#id_variables:"):
                    id_vars = [v.strip() for v in line.split(":", 1)[1].split(",")]
                # Stop reading after we've found our headers or hit the data
                if not line.startswith("#"):
                    break
    except FileNotFoundError:
        print(f"ERROR: Metadata file not found at '{metadata_file}'", file=sys.stderr)
        return False

    if not experimental_vars:
        print(
            "WARNING: No '#experimental_variables:' line found in metadata file. Cannot perform statistical comparisons.",
            file=sys.stderr,
        )
        # We can still proceed, but the user should be warned.

    # --- Step 2: Read the main data table using pandas ---
    try:
        # Use comment='#' to automatically ignore the special headers and any other comments.
        # Use dtype=str to ingest everything as text for robustness.
        df_meta = pd.read_csv(metadata_file, sep="\t", comment="#", dtype=str)
    except Exception as e:
        print(
            f"ERROR: Failed to parse the data table in '{metadata_file}': {e}",
            file=sys.stderr,
        )
        return False

    # --- Step 3: Validate the parsed data ---

    samples_in_manifest = set(sample_names_from_manifest)
    samples_in_metadata = set(df_meta["sample_id"])

    # Sample check 1: Are there samples in the manifest that are MISSING from the metadata?
    missing_from_metadata = samples_in_manifest - samples_in_metadata
    if missing_from_metadata:
        print(
            "\nFATAL ERROR: The following samples were found in the MAJEC run but are MISSING from your metadata file:",
            file=sys.stderr,
        )
        for sample in sorted(list(missing_from_metadata)):
            print(f"  - {sample}", file=sys.stderr)
        sys.exit(1)

    # Sample check 2: Are there extra samples in the metadata that were NOT in the run?
    extra_in_metadata = samples_in_metadata - samples_in_manifest
    if extra_in_metadata:
        print(
            "\n  WARNING: The following samples are in your metadata file but were NOT found in the MAJEC run manifest. They will be ignored:"
        )
        for sample in sorted(list(extra_in_metadata)):
            print(f"    - {sample}")

        # Filter the DataFrame to only include samples that are actually in the run
        df_meta = df_meta[df_meta["sample_id"].isin(samples_in_manifest)]

    print(
        "  -> Validation successful: All run samples are present in the metadata file."
    )

    print(f"  -> Found {len(df_meta)} samples and {len(df_meta.columns)} columns.")

    # Check that the first column has the correct name
    if df_meta.columns[0] != "sample_id":
        print(
            f"ERROR: The first column in the metadata file must be named 'sample_id'. Found '{df_meta.columns[0]}' instead.",
            file=sys.stderr,
        )
        return False

    # Check that all declared variables actually exist as columns
    all_declared_vars = set(experimental_vars + id_vars)
    all_data_columns = set(
        df_meta.columns
    )  # sample_id may itself be declared as an id variable
    if not all_declared_vars.issubset(all_data_columns):
        missing_cols = all_declared_vars - all_data_columns
        print(
            f"ERROR: The following variables were declared in the header but are missing as columns in the data: {missing_cols}",
            file=sys.stderr,
        )
        return False

    # --- Step 4: Ingest into the database ---
    con = sqlite3.connect(db_path)
    cur = con.cursor()

    try:
        # Write the main metadata table
        df_meta["sample_id_int"] = df_meta.index  # Add the integer ID
        df_meta.to_sql("sample_metadata", con, if_exists="replace", index=False)

        # Create and write the new metadata_schema table
        schema_records = []
        for var in experimental_vars:
            schema_records.append({"field_name": var, "field_type": "experimental"})
        for var in id_vars:
            schema_records.append({"field_name": var, "field_type": "id"})

        if schema_records:
            df_schema = pd.DataFrame(schema_records)
            df_schema.to_sql("metadata_schema", con, if_exists="replace", index=False)

        con.commit()
        print("  -> Successfully ingested metadata and schema into the database.")

    except Exception as e:
        print(f"ERROR: Failed to write metadata to the database: {e}", file=sys.stderr)
        con.rollback()
        return False
    finally:
        con.close()
    sample_string_to_int = dict(zip(df_meta["sample_id"], df_meta["sample_id_int"]))
    return sample_string_to_int


def te_context_codes_for(anno_data):
    """Genomic-context code of every feature (sample_qc.TE_CTX_*), or None for an
    annotation without TE loci. Annotations built by this version store the codes;
    older ones are classified here (seconds on GENCODE + RepeatMasker), the same
    call majec_run_pipeline makes for its sample QC."""
    n_total = len(anno_data["int_to_string"])
    codes = anno_data.get("te_context_codes")
    if codes is not None and len(codes) == n_total:
        return codes
    tx_info = anno_data.get("transcript_info") or {}
    if not any(inf.get("feature_type") == "te" for inf in tx_info.values()):
        return None
    print("  Classifying TE loci by genomic context...")
    return classify_te_genomic_context(
        tx_info, n_total, exon_index=anno_data.get("exon_index")
    )


def ingest_annotation_data(con, cur, anno_data, te_context_codes=None):
    """Ingests all annotation context into dedicated tables."""
    print("--- Ingesting annotation context data ---")

    # Check if annotation data already loaded
    cur.execute("SELECT COUNT(*) FROM transcript_annotations")
    if cur.fetchone()[0] > 0:
        print("  Annotation data already exists. Skipping.")
        return

    # 1. Ingest Transcript Annotations (streamed without copying millions of dicts)
    print("  Processing transcript_info...")
    tx_info = anno_data.get("transcript_info") or {}
    if tx_info:
        i2s = anno_data["int_to_string"]
        sub_rel = anno_data.get("subset_relationships") or {}
        info_keys = []
        seen_keys = set()
        sample_vals = {}
        first_keys = None
        for inf in tx_info.values():
            if first_keys is None:
                first_keys = inf.keys()
                for k, v in inf.items():
                    seen_keys.add(k)
                    info_keys.append(k)
                    if v is not None:
                        sample_vals[k] = v
            else:
                if inf.keys() != first_keys:
                    for k in inf:
                        if k not in seen_keys:
                            seen_keys.add(k)
                            info_keys.append(k)
                if len(sample_vals) < len(info_keys):
                    for k in info_keys:
                        if k not in sample_vals and inf.get(k) is not None:
                            sample_vals[k] = inf[k]

        def _sql_col_type(v):
            if isinstance(v, (bool, int, np.integer)):
                return "INTEGER"
            if isinstance(v, (float, np.floating)):
                return "REAL"
            return "TEXT"

        col_defs = [f'"{k}" {_sql_col_type(sample_vals.get(k))}' for k in info_keys] + [
            '"transcript_id_int" INTEGER',
            '"transcript_id_str" TEXT',
            '"is_subset" INTEGER',
            '"n_supersets" INTEGER',
            '"genomic_context" TEXT',
        ]
        cur.execute("DROP TABLE IF EXISTS transcript_annotations")
        cur.execute(f"CREATE TABLE transcript_annotations ({', '.join(col_defs)})")
        placeholders = ", ".join(["?"] * (len(info_keys) + 5))
        codes = te_context_codes
        n_codes = len(codes) if codes is not None else 0

        def _context(tid_int, inf):
            # TE loci only; code 0 is "gene"
            if inf.get("feature_type") != "te" or not (0 <= tid_int < n_codes):
                return None
            return TE_CTX_NAMES.get(int(codes[tid_int])) if codes[tid_int] else None

        cur.executemany(
            f"INSERT INTO transcript_annotations VALUES ({placeholders})",
            (
                (
                    *(inf.get(k) for k in info_keys),
                    tid_int,
                    i2s[tid_int],
                    1 if tid_int in sub_rel else 0,
                    (
                        len(sub_rel[tid_int].get("supersets", ()))
                        if tid_int in sub_rel
                        else 0
                    ),
                    _context(tid_int, inf),
                )
                for tid_int, inf in tx_info.items()
            ),
        )

    # 2. Ingest Subset-Superset Relationships
    print("  Processing subset_relationships...")
    subset_links = []
    for subset_id, info in anno_data["subset_relationships"].items():
        for superset_id in info.get("supersets", []):
            subset_links.append((subset_id, superset_id))

    if subset_links:
        cur.executemany("INSERT INTO subset_supersets VALUES (?, ?)", subset_links)

    # 3. Ingest Transcript-Junction Mappings
    print("  Processing transcript_junction_order...")
    transcript_junction_links = []
    for tid_int, junction_list in anno_data["transcript_junction_order"].items():
        for i, jid_int in enumerate(junction_list):
            transcript_junction_links.append((tid_int, jid_int, i))

    if transcript_junction_links:
        cur.executemany(
            "INSERT INTO transcript_junctions VALUES (?, ?, ?)",
            transcript_junction_links,
        )

    # 4. Ingest Junction Annotations
    print("  Processing junction_map...")
    junction_records = []
    for jid_int, info in anno_data["junction_map"].items():
        junction_records.append(
            {
                "junction_id_int": jid_int,
                "junction_id_str": anno_data["junction_int_to_string"][jid_int],
                "n_transcripts_sharing": info.get("n_transcripts", 0),
                "is_unique": 1 if info.get("is_unique", False) else 0,
            }
        )

    if junction_records:
        df_junctions = pd.DataFrame(junction_records)
        df_junctions.to_sql(
            "junction_annotations", con, if_exists="replace", index=False
        )

    # 5. Ingest Transcript ID Map (String <-> Int, streamed without list/DataFrame copy)
    string_to_int_map = anno_data.get("string_to_int")
    if string_to_int_map:
        cur.execute("DROP TABLE IF EXISTS transcript_id_map")
        cur.execute(
            "CREATE TABLE transcript_id_map (transcript_id_str TEXT, transcript_id_int INTEGER)"
        )
        cur.executemany(
            "INSERT INTO transcript_id_map VALUES (?, ?)",
            string_to_int_map.items(),
        )

    # 6. Junction Mappings
    junction_string_to_int_map = anno_data.get("junction_string_to_int")
    if junction_string_to_int_map:
        df_junction_map = pd.DataFrame(
            list(junction_string_to_int_map.items()),
            columns=["junction_id_str", "junction_id_int"],
        )
        df_junction_map.to_sql("junction_id_map", con, if_exists="replace", index=False)

    con.commit()
    print("Annotation context ingestion complete.")


def ingest_matrix_data_from_multiple_files(
    con,
    cur,
    table_name,
    counts_files,
    tpm_files,
    sample_map,
    transcript_map,
    db_path,
    is_aggregated=False,
    transcript_lookup=None,
):
    """
    Process multiple matrix file pairs sequentially.
    Each file pair adds additional columns (samples) to the database.
    """
    if not counts_files:
        print(f"  INFO: No matrix files for '{table_name}'. Skipping.")
        return
    counts_only = not tpm_files
    if counts_only:
        print(
            f"  INFO: No TPM files for '{table_name}'; loading counts only (tpm left NULL). "
            "Run majec_run_pipeline with --output_tpm to include TPM."
        )
        tpm_files = [None] * len(counts_files)

    # Check for exisiting data
    cur.execute(f"SELECT COUNT(*) FROM {table_name}")
    if cur.fetchone()[0] > 0:
        print(f"  Table '{table_name}' already contains data. Skipping ingestion.")
        return

    if len(counts_files) != len(tpm_files):
        print(
            f"ERROR: Mismatch in number of counts ({len(counts_files)}) and TPM ({len(tpm_files)}) files",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"--- Ingesting {len(counts_files)} matrix file pairs for table: {table_name} ---"
    )

    if not is_aggregated and transcript_lookup is None:
        transcript_lookup = pl.DataFrame(
            {
                "transcript_id_str": list(transcript_map.keys()),
                "transcript_id_int": list(transcript_map.values()),
            }
        )

    for idx, (counts_file, tpm_file) in enumerate(zip(counts_files, tpm_files)):
        print(f"  Processing matrix pair {idx+1}/{len(counts_files)}:")
        print(f"    Counts: {os.path.basename(counts_file)}")
        print(f"    TPM:    {os.path.basename(tpm_file) if tpm_file else '(none)'}")

        ingest_matrix_data_by_column_batches(
            cur,
            table_name,
            counts_file,
            tpm_file,
            sample_map,
            db_path,
            is_aggregated,
            skip_if_exists=False,
            transcript_lookup=transcript_lookup,
        )
    if counts_only:
        # sqlite3's CSV import stores an empty field as '' rather than NULL
        cur.execute(f"UPDATE {table_name} SET tpm = NULL WHERE tpm = ''")
        con.commit()


def ingest_matrix_data_by_column_batches(
    cur,
    table_name,
    counts_file,
    tpm_file,
    sample_map,
    db_path,
    is_aggregated=False,
    skip_if_exists=True,
    transcript_lookup=None,
):
    """
    Robustly ingests wide matrices by independently parsing headers for counts and TPM files,
    validating sample consistency, and standardizing column names before processing.
    """
    print(f"--- Ingesting matrix data for table: {table_name} ---")

    if skip_if_exists:
        cur.execute(f"SELECT COUNT(*) FROM {table_name}")
        if cur.fetchone()[0] > 0:
            print(f"  Table '{table_name}' already contains data. Skipping ingestion.")
            return

    # Get headers from both files
    counts_header = pl.read_csv(counts_file, separator="\t", n_rows=0).columns
    counts_id_col = counts_header[0]
    sample_columns_counts = counts_header[1:]

    # tpm_file is None for a counts-only run (no --output_tpm)
    if tpm_file is not None:
        tpm_header = pl.read_csv(tpm_file, separator="\t", n_rows=0).columns
        tpm_id_col = tpm_header[0]
        sample_columns_tpm = tpm_header[1:]
        # CRITICAL VALIDATION: Ensure the sample columns are identical.
        if set(sample_columns_counts) != set(sample_columns_tpm):
            print(
                "FATAL ERROR: Sample columns in counts and TPM files do not match.",
                file=sys.stderr,
            )
            sys.exit(1)

    # Use the counts samples as the authority for order
    sample_columns = sample_columns_counts

    column_batch_size = 12

    for i in range(0, len(sample_columns), column_batch_size):
        batch_samples = sample_columns[i : i + column_batch_size]
        print(
            f"  Processing samples {i+1} to {min(i+column_batch_size, len(sample_columns))} of {len(sample_columns)}..."
        )

        # Read with correct column names for each file
        counts_cols_to_read = [counts_id_col] + batch_samples
        df_counts_batch = pl.read_csv(
            counts_file, separator="\t", columns=counts_cols_to_read
        )
        df_tpm_batch = (
            pl.read_csv(tpm_file, separator="\t", columns=[tpm_id_col] + batch_samples)
            if tpm_file is not None
            else None
        )

        if is_aggregated:
            df_counts_batch = df_counts_batch.select(
                [
                    pl.col(df_counts_batch.columns[0]).alias("group_id"),
                    *[pl.col(c) for c in df_counts_batch.columns[1:]],
                ]
            )
            if df_tpm_batch is not None:
                df_tpm_batch = df_tpm_batch.select(
                    [
                        pl.col(df_tpm_batch.columns[0]).alias("group_id"),
                        *[pl.col(c) for c in df_tpm_batch.columns[1:]],
                    ]
                )
            id_col = "group_id"
            columns_to_write = ["sample_id_int", "group_id", "count", "tpm"]
        else:
            df_counts_batch = df_counts_batch.rename(
                {df_counts_batch.columns[0]: "transcript_id_str"}
            )
            df_counts_batch = df_counts_batch.join(
                transcript_lookup, on="transcript_id_str", how="left"
            ).drop("transcript_id_str")

            if df_tpm_batch is not None:
                df_tpm_batch = df_tpm_batch.rename(
                    {df_tpm_batch.columns[0]: "transcript_id_str"}
                )
                df_tpm_batch = df_tpm_batch.join(
                    transcript_lookup, on="transcript_id_str", how="left"
                ).drop("transcript_id_str")

            id_col = "transcript_id_int"
            columns_to_write = ["sample_id_int", "transcript_id_int", "count", "tpm"]

        # Ensure numeric columns are properly typed
        for col in batch_samples:
            df_counts_batch = df_counts_batch.with_columns(
                pl.col(col).cast(pl.Float64, strict=False)
            )
            if df_tpm_batch is not None:
                df_tpm_batch = df_tpm_batch.with_columns(
                    pl.col(col).cast(pl.Float64, strict=False)
                )

        # Both dataframes now use id_col ('group_id' or 'transcript_id_int')
        df_counts_long = df_counts_batch.unpivot(
            index=[id_col], variable_name="sample_id", value_name="count"
        )
        if df_tpm_batch is not None:
            df_tpm_long = df_tpm_batch.unpivot(
                index=[id_col], variable_name="sample_id", value_name="tpm"
            )
            df_long = df_counts_long.join(df_tpm_long, on=["sample_id", id_col])
        else:
            df_tpm_long = None
            df_long = df_counts_long.with_columns(
                pl.lit(None, dtype=pl.Float64).alias("tpm")
            )
        df_long = df_long.with_columns(
            [
                pl.col("count").cast(pl.Float64, strict=False),
                pl.col("tpm").cast(pl.Float64, strict=False),
            ]
        )

        df_long = df_long.filter((pl.col("count") > 0) | (pl.col("tpm") > 0))

        if df_long.is_empty():
            print("    No expressed features in this batch. Skipping.")
            continue

        df_long = df_long.with_columns(
            pl.col("sample_id").replace(sample_map).alias("sample_id_int")
        )

        _import_csv_into_sqlite(db_path, table_name, df_long, columns_to_write)

        del df_counts_batch, df_tpm_batch, df_counts_long, df_tpm_long, df_long


def ingest_per_sample_data(
    con,
    cur,
    db_path,
    table_name,
    per_sample_map,
    file_key,
    type_overrides,
    sample_map,
    transcript_map,
    transcript_lookup=None,
):
    """
    High-performance ingestion function. Reads files using their headers and
    applies type overrides for columns that need explicit typing. Extra or
    missing columns are handled gracefully.
    """
    print(f"--- Ingesting data for table: {table_name} ---")

    # --- Step 1: Check if table already has data ---
    table_created = False
    try:
        cur.execute(f"SELECT COUNT(*) FROM {table_name}")
        if cur.fetchone()[0] > 0:
            print(f"  Table '{table_name}' already contains data. Skipping ingestion.")
            return
    except sqlite3.OperationalError:
        table_created = False

    # --- Step 2: Loop through all files and ingest them ---
    if transcript_lookup is None:
        transcript_lookup = pl.DataFrame(
            {
                "transcript_id_str": list(transcript_map.keys()),
                "transcript_id_int": list(transcript_map.values()),
            }
        )

    sql_dtype_map = {
        pl.Int64: "INTEGER",
        pl.Int32: "INTEGER",
        pl.Int16: "INTEGER",
        pl.Int8: "INTEGER",
        pl.UInt64: "INTEGER",
        pl.UInt32: "INTEGER",
        pl.UInt16: "INTEGER",
        pl.UInt8: "INTEGER",
        pl.Float64: "REAL",
        pl.Float32: "REAL",
        pl.Boolean: "INTEGER",
        pl.Utf8: "TEXT",
    }

    with con:
        for file_idx, (sample_name, paths_dict) in enumerate(per_sample_map.items()):
            file_path = paths_dict.get(file_key)
            if not file_path or not os.path.exists(file_path):
                continue
            print(
                f"  Processing file {file_idx + 1}/{len(per_sample_map)}: {os.path.basename(file_path)}..."
            )

            # Build schema overrides for columns present in this file
            file_overrides = {}
            for col_name, dtype in type_overrides.items():
                file_overrides[col_name] = dtype

            df_sample = pl.read_csv(
                file_path,
                separator="\t",
                has_header=True,
                infer_schema_length=1000,
                schema_overrides=file_overrides,
                # not "inf": subset_z_score is +/-inf by design (no reads expected
                # from the supersets); only entropy's inf is a placeholder, below
                null_values=["", "NA", "None", "nan"],
            )

            if df_sample.is_empty():
                continue

            # entropy = inf is the pipeline's placeholder for a transcript with no
            # read sources (n_sources = 0): not computed, so NULL in the database
            if "entropy" in df_sample.columns:
                df_sample = df_sample.with_columns(
                    pl.when(pl.col("entropy").is_infinite())
                    .then(None)
                    .otherwise(pl.col("entropy"))
                    .alias("entropy")
                )

            # Rename the index column (first column, typically unnamed or empty string)
            first_col = df_sample.columns[0]
            if first_col != "transcript_id_str":
                df_sample = df_sample.rename({first_col: "transcript_id_str"})

            df_sample = df_sample.with_columns(
                [pl.lit(sample_map.get(sample_name)).alias("sample_id_int")]
            )

            df_sample = df_sample.join(
                transcript_lookup, on="transcript_id_str", how="left"
            )

            # Create table from first file's schema if it doesn't exist yet
            if not table_created:
                print(f"  -> Creating table '{table_name}' from file schema...")
                final_table_columns = [
                    "sample_id_int INTEGER",
                    "transcript_id_int INTEGER",
                ]
                for col_name in df_sample.columns:
                    if col_name in (
                        "transcript_id_str",
                        "sample_id_int",
                        "transcript_id_int",
                    ):
                        continue
                    polars_dtype = df_sample[col_name].dtype
                    sql_type = sql_dtype_map.get(polars_dtype, "TEXT")
                    final_table_columns.append(f'"{col_name}" {sql_type}')
                create_table_sql = (
                    f"CREATE TABLE {table_name} ({', '.join(final_table_columns)})"
                )
                cur.execute(create_table_sql)
                con.commit()
                table_created = True

            # Convert boolean columns to 0/1 for SQLite
            for col_name in df_sample.columns:
                if df_sample[col_name].dtype == pl.Boolean:
                    df_sample = df_sample.with_columns(pl.col(col_name).cast(pl.Int64))

            # Select the final columns for the database, dropping the string ID
            data_columns = [
                c
                for c in df_sample.columns
                if c not in ("transcript_id_str", "sample_id_int", "transcript_id_int")
            ]
            final_db_columns_for_select = [
                "sample_id_int",
                "transcript_id_int",
            ] + data_columns
            df_to_write = df_sample.select(final_db_columns_for_select)

            _import_csv_into_sqlite(
                db_path, table_name, df_to_write, final_db_columns_for_select
            )
            del df_sample, df_to_write

    print(f"  Ingestion for '{table_name}' complete.")

    con.commit()


def ingest_summary_files_multiple(
    con, db_path, table_name, file_list, schema, sample_map
):
    """
    Process multiple summary files sequentially using the same pattern as matrix files.
    """
    if not file_list:
        print(f"  INFO: No files for '{table_name}'. Skipping.")
        return

    print(f"--- Ingesting {len(file_list)} files for table: {table_name} ---")

    # Check if table already has data ONCE before processing any files
    cur = con.cursor()
    cur.execute(f"SELECT COUNT(*) FROM {table_name}")
    if cur.fetchone()[0] > 0:
        print(f"  Table '{table_name}' already contains data. Skipping all ingestion.")
        return

    for idx, file_path in enumerate(file_list):
        print(
            f"  Processing file {idx+1}/{len(file_list)}: {os.path.basename(file_path)}"
        )

        # Pass skip_if_exists=False so it doesn't check again
        ingest_summary_file(
            con,
            db_path,
            table_name,
            file_path,
            schema,
            sample_map,
            skip_if_exists=False,  # Don't check again for subsequent files
        )


def ingest_summary_file(
    con, db_path, table_name, file_path, schema, sample_map, skip_if_exists=True
):
    """
    Generic ingestion for a single, comprehensive summary file (like group_confidence).
    """
    print(f"--- Ingesting data for table: {table_name} ---")

    if not file_path or not os.path.exists(file_path):
        print(
            f"  INFO: File for '{table_name}' not found in manifest or at path. Skipping."
        )
        return

    cur = con.cursor()

    if skip_if_exists:
        cur.execute(f"SELECT COUNT(*) FROM {table_name}")
        if cur.fetchone()[0] > 0:
            print(f"  Table '{table_name}' already contains data. Skipping ingestion.")
            return

    print(f"  Processing file: {os.path.basename(file_path)}...")
    df = pl.read_csv(file_path, separator="\t", has_header=True)
    if df.is_empty():
        return

    df = df.with_columns(pl.col("sample").replace(sample_map).alias("sample_id_int"))

    column_names = [col["name"] for col in schema]
    _import_csv_into_sqlite(db_path, table_name, df, column_names)
    con.commit()


_STAGE_TABLE = "_majec_stage"


def _import_csv_into_sqlite(db_path, table_name, df, columns):
    """Bulk-load df[columns] into table_name with the sqlite3 CLI's .import, the
    fastest way in. The CSV goes to a private temporary file (tempfile: unique,
    owner-only, honours TMPDIR) that is removed even if the import fails.

    CSV has no NULL: .import alone stores a missing value as the text '', and
    polars writes booleans as 'true'/'false' and infinities as 'inf'/'-inf'.
    In a REAL or INTEGER column SQLite keeps all of these as TEXT, which AVG()
    then counts as 0 and comparisons sort above every number. So booleans are
    written as 0/1, and columns holding nulls or non-finite floats load through
    a staging table that turns '' (and NaN) into NULL and 'inf'/'-inf' into
    real infinities. Columns map to the table by position, as with .import."""
    df = df.select(columns)
    bools = [c for c, t in df.schema.items() if t == pl.Boolean]
    if bools:
        df = df.with_columns(pl.col(bools).cast(pl.Int8))
    select = []
    for i, (name, dtype) in enumerate(df.schema.items()):
        col = df.get_column(name)
        if dtype.is_float() and (col.null_count() or not col.is_finite().all()):
            select.append(
                f"CASE c{i} WHEN '' THEN NULL WHEN 'NaN' THEN NULL "
                f"WHEN 'inf' THEN 9e999 WHEN '-inf' THEN -9e999 ELSE c{i} END"
            )
        elif col.null_count():
            select.append(f"NULLIF(c{i}, '')")
        else:
            select.append(f"c{i}")
    staged = select != [f"c{i}" for i in range(len(select))]
    fd, temp_csv = tempfile.mkstemp(prefix=f"majec_{table_name}_", suffix=".csv")
    os.close(fd)
    try:
        df.write_csv(temp_csv, include_header=False)
        if staged:
            script = (
                "BEGIN;\n"
                f"DROP TABLE IF EXISTS {_STAGE_TABLE};\n"
                f"CREATE TABLE {_STAGE_TABLE} "
                f"({', '.join(f'c{i}' for i in range(len(select)))});\n"
                ".mode csv\n"
                f'.import "{temp_csv}" {_STAGE_TABLE}\n'
                f"INSERT INTO {table_name} "
                f"SELECT {', '.join(select)} FROM {_STAGE_TABLE};\n"
                f"DROP TABLE {_STAGE_TABLE};\n"
                "COMMIT;\n"
            )
        else:
            script = f'.mode csv\n.import "{temp_csv}" {table_name}\n'
        subprocess.run(
            # -bail: stop at the first error, so a failed batch rolls back
            ["sqlite3", "-bail", db_path],
            input=script,
            text=True,
            check=True,
            capture_output=True,
        )
    finally:
        os.remove(temp_csv)


def _junction_metrics_from_counts(counts_by_junction, junction_map):
    """Per-transcript junction summary from per-junction counts, in the structure
    the pipeline caches (and _ingest_junction_data_for_sample reads). Mirrors
    eqc_builder.build_junction_metrics_from_counts, keyed by junction integer."""
    metrics = {}
    for junction_id, count in counts_by_junction.items():
        if not count:
            continue
        info = junction_map.get(junction_id)
        if info is None:
            continue
        unique = info.get("n_transcripts", 1) == 1
        for transcript in info["transcripts"]:
            m = metrics.setdefault(
                transcript,
                {
                    "junction_read_count": 0.0,
                    "unique_junction_reads": 0.0,
                    "shared_junction_reads": 0.0,
                    "observed_junctions": {},
                    "n_unique_junctions": 0,
                    "n_shared_junctions": 0,
                },
            )
            m["junction_read_count"] += count
            m["unique_junction_reads" if unique else "shared_junction_reads"] += count
            m["n_unique_junctions" if unique else "n_shared_junctions"] += 1
            m["observed_junctions"][junction_id] = count
    return metrics


def ingest_junction_count_files(cur, paths, anno_data, sample_map):
    """Load {prefix}_junction_counts.tsv tables into junction_counts and
    transcript_junction_summary. Returns the samples covered."""
    covered = set()
    if not paths:
        return covered
    print("--- Ingesting junction counts ---")
    string_to_int = anno_data["junction_string_to_int"]
    junction_map = anno_data["junction_map"]
    for path in paths:
        df = pd.read_csv(path, sep="\t", index_col=0)
        ids = df.index.map(string_to_int)
        unknown = int(ids.isna().sum())
        if unknown:
            print(
                f"  WARNING: {unknown} junction(s) in {os.path.basename(path)} are not in "
                "the annotation; ignored."
            )
        df = df[ids.notna()]
        df.index = ids[ids.notna()].astype(int)
        for sample in df.columns:
            if sample not in sample_map:
                print(f"  WARNING: sample '{sample}' is not in the metadata; skipped.")
                continue
            col = df[sample]
            metrics = _junction_metrics_from_counts(
                col[col > 0].to_dict(), junction_map
            )
            _ingest_junction_data_for_sample(cur, sample_map[sample], metrics)
            covered.add(sample)
        print(
            f"  {os.path.basename(path)}: {df.shape[1]} samples, {len(df):,} junctions"
        )
    return covered


# Columns of the sample QC TSV that are counts (INTEGER, NULL where missing)
_SAMPLE_QC_INT_COLUMNS = (
    "strandedness",
    "n_primary_reads",
    "n_gene_assigned",
    "n_no_feature",
)
_SAMPLE_QC_TEXT_COLUMNS = ("mode", "top_rmsk_subfamily")
_NOTICE_COLUMNS = [
    "scope",
    "run_prefix",
    "cohort",
    "code",
    "message",
    "samples",
    "details_json",
]


def _notice_row(notice, scope, run_prefix, cohort):
    details = {
        k: v for k, v in notice.items() if k not in ("code", "message", "samples")
    }
    samples = notice.get("samples")
    return {
        "scope": scope,
        "run_prefix": run_prefix,
        "cohort": cohort,
        "code": notice.get("code"),
        "message": notice.get("message"),
        "samples": ",".join(map(str, samples)) if samples else None,
        "details_json": json.dumps(
            details, default=lambda o: o.item() if hasattr(o, "item") else str(o)
        ),
    }


def ingest_sample_qc(con, file_list, sample_map, runs):
    """sample_qc: one row per sample, from each run's {prefix}_sample_qc.tsv.
    sample_qc_notices: the cohort notices each run raised (scope 'run'), and the
    same notices re-evaluated over every sample in this database, one cohort per
    library type (scope 'database'). A chunked project's runs each saw only their
    own chunk; the 'database' rows see the whole cohort."""
    if not file_list:
        print(
            "  INFO: No sample QC tables in the manifests (runs from MAJEC before 0.3.0). Skipping."
        )
        return
    print(f"--- Ingesting sample QC from {len(file_list)} file(s) ---")
    qc = pd.concat(
        [pd.read_csv(p, sep="\t") for p in file_list], ignore_index=True, sort=False
    )
    unknown = sorted(set(qc["sample"]) - set(sample_map))
    if unknown:
        print(
            f"  WARNING: {len(unknown)} sample(s) in the sample QC tables are not in "
            f"this database and are left out: {', '.join(unknown[:5])}"
            f"{'...' if len(unknown) > 5 else ''}"
        )
        qc = qc[~qc["sample"].isin(unknown)].reset_index(drop=True)

    rows = []
    for run in runs:
        for notice in run.get("sample_qc_warnings") or []:
            rows.append(_notice_row(notice, "run", run.get("run_prefix"), None))
    n_run = len(rows)
    if not qc.empty and {"mode", "strandedness"} <= set(qc.columns):
        for (mode, strand), cohort in qc.groupby(["mode", "strandedness"], sort=True):
            label = f"{mode}, strandedness {int(strand)}"
            notices = cohort_qc_warnings(
                cohort.reset_index(drop=True),
                int(strand),
                mode == "long_read",
                "the sample_qc table",
            )
            rows.extend(_notice_row(n, "database", None, label) for n in notices)
    pd.DataFrame(rows, columns=_NOTICE_COLUMNS).to_sql(
        "sample_qc_notices", con, if_exists="replace", index=False
    )

    for col in _SAMPLE_QC_INT_COLUMNS:
        if col in qc.columns:
            qc[col] = pd.to_numeric(qc[col], errors="coerce").round().astype("Int64")
    for col in _SAMPLE_QC_TEXT_COLUMNS:
        if col in qc.columns:
            qc[col] = qc[col].astype(object).where(qc[col].notna(), None)
    qc.insert(0, "sample_id_int", qc["sample"].map(sample_map).astype("int64"))
    qc = qc.drop(columns="sample")
    qc.to_sql("sample_qc", con, if_exists="replace", index=False)
    con.commit()
    print(
        f"  sample_qc: {len(qc)} samples; sample_qc_notices: {n_run} from the runs, "
        f"{len(rows) - n_run} re-evaluated over the database"
    )


def write_run_info(con, runs):
    """run_info: one row per run manifest, for provenance (and for readers that
    need to know which outputs a run wrote)."""
    rows = []
    for run in runs:
        outputs = run.get("outputs", {})
        args = run.get("arguments", {})
        rows.append(
            {
                "run_prefix": run.get("run_prefix"),
                "manifest": os.path.abspath(run["manifest"]),
                "majec_version": run.get("majec_version"),
                "run_timestamp_utc": run.get("run_timestamp_utc"),
                "annotation_file": run.get("annotation_file"),
                "junction_counts_rule": run.get("junction_counts", ""),
                "samples": ",".join(run["samples"]),
                "output_tpm": int(
                    bool(outputs.get("output_tpm", args.get("output_tpm")))
                ),
                "output_confidence": int(bool(outputs.get("output_confidence"))),
                "verbose_output": int(bool(outputs.get("verbose_output"))),
                "light": int(bool(outputs.get("light"))),
                "arguments_json": json.dumps(args) if args else "",
            }
        )
    pd.DataFrame(rows).to_sql("run_info", con, if_exists="replace", index=False)
    con.commit()


def write_table_descriptions(con):
    """table_descriptions: what every table and column holds, with row counts, so
    the database documents itself. Run last, after every table exists."""
    from majec.db_descriptions import ID_COLUMNS, TABLES

    cur = con.cursor()
    present = {
        r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    rows = []
    for table, (description, filled_by, columns) in TABLES.items():
        if table == "table_descriptions":
            n_rows = None
        elif table in present:
            n_rows = cur.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        else:
            n_rows = 0
            description = f"{description} NOT IN THIS DATABASE."
        rows.append((table, "", description, filled_by, n_rows))
        if table in present:
            actual = [r[1] for r in cur.execute(f"PRAGMA table_info({table})")]
        else:
            actual = [c for c in columns if c != "*"]
        for col in actual:
            text = columns.get(col) or ID_COLUMNS.get(col) or columns.get("*", "")
            rows.append((table, col, text, None, None))
    df = pd.DataFrame(
        rows,
        columns=["table_name", "column_name", "description", "filled_by", "n_rows"],
    )
    df["n_rows"] = df["n_rows"].astype("Int64")  # INTEGER, NULL for column rows
    df.to_sql("table_descriptions", con, if_exists="replace", index=False)
    con.commit()


def process_cache_files(con, cur, cache_path_map, sample_map):
    """
    Loops through the specific cache files listed in the manifest ONCE.
    """
    print("--- Processing cache files specified in manifest ---")
    if not cache_path_map:
        print("  INFO: No cache files listed in the manifest. Skipping.")
        return

    # (main() skips the whole junction step when these tables already hold data)
    file_count = len(cache_path_map)
    for i, (sample_name, cache_file_path) in enumerate(cache_path_map.items()):
        print(
            f"  Processing cache file {i + 1}/{file_count}: {os.path.basename(cache_file_path)} for sample {sample_name}..."
        )
        if not os.path.exists(cache_file_path):
            print(
                f"    WARNING: Cache file for sample '{sample_name}' not found at '{cache_file_path}'. Skipping."
            )
            continue

        if sample_name not in sample_map:
            print(f"    WARNING: Sample '{sample_name}' not in metadata. Skipping.")
            continue

        sample_id_int = sample_map[sample_name]

        # --- SINGLE FILE I/O OPERATION ---
        with open(cache_file_path, "rb") as f:
            cache_data = pickle.load(f)

        # Extract all necessary data from the loaded pickle
        junction_metrics = cache_data.get("junction_metrics", {})

        # --- Use with-con for automatic transaction per file ---
        with con:
            if junction_metrics:
                _ingest_junction_data_for_sample(cur, sample_id_int, junction_metrics)

        print(f"    Committed data for sample {sample_name}")


def _ingest_junction_data_for_sample(cur, sample_id_int, junction_metrics):
    """
    Helper to bulk-insert junction data for a single sample.
    Now creates a deduplicated junction_counts table.
    """
    # Part 1: Ingest the transcript_junction_summary data.
    summary_data = []
    for transcript_id, metrics in junction_metrics.items():
        summary_data.append(
            (
                sample_id_int,
                int(transcript_id),
                metrics.get("junction_read_count", 0),
                metrics.get("unique_junction_reads", 0),
                metrics.get("shared_junction_reads", 0),
                metrics.get("n_unique_junctions", 0),
                metrics.get("n_shared_junctions", 0),
            )
        )

    if summary_data:
        cur.executemany(
            "INSERT INTO transcript_junction_summary VALUES (?, ?, ?, ?, ?, ?, ?)",
            summary_data,
        )

    # Create a temporary dictionary to hold the single, authoritative read count
    # for each junction in this sample.
    sample_junction_counts = {}

    # Iterate through all transcripts to populate our junction-centric dictionary
    for transcript_id, metrics in junction_metrics.items():
        observed_junctions = metrics.get("observed_junctions", {})
        for junction_id, read_count in observed_junctions.items():
            # Method to effectively deduplicating our data.
            sample_junction_counts[int(junction_id)] = read_count

    # Now, convert our clean, deduplicated dictionary to a list of tuples for insertion.
    counts_data_to_insert = [
        (sample_id_int, jid, rcount) for jid, rcount in sample_junction_counts.items()
    ]

    if counts_data_to_insert:
        # The INSERT statement now correctly has 3 placeholders for the new, leaner table.
        cur.executemany(
            "INSERT INTO junction_counts VALUES (?, ?, ?)", counts_data_to_insert
        )


def create_indexes(cur):
    """Creates all indexes on the tables after data has been loaded."""
    print("--- Creating indexes on all tables (this may take a while)... ---")

    # Helper function for cleaner code
    def index_table(table, pk_cols, other_indexes=[]):
        # Optional tables (priors, counts_with_confidence) exist only when the
        # runs wrote their files, i.e. used --output_confidence.
        if not cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone():
            print(
                f"  {table}: not in this database (the runs did not use "
                "--output_confidence); skipping its indexes"
            )
            return
        print(f"  Indexing {table}...")
        if pk_cols:
            pk_sql = f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{table}_pk ON {table} ({', '.join(pk_cols)})"
            cur.execute(pk_sql)
        for col in other_indexes:
            idx_sql = f"CREATE INDEX IF NOT EXISTS idx_{table}_{col} ON {table} ({col})"
            cur.execute(idx_sql)

    # --- Indexing Quantitative Results Tables ---
    index_table("priors", ["sample_id_int", "transcript_id_int"], ["transcript_id_int"])
    index_table(
        "counts_with_confidence",
        ["sample_id_int", "transcript_id_int"],
        ["transcript_id_int"],
    )
    index_table(
        "final_counts_tpm",
        ["sample_id_int", "transcript_id_int"],
        ["transcript_id_int"],
    )
    # index_table('distinguishability_metrics', ['sample_id_int', 'transcript_id_int'], ['transcript_id_int'])

    # --- Indexing Aggregated/Group Tables ---
    index_table("group_confidence", ["sample_id_int", "group_id"], ["group_id"])
    index_table("aggregated_counts_tpm", ["sample_id_int", "group_id"], ["group_id"])

    # --- Indexing Annotation Context Tables ---
    index_table(
        "transcript_annotations",
        ["transcript_id_int"],
        ["gene_id", "transcript_id_str"],
    )
    index_table(
        "subset_supersets",
        ["subset_transcript_id_int", "superset_transcript_id_int"],
        ["superset_transcript_id_int"],
    )
    index_table("junction_annotations", ["junction_id_int"], ["junction_id_str"])

    # --- Indexing Junction Data Tables ---
    index_table(
        "transcript_junction_summary",
        ["sample_id_int", "transcript_id_int"],
        ["transcript_id_int"],
    )
    index_table("junction_counts", ["sample_id_int", "junction_id"], ["junction_id"])
    index_table(
        "transcript_junctions",
        ["transcript_id_int", "junction_id_int"],
        ["junction_id_int"],
    )

    print("Indexing complete.")


def finalize_db(con, cur):
    """Resets PRAGMA settings and closes the connection."""
    print("Finalizing database: resetting PRAGMA and closing connection.")
    cur.execute("PRAGMA synchronous = NORMAL")
    cur.execute("PRAGMA journal_mode = DELETE")
    con.commit()
    con.close()


# --- MAIN EXECUTION ---


def main():
    parser = argparse.ArgumentParser(
        description="Build a comprehensive SQLite database from MAJEC pipeline outputs.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--run_manifests",
        nargs="+",
        help="Paths to single manifest or multiple *_run_manifest.json files from chunked runs",
    )

    parser.add_argument(
        "--output_db", required=True, help="Path to the output SQLite database file."
    )
    parser.add_argument(
        "--metadata_file",
        help="Recommended: A TSV file with sample metadata. Overrides parsing from matrix headers.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the database file if it already exists.",
    )
    args = parser.parse_args()

    # Load and process manifest(s)

    print(f" Processing {len(args.run_manifests)} manifest files")
    manifest = merge_manifests(args.run_manifests)

    sample_names = manifest["samples"]
    print(f"Found {len(sample_names)} samples in the manifest.")

    # Get the sub-dictionary for per-sample files from the manifest
    per_sample_files_map = manifest.get("per_sample_files", {})
    summary_files_map = manifest.get("summary_files", {})
    annotation_path = manifest.get("annotation_file")

    if not annotation_path or not os.path.exists(annotation_path):
        print(
            f"ERROR: Annotation file specified in manifest not found at: {annotation_path}",
            file=sys.stderr,
        )
        print(
            "       If you have moved the project directory, please edit the paths in the manifest file.",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- Execute Pipeline ---
    con, cur = connect_db(args.output_db, args.force)

    try:
        create_schema(cur)

        if args.metadata_file:
            if not os.path.exists(args.metadata_file):
                print(
                    f"FATAL ERROR: Specified metadata file not found at '{args.metadata_file}'",
                    file=sys.stderr,
                )
                sys.exit(1)
            sample_map = parse_and_ingest_metadata(
                args.output_db, args.metadata_file, sample_names
            )
            if not sample_map:
                print(
                    "FATAL ERROR: Metadata ingestion failed. Exiting.", file=sys.stderr
                )
                sys.exit(1)
        else:
            sample_map = extract_manifest_metadata(con, cur, sample_names)

        print("Loading annotation data...")
        with gzip.open(annotation_path, "rb") as f:
            anno_data = pickle.load(f)
        n_fixed, n_unfixed = correct_transcript_lengths(anno_data)
        if n_fixed:
            print(
                f"  Transcript lengths: added one base per exon to {n_fixed:,} transcripts "
                "(annotation built before 0.3.0)"
            )
        if n_unfixed:
            print(
                f"  WARNING: {n_unfixed:,} transcripts have no exon count; lengths as stored"
            )

        # TE genomic context needs the exon index, which is freed next
        te_context_codes = te_context_codes_for(anno_data)

        # Free BAM-scan and prior-model structures never read by majec_build_db
        for _unused_key in (
            "exon_index",
            "junction_unstranded",
            "transcript_lengths",
            "gene_to_transcripts",
            "te_to_transcripts",
            "all_mappings",
            "tsl_map",
            "unique_territory",
            "splice_competitor_map",
            "transcript_expected_junctions",
        ):
            anno_data.pop(_unused_key, None)

        ingest_annotation_data(con, cur, anno_data, te_context_codes=te_context_codes)
        del te_context_codes

        # Build transcript_lookup once and free large transcript-level annotation structures
        i2s = anno_data.pop("int_to_string")
        transcript_lookup = pl.DataFrame(
            {
                "transcript_id_str": i2s,
                "transcript_id_int": np.arange(len(i2s), dtype=np.int64),
            }
        )
        del i2s
        for _done_key in (
            "transcript_info",
            "subset_relationships",
            "transcript_junction_order",
            "string_to_int",
        ):
            anno_data.pop(_done_key, None)

        # Ingest main data tables
        ingest_per_sample_data(
            con,
            cur,
            args.output_db,
            "counts_with_confidence",
            per_sample_files_map,
            "metrics_sparse",
            COUNTS_WITH_CONFIDENCE_TYPE_OVERRIDES,
            sample_map,
            None,
            transcript_lookup=transcript_lookup,
        )

        ingest_per_sample_data(
            con,
            cur,
            args.output_db,
            "priors",
            per_sample_files_map,
            "priors",
            PRIORS_TYPE_OVERRIDES,
            sample_map,
            None,
            transcript_lookup=transcript_lookup,
        )

        # Use wrappers for multiple files
        # Get the counts/TPM data for single run
        ingest_matrix_data_from_multiple_files(
            con,
            cur,
            "aggregated_counts_tpm",
            summary_files_map.get("aggregated_counts", []),
            summary_files_map.get("aggregated_tpm", []),
            sample_map,
            None,
            args.output_db,
            is_aggregated=True,
        )

        ingest_matrix_data_from_multiple_files(
            con,
            cur,
            "final_counts_tpm",
            summary_files_map.get("transcript_counts", []),
            summary_files_map.get("transcript_tpm", []),
            sample_map,
            None,
            args.output_db,
            is_aggregated=False,
            transcript_lookup=transcript_lookup,
        )
        del transcript_lookup

        ingest_summary_files_multiple(
            con,
            args.output_db,
            "group_confidence",
            summary_files_map.get("group_confidence", []),
            GROUP_CONFIDENCE_SCHEMA,
            sample_map,
        )

        # Junction counts: from {prefix}_junction_counts.tsv (0.3.0+); runs from
        # older versions have only their cache files, which are read as before.
        cur.execute("SELECT COUNT(*) FROM transcript_junction_summary")
        if cur.fetchone()[0] > 0:
            print("--- Junction tables already contain data. Skipping. ---")
        else:
            covered = ingest_junction_count_files(
                cur, summary_files_map.get("junction_counts", []), anno_data, sample_map
            )
            legacy = {
                s: p
                for s, p in manifest.get("cache_files", {}).items()
                if s not in covered
            }
            if legacy:
                print(
                    f"  {len(legacy)} sample(s) come from runs without a junction-count "
                    "table (MAJEC before 0.3.0); reading their junction counts from "
                    "the cache files instead. Those counts are per alignment record."
                )
                process_cache_files(con, cur, legacy, sample_map)
            missing = [s for s in sample_names if s not in covered and s not in legacy]
            if missing:
                print(
                    f"  WARNING: no junction counts for {len(missing)} sample(s) "
                    f"({', '.join(missing[:5])}{'...' if len(missing) > 5 else ''}): "
                    "their runs predate 0.3.0 and did not use --use_cache."
                )
        con.commit()
        ingest_sample_qc(
            con, summary_files_map.get("sample_qc", []), sample_map, manifest["runs"]
        )
        write_run_info(con, manifest["runs"])
        create_indexes(cur)

        # supplemental indexing
        cur.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_transcript_id_map_str ON transcript_id_map (transcript_id_str);"
        )
        cur.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_transcript_id_map_int ON transcript_id_map (transcript_id_int);"
        )
        cur.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_junction_id_map_str ON junction_id_map (junction_id_str);"
        )
        cur.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_junction_id_map_int ON junction_id_map (junction_id_int);"
        )
        con.commit()
        write_table_descriptions(con)

    except Exception as e:
        print(f"\nFATAL ERROR occurred during database creation: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        con.rollback()
        sys.exit(1)
    finally:
        finalize_db(con, cur)

    print("\nDatabase creation complete!")
    print(f"Database file located at: {args.output_db}")


if __name__ == "__main__":
    main()
