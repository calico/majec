#!/usr/bin/env python
"""
Cache management for the TE pipeline to enable parameter exploration.
"""

import os
import pickle
import hashlib
import logging
from datetime import datetime
import json


class PipelineCache:
    """Manages caching of EqC builder results for parameter exploration."""

    CACHE_VERSION = "2.0"

    def __init__(self, cache_dir="pipeline_cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.metadata_file = os.path.join(cache_dir, "cache_metadata.json")
        self.load_metadata()

    def load_metadata(self):
        """Load or initialize cache metadata."""
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, "r") as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {
                "version": self.CACHE_VERSION,
                "created": datetime.now().isoformat(),
                "samples": {},
            }

    def save_metadata(self):
        """Save cache metadata."""
        with open(self.metadata_file, "w") as f:
            json.dump(self.metadata, f, indent=2)

    def get_cache_key(self, bam_path, annotation_metadata, args):
        """Generate cache key including annotation checksums."""
        key_factors = {
            "bam_mtime": os.path.getmtime(bam_path),
            "bam_size": os.path.getsize(bam_path),
            # Use annotation checksums instead of GTF paths
            "annotation_gene_checksum": annotation_metadata["gene_checksum"],
            "annotation_te_checksum": annotation_metadata.get("te_checksum"),
            "annotation_creation": annotation_metadata["creation_date"],
            "annotation_n_transcripts": annotation_metadata["n_transcripts"],
            # Pipeline parameters
            "strandedness": args.strandedness,
            "paired_end": args.paired_end,
            "use_junctions": True,
            # EqC method — distinguishes junction-aware EqC caches from old featureCounts caches
            "eqc_method": "junction_eqc",
            # What 'junction_metrics' holds. 0.2.0 caches stored per-record,
            # unweighted counts under the same key and lack this factor, so they
            # miss and are rebuilt rather than being read as 0.3.0 counts.
            "junction_counts": "fragment_1/NH",
            # AS-weighted scoring (changes EqC counts for multimappers)
            "use_alignment_scoring": getattr(args, "use_alignment_scoring", False),
            "as_temperature": (
                getattr(args, "as_temperature", 10.0)
                if getattr(args, "use_alignment_scoring", False)
                else None
            ),
        }

        # Long-read options change which alignments/candidates enter the EqCs.
        # They join the key only when set away from their defaults, so caches
        # built with the defaults (every short-read run) keep their existing keys.
        long_read = bool(getattr(args, "long_read", False))
        lr_options = {
            "derive_multiplicity": getattr(args, "derive_multiplicity", "auto"),
            "lr_score_ratio": getattr(args, "lr_score_ratio", 0.0) or 0.0,
            "lr_min_mapq": getattr(args, "lr_min_mapq", None),
        }
        if long_read:
            key_factors.update(
                {
                    "long_read": True,
                    "long_read_rule": "lr_v2",
                    "lr_score_ratio": lr_options["lr_score_ratio"],
                    "lr_min_mapq": lr_options["lr_min_mapq"],
                    "lr_junc_slop": int(getattr(args, "lr_junc_slop", 5)),
                    "lr_term_slop": int(getattr(args, "lr_term_slop", 50)),
                    "lr_indel_merge": int(getattr(args, "lr_indel_merge", 20)),
                    "lr_use_ts_strand": not bool(
                        getattr(args, "no_lr_ts_strand", False)
                    ),
                    "lr_fsm_prefer": bool(getattr(args, "lr_fsm_prefer", False)),
                    "lr_max_de_diff": getattr(args, "lr_max_de_diff", None),
                    "lr_te_min_frac": float(
                        0.25
                        if getattr(args, "lr_te_min_frac", None) is None
                        else getattr(args, "lr_te_min_frac")
                    ),
                }
            )
            _raw_edit = getattr(args, "lr_max_edit_diff", 3.0)
            if _raw_edit is not None and float(_raw_edit) >= 0.0:
                key_factors["lr_max_edit_diff"] = float(_raw_edit)
        elif lr_options != {
            "derive_multiplicity": "auto",
            "lr_score_ratio": 0.0,
            "lr_min_mapq": None,
        }:
            key_factors.update(lr_options)

        # Create hash
        key_string = json.dumps(key_factors, sort_keys=True)
        # cache-key fingerprint, not security
        return (
            hashlib.md5(key_string.encode(), usedforsecurity=False).hexdigest(),
            key_factors,
        )

    def _file_checksum(self, filepath, chunk_size=65536):
        """Calculate MD5 checksum of a file."""
        if not filepath or not os.path.exists(filepath):
            return None

        hasher = hashlib.md5(usedforsecurity=False)  # a file fingerprint, not security
        with open(filepath, "rb") as f:
            # Only hash first and last chunks for large files
            f.seek(0)
            hasher.update(f.read(chunk_size))

            file_size = os.path.getsize(filepath)
            if file_size > chunk_size * 2:
                f.seek(-chunk_size, os.SEEK_END)
                hasher.update(f.read(chunk_size))

        return hasher.hexdigest()

    def get_sample_cache_path(self, sample_name, cache_key):
        """Get the cache file path for a sample."""
        return os.path.join(self.cache_dir, f"{sample_name}_{cache_key}.pkl")

    def is_cache_valid(self, sample_name, bam_path, gtf_path, args):
        """Check if cache exists and is valid for given parameters."""
        cache_key, key_factors = self.get_cache_key(bam_path, gtf_path, args)
        cache_path = self.get_sample_cache_path(sample_name, cache_key)

        if not os.path.exists(cache_path):
            logging.info(f"[{sample_name}] No cache found")
            return False, cache_path, cache_key

        # Check if cache metadata matches
        if sample_name in self.metadata["samples"]:
            cached_factors = self.metadata["samples"][sample_name].get(
                "key_factors", {}
            )

            # Compare key factors
            for key, value in key_factors.items():
                if cached_factors.get(key) != value:
                    logging.info(
                        f"[{sample_name}] Cache invalidated due to {key} change"
                    )
                    return False, cache_path, cache_key

        logging.info(f"[{sample_name}] Valid cache found")
        return True, cache_path, cache_key

    def save_sample_cache(self, sample_name, cache_key, cache_data, key_factors):
        """Save cache data for a sample."""
        cache_path = self.get_sample_cache_path(sample_name, cache_key)

        # Add metadata to cache
        cache_data["_metadata"] = {
            "sample_name": sample_name,
            "cache_key": cache_key,
            "created": datetime.now().isoformat(),
            "pipeline_version": self.CACHE_VERSION,
        }

        # Save cache file
        with open(cache_path, "wb") as f:
            pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Update metadata
        self.metadata["samples"][sample_name] = {
            "cache_key": cache_key,
            "cache_path": cache_path,
            "created": datetime.now().isoformat(),
            "key_factors": key_factors,
        }
        self.save_metadata()

        logging.info(f"[{sample_name}] Cache saved to {cache_path}")

    def load_sample_cache(self, cache_path):
        """Load cache data for a sample."""
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    def update_sample_cache_with_multimapper_data(self, sample_name, multimapper_data):
        """Update existing cache with multimapper results."""
        # Try to find the cache file directly
        import glob

        pattern = os.path.join(self.cache_dir, f"{sample_name}_*.pkl")
        cache_files = glob.glob(pattern)

        if not cache_files:
            logging.warning(f"[{sample_name}] No cache files found")
            return False

        # Use the most recent cache file
        cache_path = max(cache_files, key=os.path.getmtime)

        # Load existing cache
        with open(cache_path, "rb") as f:
            cache_data = pickle.load(f)

        # Update with multimapper data
        cache_data.update(multimapper_data)
        cache_data["has_multimapper_data"] = True
        cache_data["_metadata"]["multimapper_added"] = datetime.now().isoformat()

        # Save updated cache
        with open(cache_path, "wb") as f:
            pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Update metadata if the sample exists
        self.load_metadata()  # Reload to be safe
        if sample_name in self.metadata["samples"]:
            self.metadata["samples"][sample_name]["has_multimapper_data"] = True
            self.save_metadata()

        logging.info(f"[{sample_name}] Updated cache with multimapper data")
        return True

    def clear_cache(self, sample_name=None):
        """Clear cache for a specific sample or all samples."""
        if sample_name:
            if sample_name in self.metadata["samples"]:
                cache_info = self.metadata["samples"][sample_name]
                if os.path.exists(cache_info["cache_path"]):
                    os.remove(cache_info["cache_path"])
                del self.metadata["samples"][sample_name]
                self.save_metadata()
                logging.info(f"Cleared cache for {sample_name}")
        else:
            # Clear all caches
            for sample in list(self.metadata["samples"].keys()):
                self.clear_cache(sample)
            logging.info("Cleared all caches")
