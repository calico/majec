# Usage Guide

This guide covers running MAJEC 0.3.0: building the annotation, running `majec_run_pipeline`, choosing flags, caching, configuration files and cluster deployment. It ends with a migration note for 0.1.5 users and a full parameter reference.

Related documents:

- [Installation](installation.md): installing MAJEC and the compiled builder (majec-core).
- [BAM Preparation](bam_preparation.md): aligner settings, especially for TEs.
- [Output Files](output_files.md): every file the pipeline writes, with column descriptions.
- [Algorithm Details](algorithm_details.md): how equivalence classes, priors, the EM and TPM work.
- [Post-Quantification Workflows](post_quantification.md): database, DESeq2 and visualization tools.

A MAJEC analysis has two required steps:

1. Build the annotation once with `majec_precompute_annotations`.
2. Quantify all samples with `majec_run_pipeline`.

---

## 1. Precompute the annotation

`majec_precompute_annotations` parses a gene GTF and, optionally, a TE GTF into a single annotation file. Build it once per annotation and reuse it for every run.

```bash
majec_precompute_annotations \
    --gene_gtf gencode.v44.annotation.gtf \
    --te_gtf hg38_rmsk_TE.gtf \
    --output ref/gencode_v44_rmsk
```

`--output` is a **prefix**. MAJEC appends fixed suffixes to it and writes two files:

| File | Contents |
|---|---|
| `ref/gencode_v44_rmsk_annotations.pkl.gz` | The annotation. Pass this to `majec_run_pipeline --annotation`. |
| `ref/gencode_v44_rmsk_annotations_summary.json` | Metadata and statistics: source GTF paths and checksums, creation date, transcript/gene/TE counts, junction counts and TSL distribution. |

Notes:

- The default prefix is `majec`, which gives `majec_annotations.pkl.gz`.
- Don't end the prefix in `_annotations`, or you get `..._annotations_annotations.pkl.gz`.
- The output directory must already exist.
- For a gene-only analysis, leave out `--te_gtf`.

### GTF requirements

- **Uncompressed GTFs.** The parser reads plain text, so decompress `.gtf.gz` files first.
- **Gene GTF.**
  - `exon` lines carry `transcript_id` and `gene_id`.
  - Genes are aggregated by `gene_id`. With GENCODE, that gives Ensembl gene IDs; with a refGene GTF, it gives gene symbols.
  - Transcript Support Level is read from the `transcript_support_level` (or `tsl`) attribute of `transcript` lines, as in GENCODE and Ensembl GTFs. Other annotations have no TSL, and `--use_tsl_penalty` is then skipped with a warning.
- **TE GTF.** Use a TEtranscripts-style RepeatMasker GTF such as `hg38_rmsk_TE.gtf`:
  - `transcript_id` is one TE locus (for example `L1HS_dup1234`);
  - `gene_id` is the subfamily;
  - `family_id` and `class_id` give the family and class.
  - TE subfamilies are aggregated as `name:family:class` (for example `AluYa5:Alu:SINE`). Loci that lack `family_id` or `class_id` fall back to the bare subfamily name.
- **No shared transcript IDs.** Transcript IDs must not repeat between the gene and TE GTFs. Precompute stops with an error if they do.

### Portability and validation

The annotation file holds everything quantification needs, so you can move or delete the GTFs after precompute. To check that an annotation file still matches a set of GTFs (by checksum):

```bash
majec_precompute_annotations \
    --validate ref/gencode_v44_rmsk_annotations.pkl.gz \
    --gene_gtf gencode.v44.annotation.gtf \
    --te_gtf hg38_rmsk_TE.gtf
echo $?   # 0 = matches, 1 = a GTF has changed
```

`--gene_gtf` is required even in validate mode.

**Re-run precompute when you upgrade from 0.1.x.** Older annotation files still load, but the pipeline then rebuilds part of the index at run time by re-reading the GTFs from their original paths, which is slow.

---

## 2. Run the pipeline

### Minimal run

```bash
majec_run_pipeline \
    --annotation ref/gencode_v44_rmsk_annotations.pkl.gz \
    --bams sample1.bam sample2.bam sample3.bam \
    --prefix results/my_experiment \
    --paired_end \
    --strandedness 2
```

- **Required:** `--annotation` and `--bams`. Either can come from a `--config` file instead.
- **Prefix:** `--prefix` defaults to `MAJEC_output`. It may include a directory, which MAJEC creates if needed.
- **BAMs:**
  - must be coordinate-sorted;
  - need no index (`.bai`);
  - should come from a splice-aware aligner that writes the `NH` tag, such as STAR or HISAT2. See [BAM Preparation](bam_preparation.md).
- **Run all samples of an experiment together.** One joint run shares the momentum binning across samples and writes one matrix per output type.

### Recommended run (isoform-level analysis)

```bash
majec_run_pipeline \
    --annotation ref/gencode_v44_rmsk_annotations.pkl.gz \
    --bams sample1.bam sample2.bam sample3.bam \
    --prefix results/my_experiment \
    --paired_end \
    --strandedness 2 \
    --threads 3 \
    --use_junction_completeness \
    --use_subset_penalty \
    --use_tsl_penalty \
    --output_tpm \
    --output_confidence \
    --use_cache
```

- **Junction boosts** are on by default (`--junction_weight 3.0`). Set `--junction_weight 0` to turn them off.
- **Other priors** are opt-in: `--use_junction_completeness`, `--use_subset_penalty` and `--use_tsl_penalty`.
- **Empirical coverage profile** is on by default whenever `--use_junction_completeness` or `--use_subset_penalty` is enabled (no `--library_type` or `--terminal_relax` needed); see [Library settings](#library-settings).
- **`--use_cache`** saves each sample's equivalence classes (EqCs), so later runs with different prior or EM settings skip the BAM scan (see [Caching](#caching)). It is not needed for `majec_build_db`: every run writes the `{prefix}_run_manifest.json` and `{prefix}_junction_counts.tsv` it reads.

### Gene vs. isoform quantification

The junction completeness and subset penalties resolve ambiguity at the **isoform** level. Aggregated to genes, their effect is usually small. If you only need differential gene expression, the baseline configuration below is enough. For anything involving isoforms or splicing, use the recommended settings.

In 0.2.0, junction evidence already narrows each fragment's candidate transcripts when the EqCs are built, so some of the work the priors did in 0.1.5 now happens earlier. In testing:

- completeness penalties remained important;
- junction boosts mattered much less than in 0.1.5;
- subset penalties mattered about half as much as in 0.1.5.

The recommended configuration still enables all of them.

### Library settings

**Paired-end.** Pass `--paired_end` for paired-end libraries. Mates are then combined into one fragment: the fragment's candidate set is the intersection of the two mates', and each fragment counts once. Leave the flag off for single-end data.

**Strandedness** (`--strandedness`, default `0`):

| Value | Meaning | Example |
|---|---|---|
| `0` | Unstranded | |
| `1` | Stranded: read 1 lies on the transcript strand | |
| `2` | Reverse-stranded: read 1 lies opposite the transcript strand | dUTP-based kits such as Illumina TruSeq Stranded |

**Empirical coverage profile (default in 0.3.0).** With `--use_junction_completeness` or `--use_subset_penalty`, MAJEC fits a per-sample coverage profile `f(u) · h5(d5) · h3(d3)` from each library's clean multi-junction calibration transcripts (`≥3` junctions, single-isoform or all-unique junctions, `p75 ≥ 10` counts) and adjusts expected junction coverage automatically for 5′ bias, 3′ bias, end-distance drop-off, or uniform libraries alike. Samples with fewer than 20 calibration transcripts fall back deterministically to a flat profile. You do not need to pass `--library_type` or `--terminal_relax`.

**Legacy terminal relaxation (`--no_coverage_profile`).** Pass `--no_coverage_profile` to disable the empirical coverage profile and revert to the legacy 0.2.0 completeness and subset models. Only in that legacy mode does `--terminal_relax` take effect, and it then requires `--library_type`:

| `--library_type` | End relaxed by legacy `--terminal_relax` |
|---|---|
| `dT`, `polyA` | 5′ end (oligo-dT priming and poly(A) selection lose coverage toward the 5′ end) |
| `random` | 3′ end |
| `none` | No relaxation |

`--terminal_recovery_rate` (default 2) sets the recovery steepness in legacy mode. Passing `--terminal_relax` or `--library_type` without `--no_coverage_profile` logs a warning that they have no effect and runs the default empirical coverage profile.

### Threads and memory

The per-sample BAM scan is single-threaded with either builder, and so is the per-sample EM.

- **What `--threads` does.** `--threads` sets how many samples are processed in parallel, capped at the number of BAMs. A single-sample run uses one core no matter what `--threads` says.
- **Matching threads to samples.** Set `--threads` to the number of BAMs, or lower it to cap memory. Each parallel worker holds its own sample's data, so peak memory grows with the number of samples processed at once.
- **Scan speed.** The compiled builder (majec-core) scans BAMs roughly 6× faster than the pure-Python builder (pysam), and on short reads the two give the same results (long reads need majec-core). The log's first lines say which one ran. See [Installation](installation.md#choosing-a-builder).

### Sample names

Sample names (the column headers and the `{sample}` part of per-sample file names) come from the BAM file name, after removing common suffixes: `Aligned`, `sortedByCoord`, `out`, `sorted`, `dedup`, `mkdup`, `pe`, `se`, `.bam` and so on.

- `sample1_Aligned.sortedByCoord.out.bam` becomes `sample1`.
- `s3.sorted.bam` becomes `s3`.
- If nothing informative is left, the parent directory name is used. STAR's default `sample_01/Aligned.sortedByCoord.out.bam` becomes `sample_01`.

Make sure every BAM in a run gets a distinct name.

---

## TPM and effective lengths

`--output_tpm` writes TPM matrices next to the counts. TPM divides each transcript's count by its effective length and rescales each sample to one million. The effective length is the number of positions in the transcript where a fragment of the observed length distribution could start.

**Paired-end data (default).**

- MAJEC measures the fragment-length distribution during the same BAM scan that builds the EqCs.
- It uses uniquely mapped pairs, measured in transcript coordinates, and uses the measured fragment-length distribution for the effective lengths.
- No separate prepass is needed.
- The measured lengths agree closely with Salmon's and RSEM's estimates. The gain is correctness and convenience, not a claimed accuracy improvement.

The log records the distribution for each sample:

```
[sample1] Fragment length: n=45,584,872, mean=214.2, sd=109.9, median=194, p90=321, p99=504
[sample1] Using measured fragment distribution (n=45,584,872 pairs, mean=214.19, sd=109.89, 6,673 bins) for effective lengths.
```

**Overrides.** You can pass one of these, but not both:

- **`--mean_fragment_length N`** uses one mean fragment length (no SD) for all samples. Use it for single-end data, where fragment lengths can't be measured.
- **`--frag_stats_dir DIR`** (deprecated, removed in 0.4.0) uses per-sample mean and SD from `majec_calc_frag_len`, modelled as a truncated normal.
  - Those statistics come from the genomic template length (TLEN), which overstates the spread on spliced libraries, and the pipeline warns when the override is used.
  - Use it only to reproduce a TPM run made before 0.2.0.
  - Files are matched by BAM file name: `{BAM name without .bam}_cDNA_frag_stats.json`.

**Single-end data** without `--mean_fragment_length` falls back to annotated transcript lengths, with a warning.

**Caveats when reading TPM:**

- **3′-biased poly(A) libraries.** Long transcripts receive fewer reads per molecule than their length implies. Every length correction (MAJEC's, Salmon's or any other) then over-corrects them in TPM. Counts are not affected.
- **TE loci: use counts, not TPM.** TE loci are genomic intervals, and very short loci get inflated TPM. Use the count matrices for locus- and subfamily-level TE analysis.

See [Algorithm Details](algorithm_details.md#effective-length-and-tpm) for the effective-length formula.

---

## TE quantification

With a TE GTF in the annotation, genes and individual TE loci compete for reads in the same EM.

- **Locus level:** each TE locus gets a row in `{prefix}_total_EM_counts.tsv`.
- **Subfamily level:** loci are summed into `name:family:class` subfamilies in `{prefix}_total_EM_aggregated_counts.tsv`.
- **Coordinates:** add `--te_coordinates` to write `{prefix}_TE_locus_coordinates.tsv`, which maps each locus to its chromosome, start, end, strand and subfamily.
  - It is off by default because it is large: about 4.7M rows and ~260 MB for hg38 rmsk.
  - See [Output Files](output_files.md#te-locus-coordinates-_te_locus_coordinatestsv).
- **Genomic context:** each TE locus is classed as exonic or intronic (sense or antisense), near a gene, or intergenic.
  - `{prefix}_sample_qc.tsv` sums each sample's TE counts by context.
  - The coordinates file and the `majec_build_db` database record each locus's context.

Align with multimapping reads retained (see [BAM Preparation](bam_preparation.md)), and analyse TE loci with counts rather than TPM.

---

## Library QC

Every run writes `{prefix}_sample_qc.tsv`, one row per sample. It does not change the counts. Each row gives:

- how spliced the library is;
- how much unspliced pre-mRNA and possible genomic DNA (gDNA) it carries;
- its TE share by class and by genomic context;
- a strandedness check.

Cohort-level notices are logged as warnings starting `[Sample QC]`.

**Read it before interpreting a global TE shift.** Pre-mRNA and gDNA carry the TE copies in introns and between genes. A library with more of either shows a higher TE share with no TE derepressed. MAJEC reports these confounds and never corrects for them, because real biology can move the same meters.

- The scan meters need the compiled builder (majec-core). With the pure-Python builder they are NA.
- The gDNA and strand meters need a stranded run (`--strandedness 1` or `2`). Long reads get no gDNA reading.
- `majec_run_pipeline` does not know your groups. When a notice fires across conditions, re-check it within each group. `majec_prepare_deseq2` does this for each comparison (see [Post-Quantification](post_quantification.md#transposable-elements-and-tpm)).
- References:
  - [Output Files](output_files.md#sample-qc-_sample_qctsv): every column, reference values and what each notice means.
  - [Post-Quantification](post_quantification.md#what-the-database-contains): the `sample_qc` and `sample_qc_notices` database tables.

---

## Caching

The BAM scan is the slowest step. With `--use_cache`, MAJEC saves each sample's scan results in `--cache_dir` (default `pipeline_cache`): the EqCs, junction counts and the measured fragment-length histogram. Priors, the EM, TPM and confidence metrics are recomputed from the cache on every run. You can therefore change any prior, EM or output option and rerun without rescanning.

**Load only annotation and cache files you trust.** Both are Python pickle files (`*_annotations.pkl.gz` and the `.pkl` files in `--cache_dir`), and loading a pickle can run code stored in it. Use files you made with MAJEC or got from a source you would trust with a script, not ones of unknown origin.

| Flag | Effect |
|---|---|
| `--use_cache` | Use a valid cache if one exists; otherwise scan the BAM and save the result. |
| `--cache_dir DIR` | Where cache files live (default `pipeline_cache`). |
| `--rebuild_cache` | Ignore existing caches, rescan, and save new ones. |
| `--read_only_cache` | Use valid caches but never write. Combine it with `--use_cache`. Use it when several jobs share one cache directory, for example parameter sweeps. |

**What invalidates a cache.** A cache is reused only when these match:

- the BAM's size and modification time;
- the annotation's checksums and creation date (so re-running precompute invalidates every cache);
- `--strandedness`;
- `--paired_end`.

The long-read options (`--long_read`, `--derive_multiplicity`, `--lr_score_ratio`, `--lr_min_mapq`, `--lr_max_de_diff`, `--lr_max_edit_diff`, `--lr_te_min_frac`, `--lr_fsm_prefer`) join the cache key when they are set away from their defaults, so changing them builds a separate cache without affecting short-read caches.

**Caches and versions.** Caches written by earlier versions are not reused: 0.1.x caches have an older format, and 0.2.0 caches hold junction counts per alignment record rather than per fragment weighted 1/NH. The first 0.3.0 run with `--use_cache` rescans each BAM and writes a new cache; delete the old cache files to reclaim the space.

**Run manifest.** `{prefix}_run_manifest.json` is written on every run. `majec_build_db` reads it, and loads junction counts from `{prefix}_junction_counts.tsv`, which every run also writes, so a database no longer needs `--use_cache` (runs from before 0.3.0 still need their cache files).

A typical parameter sweep:

```bash
# 1. Build the cache once
majec_run_pipeline --annotation ann_annotations.pkl.gz --bams *.bam \
    --paired_end --strandedness 2 --threads 8 \
    --use_cache --cache_dir cache --prefix sweep/baseline

# 2. Vary priors against the cache (safe to run in parallel)
majec_run_pipeline --annotation ann_annotations.pkl.gz --bams *.bam \
    --paired_end --strandedness 2 --threads 8 \
    --use_cache --read_only_cache --cache_dir cache \
    --junction_weight 0 --prefix sweep/no_boost
```

---

## Configuration files

Any option can be given in a JSON file with `--config`.

- **Keys** are the option names without the leading `--`.
- **Values** use the option's type: `true`/`false` for switches, lists for `bams` and `momentum_scaling`.
- **Command-line options override the file.**

Things to know:

- **Switches can't be turned off from the command line.** If the file sets a switch to `true`, no command-line flag turns it off. Edit the file instead.
- **Unknown keys are silently ignored.** That includes `_comment` keys and options removed in 0.2.0 (`use_subset_coverage_data`, `use_paired_rescue`, `no_paired_rescue`, `paired_rescue_decay`). Remove those so a saved config doesn't appear to enable something it no longer does.
- **`tsl_penalty_values` must be a JSON string**, as on the command line: `"tsl_penalty_values": "{\"1\": 1.0, \"2\": 0.8}"`.

### Baseline gene-level analysis

Junction-aware gene counts without the isoform penalties:

```json
{
  "_comment": "Fast baseline for gene-level counts.",
  "threads": 16,
  "prefix": "baseline_gene_run",
  "strandedness": 2,
  "paired_end": true,
  "use_subset_penalty": false,
  "use_junction_completeness": false,
  "use_tsl_penalty": false,
  "output_tpm": true,
  "output_confidence": false,
  "use_cache": true
}
```

### Isoform-level analysis (recommended)

All evidence priors and confidence metrics:

```json
{
  "_comment": "Recommended settings for isoform-level analysis.",
  "threads": 24,
  "prefix": "isoform_run",
  "strandedness": 2,
  "paired_end": true,
  "use_junction_completeness": true,
  "use_subset_penalty": true,
  "use_tsl_penalty": true,
  "output_tpm": true,
  "output_confidence": true,
  "use_cache": true,
  "cache_dir": "./majec_cache"
}
```

No `library_type` is needed: the coverage profile is fitted from each sample (see [Library settings](#library-settings)). `use_tsl_penalty` has an effect only with an annotation that carries TSL (GENCODE or Ensembl).

Run with:

```bash
majec_run_pipeline --config isoform_run.json \
    --annotation ann_annotations.pkl.gz --bams *.bam
```

---

## Output options

### Confidence metrics

`--output_confidence` computes per-transcript reliability metrics: assignment entropy, distinguishability from competing transcripts, junction support and discord between prior and EM estimates. It writes per-sample and cohort-level tables, the prior-adjustment reports and gene/TE group confidence: everything `majec_visualize` and the confidence modes of `majec_prepare_deseq2` need. `majec_build_db` does not need it.

| Flag | Requires | Adds |
|---|---|---|
| `--output_confidence` | | Per-sample `_transcript_metrics_SPARSE.tsv.gz`, `_high_confidence_counts.tsv.gz` and `_prior_adjustments.tsv.gz`; the cohort `_transcript_confidence_summary.tsv.gz`, `_prior_adjustment_summary.tsv` and gene/TE `_group_confidence_comprehensive.tsv.gz`. |
| `--verbose_output` | | Debugging detail: the prior-adjustment reports (as above), `_junction_completeness_stats.json` per sample, unique/multimapper count splits, and with `--output_confidence` the dense `_counts_with_confidence.tsv.gz` and `_distinguishability_detailed.tsv.gz` per sample. |
| `--calculate_group_confidence` | | Accepted for compatibility; group confidence is now part of `--output_confidence`. |
| `--analyze_competition` | `--output_confidence` | Competition-type summaries. |
| `--confidence_min_expression` | | Minimum count for a transcript to get metrics (default 1.0). |

See [Output Files](output_files.md#confidence-reports) for columns and [Algorithm Details](algorithm_details.md#confidence-metrics) for definitions.

### Light mode

`--light` writes only the count, TPM and junction-count tables and the run records. It switches off `--verbose_output`, `--output_confidence`, `--analyze_competition` and `--dump_em_classes` if they were given, and logs a warning. A run with none of those flags writes the same files, so `--light` mostly guards a configuration file against them.

The priors are still applied, so counts and TPM are the same as in a full run, and `majec_build_db` works on the result. Use it for large gene+TE runs where memory or time is tight. `--output_tpm`, `--te_coordinates` and caching work as usual.

### Debugging

`--dump_em_classes` writes each sample's EqCs and initial counts to `{prefix}_{sample}_em_classes.pkl` (see [Output Files](output_files.md#debugging-em-classes-_em_classespkl)).

---

## Long-read RNA-seq

Pass `--long_read` to quantify ONT (direct RNA, direct cDNA, PCR-cDNA) and PacBio (Iso-Seq / Kinnex HiFi) genome-aligned BAMs produced by `minimap2` or `pbmm2`. `--long_read` uses a dedicated BAM scanner, separate from the short-read scanner.

> **`--long_read` requires majec-core.** The long-read scanner is written in Rust and ships only in majec-core: install `majec[rust]`, or `pip install majec-core` into an existing install (including a bioconda one). There is no pure-Python long-read mode; without majec-core, `--long_read` stops at startup. See [Choosing a builder](installation.md#choosing-a-builder).

Key differences from short-read mode:
- **Single-end & read-name multiplicity:** forces single-end mode and derives read multiplicity across primary and secondary alignments by read name (no `NH` tag needed; keep secondary alignments in the BAM).
- **Long-read tolerances:** merges CIGAR blocks across indels `<= 20 bp` (`--lr_indel_merge`), snaps splice junctions within `±5 bp` (`--lr_junc_slop`), allows `±50 bp` outer 5′/3′ transcript-end overhang (`--lr_term_slop`), and infers strand per spliced read from `minimap2`'s `ts:A`/`XS:A` tags when `--strandedness 0` (disable with `--no_lr_ts_strand`).
- **Molecule-count TPM:** sets uniform effective length (`1,000 bp`) so `--output_tpm` writes exact CPM (`TPM = CPM`) rather than dividing full-length molecule counts by transcript length (override with `--mean_fragment_length` if desired).
- **Intron-free edit-count secondary filter:** `--lr_max_edit_diff` defaults to `3.0` under `--long_read` (pass `-1` to disable; `0` keeps exact ties only), pruning diverged secondary paralogs and processed pseudogenes emitted by `minimap2 --secondary=yes` across both 1 kb `HERVK` and 6 kb `L1HS` without penalizing splice introns, and skipping automatically when `de:f` is absent (`pbmm2`).
- **Passenger-TE overlap guard:** `--lr_te_min_frac` defaults to `0.25` under `--long_read`, suppressing long genic/intronic reads that graze short embedded TEs while keeping autonomous short (`Alu`) and full-length (`L1`/`HERV`) TE transcripts (`0` disables; no-op on gene-only annotations).
- **Zero-sort `O(1)`-RAM streaming:** if the BAM is grouped by read name (minimap2's raw output, header `SO:unsorted GO:query`, or `samtools sort -n`), MAJEC streams one read at a time in constant scan memory with exact count parity to coordinate-sorted BAMs.
- **pysam builder:** `--long_read` and `--derive_multiplicity on` require the compiled `majec-core` builder; the pure-Python builder stops with an error rather than silently ignoring them.

A recommended long-read run (ONT direct RNA or PacBio FLNC; change `--strandedness 1` to `--strandedness 0` for unstranded ONT cDNA — `--lr_te_min_frac 0.25` and `--lr_max_edit_diff 3.0` are already enabled by default):

```bash
majec_run_pipeline \
    --annotation ref/gencode_v44_rmsk_annotations.pkl.gz \
    --bams sample1.minimap2.qname.bam \
    --prefix results/lr_run \
    --long_read \
    --strandedness 1 \
    --use_junction_completeness \
    --use_subset_penalty \
    --output_tpm
```

For full-length, low-truncation protocols (direct RNA, PacBio Iso-Seq), adding `--lr_fsm_prefer` further restricts spliced reads to Full-Splice-Match isoforms when present. See [BAM Preparation — Long Reads](bam_preparation.md#long-reads-ont--pacbio), [Algorithm Details — Long-Read RNA-seq](algorithm_details.md#long-read-rna-seq), and [Long-Read Validation](long_read_validation.md) for alignment recipes and full benchmarks.

*(Deprecated: `--derive_multiplicity {auto,on,off}` and the short-read scanner's no-`NH` mode it controls still work in 0.3.0 but will be removed in 0.4.0. Use `--long_read` for all ONT and PacBio libraries.)*

---

## Utility tools

### `majec_calc_frag_len`: fragment-length statistics (deprecated)

**Deprecated, and removed in 0.4.0** along with `--frag_stats_dir`. On paired-end data the pipeline measures fragment lengths during the scan, in transcript coordinates, which is better than this tool's genomic template length on spliced libraries. Single-end data has nothing to measure (use `--mean_fragment_length`), and TPM from before 0.2.0 cannot be reproduced in 0.2.x/0.3.x, because counts and the effective-length model both changed. The tool samples intra-exonic read pairs with pysam and writes one `{BAM name without .bam}_cDNA_frag_stats.json` per BAM.

```bash
# From a file listing BAM paths (one per line)
majec_calc_frag_len -o frag_stats/ bam_list.txt

# Or pipe paths in
ls *.bam | majec_calc_frag_len -o frag_stats/
```

- `-n` sets the number of pairs sampled per BAM (default 1,000,000).
- `--burn_in_fraction` skips the start of each coordinate-sorted file (default 0.1).
- `-t` processes BAMs in parallel (default 4).
- `--min_frag_len` and `--max_frag_len` bound the lengths considered (defaults 50 and 1000).

### `majec_calc_thresholds`: cohort expression binning

Momentum acceleration groups transcripts into low, medium and high expression bins (see [Algorithm Details](algorithm_details.md#grouped-momentum-acceleration)). By default, each run computes the bin thresholds from its own samples and records them in `{prefix}_joint_binning_info.json`. To use the same thresholds across separate runs, precompute them from the whole cohort and pass the JSON to `--use_bins`. This tool runs featureCounts (Subread), which must be on your `PATH`.

```bash
majec_calc_thresholds \
    --bams *.bam \
    --gene_gtf gencode.v44.annotation.gtf \
    --te_gtf hg38_rmsk_TE.gtf \
    --output global_bins.json \
    --paired_end \
    --strandedness 2
```

`majec_calc_thresholds --strandedness` defaults to `2`, unlike the pipeline's `0`, so set it explicitly. `--use_bins` also accepts the `{prefix}_joint_binning_info.json` written by an earlier joint run, which carries the same `global_thresholds` key.

### `majec_add_norm_factors`: library-size normalization

`majec_add_norm_factors` adds size factors to a MAJEC database built with `majec_build_db`, which `majec_visualize` needs. See [Post-Quantification Workflows](post_quantification.md).

```bash
majec_add_norm_factors --db my_project.db
```

---

## Resources and HPC deployment

### Memory and time

Memory depends mainly on annotation size and on how many samples run in parallel.

- **Annotation size.** A gene+TE annotation (millions of loci) needs far more memory than a gene-only one (hundreds of thousands of transcripts).
- **Parallel samples.** Each parallel worker holds its own sample's data. Lowering `--threads` reduces peak memory, and runtime grows to match.

Starting points for a request:

| Analysis | Memory to request |
|---|---|
| Gene-only (GENCODE-scale) | 40–48 GB |
| Gene + TE (RepeatMasker-scale) | 64–96 GB |

- **Cache reuse.** Runs that reuse a cache skip the BAM scan and are much faster.
- **`--light`** reduces memory and time for large gene+TE runs.
- **Precompute time.** Annotation precompute takes a few minutes for gene+TE and needs modest memory.

### Single node

Give one thread per BAM:

```bash
N_BAMS=$(ls *.bam | wc -l)
majec_run_pipeline \
    --annotation ann_annotations.pkl.gz \
    --bams *.bam \
    --threads "$N_BAMS" \
    --paired_end --strandedness 2 \
    --use_cache \
    --prefix results/my_experiment
```

### SLURM: one joint job

The simplest cluster setup is one job that quantifies all samples:

```bash
#!/bin/bash
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00

majec_run_pipeline \
    --config isoform_run.json \
    --annotation /ref/ann_annotations.pkl.gz \
    --bams /data/project/*/Aligned.sortedByCoord.out.bam \
    --threads 12 \
    --prefix results/my_experiment
```

### SLURM array: one sample per task

For large cohorts, process each sample as an array task and merge afterwards:

```bash
#!/bin/bash
#SBATCH --array=1-100
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=01:00:00

SAMPLE_ID=$(printf "%03d" $SLURM_ARRAY_TASK_ID)
majec_run_pipeline \
    --config isoform_run.json \
    --annotation /ref/ann_annotations.pkl.gz \
    --bams /data/project/sample_${SAMPLE_ID}.bam \
    --threads 1 \
    --use_bins global_bins.json \
    --use_cache \
    --cache_dir cache/sample_${SAMPLE_ID} \
    --prefix results/sample_${SAMPLE_ID}
```

- **Rerunning.** Each task is independent, so failed samples are easy to rerun.
- **Same momentum bins.** `--use_bins` gives every task the same bins (see [`majec_calc_thresholds`](#majec_calc_thresholds-cohort-expression-binning)).
- **One cache directory per task.** Every task that writes a cache also updates `cache_metadata.json` in the cache directory, so concurrent writers should not share one.
- **Merging.** Every task writes a run manifest (and the junction-count table `majec_build_db` loads), with or without `--use_cache`. When all tasks finish, merge them into one database:

  ```bash
  majec_build_db --run_manifests results/sample_*_run_manifest.json --output_db my_project.db
  ```

- **Parameter sweeps.** Rerun against the existing caches with `--use_cache --read_only_cache`. Read-only jobs never write to the cache directory, so any number can share one.

---

## Migrating from 0.1.5

[CHANGELOG.md](../CHANGELOG.md) lists every change. For an existing workflow:

**Flags that no longer exist.**

- On the command line, they make the tool exit with `unrecognized arguments`.
- In a JSON `--config`, they are silently ignored.

| 0.1.5 flag | What to do |
|---|---|
| `majec_run_pipeline --use_subset_coverage_data` | Remove it. Coverage-based subset rescue has been replaced by exon containment, which is applied when EqCs are built. `--use_subset_penalty` and its parameters are unchanged. |
| `majec_run_pipeline --use_paired_rescue`, `--no_paired_rescue`, `--paired_rescue_decay` | Remove them. Paired-junction rescue (on by default in 0.1.5) has been replaced: junction evidence is now gathered during the BAM scan, and mates are intersected when EqCs are built. |
| `majec_precompute_annotations --generate_rescue_features`, `--genome_file_path` | Remove them. `{output}_subset_coverage_features.bed` is no longer written. |

**Other steps.**

- **Rebuild annotations.** Re-run `majec_precompute_annotations` with 0.3.0.
- **Rebuild caches.** 0.1.x caches are not reused. The first run with `--use_cache` rebuilds them. Don't add `--read_only_cache` to that run, or the new caches won't be saved.
- **External tools.** `majec_run_pipeline` no longer needs featureCounts, samtools or bedtools. `majec_calc_thresholds` still uses featureCounts; `majec_calc_frag_len` reads BAMs with pysam since 0.3.0.
- **Counting unit.** Paired-end counts are now fragments. In 0.1.5, each mate of a uniquely mapped pair counted separately, so unique counts on paired-end data are about half of 0.1.5's. Single-end data is unaffected. Quantify all samples of one analysis with the same version.
- **TPM.** On paired-end data, TPM now uses the measured fragment-length distribution by default. `--frag_stats_dir` still works in 0.3.0 but is deprecated (removed in 0.4.0), and it does not reproduce 0.1.5 TPM: counts and the length model both changed.
- **Sample names.** BAMs named only `Aligned.sortedByCoord.out.bam` are now named after their parent directory; in 0.1.5 they were all named `Aligned`. Update any `majec_build_db --metadata_file` accordingly.
- **Removed outputs.**
  - `_prior_adjustments.tsv.gz` no longer has the `territory_evidence_ratio` and `territory_confidence` columns.
  - `majec_build_db` no longer creates territory tables.
  - `majec_visualize` no longer draws territory coverage panels.
- **Threads.** Spare threads no longer speed up a single sample (see [Threads and memory](#threads-and-memory)). Size `--threads` to the number of BAMs.

**Unchanged:**

- output file names;
- TE subfamily IDs;
- `--te_coordinates`;
- the defaults of every option present in both versions.

---

## Parameter reference

### `majec_run_pipeline`

This table lists every option shown by `majec_run_pipeline --help` in 0.3.0.

**General**

| Option | Default | Description |
|---|---|---|
| `-h`, `--help` | | Show help and exit. |
| `--version` | | Print the MAJEC version and exit. |

**Required input/output**

| Option | Default | Description |
|---|---|---|
| `--annotation FILE` | required | Annotation file (`*_annotations.pkl.gz`) from `majec_precompute_annotations`. |
| `--bams BAM [BAM ...]` | required | Coordinate-sorted input BAMs. |
| `--prefix PREFIX` | `MAJEC_output` | Prefix for every output file. May include a directory. |

**Core settings**

| Option | Default | Description |
|---|---|---|
| `--strandedness {0,1,2}` | `0` | 0 = unstranded, 1 = stranded, 2 = reverse-stranded. |
| `--threads N` | `8` | Number of samples processed in parallel, capped at the number of BAMs. |
| `--paired_end` | off | Treat data as paired-end, and count fragments. |
| `--tempdir DIR` | output directory | Directory for the run's temporary files. A multi-sample run stages every sample here between its two stages: about 50 bytes per annotated feature per sample without `--use_cache` (roughly 350 MB per sample for a gene+TE annotation, more at high depth), much less with it. The run logs the estimate and warns if it exceeds the free space. |
| `--use_bins FILE` | | Expression-bin thresholds JSON from `majec_calc_thresholds`, or an earlier run's `_joint_binning_info.json`, used instead of computing them from this run's samples. |
| `--config FILE` | | JSON configuration file. Command-line options override it. |

**EM**

| Option | Default | Description |
|---|---|---|
| `--em_iterations N` | `150` | Maximum EM iterations. |
| `--momentum_start N` | `4` | Number of standard EM iterations before the momentum phase. Higher values let the data move estimates further from the prior-informed start (toward the winner-take-all maximum-likelihood solution); lower values keep them closer. See [algorithm_details.md](algorithm_details.md#what---momentum_start-controls). |
| `--momentum_scaling LOW MEDIUM HIGH` | `1.5 1.0 0.7` | Momentum scaling factors for the low, medium and high expression groups. |

**Long-read RNA-seq (`--long_read`; requires `majec-core`)**

Pass `--long_read` for ONT (direct RNA, direct cDNA, PCR-cDNA) and PacBio (Iso-Seq / Kinnex HiFi) genome-aligned BAMs. Short-read runs (without `--long_read`) use the completely separate short-read scanner with zero performance or output change. See [BAM Preparation — Long Reads](bam_preparation.md#long-reads-ont--pacbio) for recommended `minimap2` commands and the zero-sort streaming workflow (read-name-grouped BAMs, such as `minimap2`'s raw output), and [Long-Read Validation](long_read_validation.md) for benchmark evaluations.

| Option | Default | Description |
|---|---|---|
| `--long_read` | off | Enable the dedicated long-read BAM scanner. Forces single-end processing, derives read multiplicity from read names, and computes molecule-count TPM (`TPM = CPM`, uniform effective length unless overridden with `--mean_fragment_length` or `--frag_stats_dir`). |
| `--lr_junc_slop N` | `5` | Splice-junction snapping window and internal exon-boundary containment tolerance (bp). |
| `--lr_term_slop N` | `50` | Outer 5′/3′ transcript-end overhang tolerance (bp) for exon containment. |
| `--lr_indel_merge N` | `20` | Merge CIGAR aligned blocks across insertions and deletions up to this length (bp) before containment checks. |
| `--no_lr_ts_strand` | off | With `--long_read --strandedness 0`, disable per-read strand inference from `minimap2` `ts:A` / `XS:A` tags. |
| `--lr_fsm_prefer` | off | Prefer Full-Splice-Match transcripts when a spliced read's entire junction chain matches an annotated transcript (useful for full-length protocols such as direct RNA or Iso-Seq). |
| `--lr_max_edit_diff E` | `3.0` | **On by default under `--long_read`** (pass `-1` to disable; `0` keeps exact ties only). Keeps alignments whose intron-free effective edit count `E(a) = de_a · L_max + 0.2 · max(0, 0.90 · L_max − gc_len_a)` is within `E` of the read's best alignment (`L_max` = longest gap-compressed aligned length among the read's alignments). Insensitive across `2–5` on PacBio HiFi, ONT R10.4.1, ONT RNA004, and ONT R9.4.1; resolves both 6 kb `L1HS` and 1 kb `HERVK` paralogs, removes processed-pseudogene spillover (`FTL`/`FTLP3`) without raw-`AS` intron bias, adds zero scan overhead, and is skipped automatically with an info log notice when `de:f` is absent (`pbmm2`). |
| `--lr_max_de_diff D` | off | Optional additive filter on `minimap2`'s gap-compressed divergence rate (`de:f <= best_de + D`). Useful as a length-normalized alternative (pair with `--lr_max_edit_diff -1` to use rate filtering alone), though the default `--lr_max_edit_diff 3.0` is preferred because rate-based cutoffs dilute diagnostic SNPs on 6 kb `L1HS` loci by `1/L`. Skipped automatically if alignments lack `de:f` (`pbmm2`). |
| `--lr_te_min_frac F` | `0.25` | Minimum fraction of a read's merged aligned blocks overlapping a TE locus for that TE to remain a candidate (pass `0` to disable; no-op on gene-only annotations). Filters spurious overlaps from long genic/intronic reads brushing short embedded TEs while keeping autonomous short (`Alu`) and full-length (`L1`/`HERV`) TE transcripts. |
| `--derive_multiplicity {auto,on,off}` | `auto` | Deprecated (removed in 0.4.0). Short-read-path no-NH multiplicity derivation (`auto` switches on only if none of the first 10,000 mapped records carries `NH`). Ignored when `--long_read` is set (which always derives multiplicity by read name). |
| `--lr_score_ratio R` | `0` | Keep only alignments scoring within this fraction of the read's best `AS`; `0` keeps every reported alignment. Prefer `--lr_max_de_diff` over `--lr_score_ratio` for long reads. |
| `--lr_min_mapq Q` | off | MAPQ floor for reads that resolve as unique in derive / long-read mode. |

**Evidence priors and penalties**

| Option | Default | Description |
|---|---|---|
| `--junction_weight W` | `3.0` | Weight applied to junction evidence to form the additive junction boost. 0 disables boosts. |
| `--junction_decay_exponent E` | `1.0` | Exponent that down-weights junctions shared by several transcripts. |
| `--use_tsl_penalty` | off | Penalize transcripts by Transcript Support Level. Skipped with a warning if the annotation has no TSL. |
| `--tsl_penalty_values JSON` | see note | Override TSL penalty factors as a JSON string, for example `'{"1":1.0,"2":0.8}'`. Defaults: TSL1 1.0, TSL2 0.9, TSL3 0.7, TSL4 0.5, TSL5 0.3, NA 0.8. |
| `--use_junction_completeness` | off | Penalize transcripts whose junctions are unevenly or incompletely observed. |
| `--junction_completeness_min_score S` | `0.0001` | Floor for the completeness penalty, so no transcript is zeroed. |
| `--junction_completeness_overdispersion D` | `0.05` | Overdispersion of the junction-count variance model. |
| `--no_coverage_profile` | off | Disable the empirical per-sample coverage profile for junction completeness and subset penalties, reverting to the legacy model. |
| `--library_type {dT,polyA,random,none}` | unset | Library preparation; only required with `--no_coverage_profile --terminal_relax`. |
| `--terminal_relax` | off | Legacy parametric terminal relaxation (requires `--no_coverage_profile` and `--library_type`; superseded by the default empirical coverage profile). |
| `--terminal_recovery_rate R` | `2` | Steepness of the coverage-recovery curve for legacy terminal relaxation; higher is more lenient. |
| `--use_subset_penalty` | off | Penalize subset isoforms (whose junctions are contained in another isoform's) based on superset evidence. |
| `--subset_evidence_threshold F` | `1.25` | Factor on the evidence a subset isoform needs to avoid the penalty. |
| `--subset_penalty_min P` | `0.001` | Minimum (strongest) subset penalty factor. |
| `--subset_penalty_overdispersion D` | `0.1` | Overdispersion of the subset-penalty variance model. |

**Length scaling and TPM**

| Option | Default | Description |
|---|---|---|
| `--output_tpm` | off | Write TPM matrices. Effective lengths use the measured fragment-length distribution on paired-end data. |
| `--frag_stats_dir DIR` | | Deprecated (removed in 0.4.0). Override: per-sample fragment statistics from `majec_calc_frag_len` (truncated normal). |
| `--mean_fragment_length N` | | Override: one mean fragment length for all samples. Useful for single-end data. Mutually exclusive with `--frag_stats_dir`. |

**Confidence and output**

| Option | Default | Description |
|---|---|---|
| `--output_confidence` | off | Compute per-transcript confidence metrics and write the prior-adjustment reports and gene/TE group confidence (needed by `majec_visualize`). |
| `--confidence_min_expression C` | `1.0` | Minimum count for a transcript to get confidence metrics, and for a transcript to count as expressed in group metrics. |
| `--analyze_competition` | off | Summarize competition types across samples. Requires `--output_confidence`. |
| `--calculate_group_confidence` | off | Accepted for compatibility; part of `--output_confidence` since 0.3.0. |
| `--verbose_output` | off | Debugging detail: prior-adjustment and completeness reports, dense confidence tables and distinguishability details (with `--output_confidence`), and unique/multimapper count matrices. |
| `--dump_em_classes` | off | Save each sample's EqCs to a pickle, for debugging. |
| `--te_coordinates` | off | Write `{prefix}_TE_locus_coordinates.tsv`. |
| `--light` | off | Write only the count, TPM and junction-count tables and the run records; turns the optional outputs off. |

**Caching**

| Option | Default | Description |
|---|---|---|
| `--use_cache` | off | Use a valid cached scan if available; otherwise scan and save. |
| `--cache_dir DIR` | `pipeline_cache` | Cache directory. |
| `--rebuild_cache` | off | Rescan and overwrite caches even if valid. |
| `--read_only_cache` | off | Read caches but never write them. Use with `--use_cache`. |

### `majec_precompute_annotations`

| Option | Default | Description |
|---|---|---|
| `--gene_gtf FILE` | required | Gene annotation GTF (uncompressed). |
| `--te_gtf FILE` | | TE annotation GTF (optional). |
| `--output PREFIX` | `majec` | Output prefix. Writes `{PREFIX}_annotations.pkl.gz` and `{PREFIX}_annotations_summary.json`. |
| `--validate FILE` | | Check an existing annotation file against the GTFs given with `--gene_gtf`/`--te_gtf`. Exits 0 if they match, 1 if not. |
