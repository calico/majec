# Output Files

Every file `majec_run_pipeline` writes starts with `--prefix`. Per-sample files add the sample name: `{prefix}_{sample}_...`. Sample names come from the BAM file names (see [Usage Guide](usage_guide.md#sample-names)).

## Units

Counts are estimated numbers of **fragments** for paired-end data (each read pair counts once) and of **reads** for single-end data.

- **Fractional values.** The EM splits ambiguous fragments between transcripts, so counts are fractional.
- **Totals.** Each sample's counts sum to approximately the number of fragments assigned to equivalence classes (EqCs).
- **Difference from 0.1.5.** In 0.1.5, each mate of a uniquely mapped pair counted separately. Paired-end unique counts are therefore about half of 0.1.5's, so don't mix count matrices from the two versions.

TPM values sum to one million per sample.

## Overview

Three switches decide what a run writes beyond the counts. Counts and TPM are the same whichever you use.

- **No output flags**: the count, junction-count and (with `--output_tpm`) TPM tables and the run records. That is enough for `majec_build_db` and for `majec_prepare_deseq2 --confidence_mode none`.
- **`--output_confidence`**: adds what `majec_visualize` and the confidence modes of `majec_prepare_deseq2` need: per-sample confidence metrics, prior-adjustment reports and gene/TE group confidence.
- **`--verbose_output`**: adds debugging detail. It writes the prior-adjustment reports too, so it also makes the reports `majec_visualize` needs.
- **`--light`** turns every optional output off, whatever else is on the command line.

| File | Written when |
|---|---|
| `{prefix}_total_EM_counts.tsv` | always |
| `{prefix}_total_EM_aggregated_counts.tsv` | always |
| `{prefix}_junction_counts.tsv` | always |
| `{prefix}_sample_qc.tsv` | always (see [Sample QC](#sample-qc-_sample_qctsv)) |
| `{prefix}_total_EM_TPM.tsv`, `{prefix}_total_EM_aggregated_TPM.tsv` | `--output_tpm` |
| `{prefix}_TE_locus_coordinates.tsv` | `--te_coordinates` and a TE annotation |
| `{prefix}_pipeline.log`, `{prefix}_run_manifest.json`, `{prefix}_joint_binning_info.json` | always |
| `{prefix}_{sample}_prior_adjustments.tsv.gz`, `{prefix}_prior_adjustment_summary.tsv` | `--output_confidence` or `--verbose_output` |
| `{prefix}_{sample}_transcript_metrics_SPARSE.tsv.gz` | `--output_confidence` |
| `{prefix}_{sample}_high_confidence_counts.tsv.gz` | `--output_confidence` |
| `{prefix}_transcript_confidence_summary.tsv.gz` | `--output_confidence` |
| `{prefix}_group_confidence_comprehensive.tsv.gz`, `{prefix}_group_confidence_summary.json` | `--output_confidence` |
| `{prefix}_competition_summary.tsv`, `{prefix}_complex_competition_genes.tsv` | `--analyze_competition` (needs `--output_confidence`) |
| `{prefix}_{sample}_counts_with_confidence.tsv.gz`, `{prefix}_{sample}_distinguishability_detailed.tsv.gz` | `--output_confidence` + `--verbose_output` |
| `{prefix}_{sample}_isoform_discrimination_summary.tsv`, `{prefix}_{sample}_isoform_discrimination_detailed.tsv.gz` | `--output_confidence` + `--verbose_output` (per gene: isoforms, isoforms with unique junctions, discriminable isoform pairs) |
| `{prefix}_{sample}_junction_completeness_stats.json` | `--verbose_output` with `--use_junction_completeness` |
| `{prefix}_unique_mapper_EM_counts.tsv.gz`, `{prefix}_multimapper_EM_counts.tsv.gz` | `--verbose_output` |
| `{prefix}_{sample}_em_classes.pkl` | `--dump_em_classes` |

`--calculate_group_confidence` is still accepted, but group confidence is now part of `--output_confidence`.

---

## Count and TPM matrices

| File | Rows | Values |
|---|---|---|
| `_total_EM_counts.tsv` | Every transcript and TE locus in the annotation, including zeros | Final EM counts, rounded to 6 decimals |
| `_total_EM_TPM.tsv` | Same as above | TPM |
| `_total_EM_aggregated_counts.tsv` | Genes (by GTF `gene_id`), then TE subfamilies (`name:family:class`) | Sum of the counts of the group's transcripts or loci |
| `_total_EM_aggregated_TPM.tsv` | Same as above | Sum of the group's TPM |

All four are tab-separated. The first column is the feature ID, and there is one column per sample, in `--bams` order. Transcript and TE locus IDs are the `transcript_id` values from the GTFs.

**Unique/multimapper split** (`--verbose_output`). `_unique_mapper_EM_counts.tsv.gz` and `_multimapper_EM_counts.tsv.gz` have the same layout as `_total_EM_counts.tsv`. They split each final count into the part from uniquely mapped fragments (NH = 1, MAPQ ≥ 30) and the part from multimapping fragments; the two add up to approximately the total.

**TPM effective lengths.** On paired-end data, effective lengths use the fragment-length distribution measured during the BAM scan, unless `--frag_stats_dir` or `--mean_fragment_length` is given; single-end data uses annotated lengths. Two caveats:

- On 3′-biased poly(A) libraries, length correction over-corrects long transcripts.
- For TE loci, use counts rather than TPM: very short loci get inflated TPM.

See [Usage Guide](usage_guide.md#tpm-and-effective-lengths).

### Junction counts (`_junction_counts.tsv`)

Written by every run. Rows are the annotated junctions seen in at least one sample, columns the samples in `--bams` order. Each value is the junction count the priors used: once per fragment, weighted 1/NH, so a fragment with two reported alignments adds 0.5 at each and the two mates of a pair crossing the same junction add once. Without NH tags (multiplicity derived from read names) the counts are per alignment and unweighted. Values are rounded to 6 decimals.

The first column, `junction_id`, is the annotation's junction ID, `chrom:A-B:strand` in the GTF's 1-based coordinates: `A` is the end of the exon on the left (lower coordinate) and `B` the start of the exon on the right, whatever the strand. `majec_build_db` loads this file into its `junction_counts` and `transcript_junction_summary` tables.

### TE Subfamily Naming

TE counts are aggregated using a **`name:family:class`** composite identifier
(e.g. `AluYa5:Alu:SINE`, `L1HS:L1:LINE`), matching the TEtranscripts convention.
The composite ID disambiguates subfamily names that recur across classes. For
example, `MER121` exists in both the `TcMar` and `hAT` families, and a bare
subfamily name would merge the two into a single, incorrect row.

> **Note:** This naming is baked into the precomputed annotation, and 0.2.0
> annotation files are needed in any case. **Regenerate annotations with
> `majec_precompute_annotations`** if they were built with an older MAJEC
> version. The TE GTF must carry `family_id` and `class_id` attributes (as in
> the standard TEtranscripts `rmsk_TE.gtf`); loci lacking them fall back to the
> bare subfamily name.

### TE Locus Coordinates (`_TE_locus_coordinates.tsv`)

Written only when `--te_coordinates` is passed and the annotation includes a TE
GTF. It has one row per individual TE locus, so each quantified TE instance can
be mapped back to the genome. **This table is large**: one row per TE locus in
the annotation (~4.7M rows / ~260 MB for the hg38 rmsk annotation), so it is off
by default.

| Column | Description |
|:-------|:------------|
| `locus_id` | Individual TE locus ID; matches a row index in `_total_EM_counts.tsv` (e.g. `L1HS_dup1234`). |
| `chr` | Chromosome. |
| `start` | Locus start (1-based, inclusive; genomic bounds taken from the GTF). |
| `end` | Locus end (1-based, inclusive). |
| `strand` | `+` or `-`. |
| `subfamily` | The `name:family:class` subfamily this locus aggregates into; matches a row in `_total_EM_aggregated_counts.tsv`. |
| `genomic_context` | Where the locus sits relative to annotated genes: `exonic_sense`, `exonic_antisense`, `intronic_sense`, `intronic_antisense`, `near_gene_5kb` or `intergenic_gt5kb` (see [TE genomic context](#te-genomic-context)). |

Rows are sorted by `chr`, `start`, `end`. Join on `locus_id` to the locus-level
counts, or on `subfamily` to the aggregated counts. `majec_build_db` does not load
this file; the database holds the same coordinates and context in
`transcript_annotations`.

---

## Sample QC (`_sample_qc.tsv`)

Every run writes one row per sample saying what kind of library it is. It records how much of the library is spliced mRNA, unspliced pre-mRNA, possible genomic DNA (gDNA) or repeats, and whether the `--strandedness` setting fits. Nothing in it changes the counts.

**Why it exists.** TE share is a poor proxy for TE expression when libraries differ in composition. Pre-mRNA and gDNA both carry the TE copies that sit in introns and between genes. A library with more of either therefore shows more TE counts without any TE being derepressed. These meters let you see that before you interpret a global TE shift.

**MAJEC reports and never adjusts.** Real biology can move the same meters: derepressed intronic TEs add intronic reads and lower the spliced fraction. Whether to correct is your call.

### How reads are classified

During the BAM scan, a read that reaches a gene feature is counted as spliced or unspliced. A read that reaches no annotated feature is placed by its aligned blocks against gene bodies and gene exons:

| Class | Where the read lies | Typical sources |
|---|---|---|
| intronic sense | inside a gene body, on the gene's strand | pre-mRNA |
| intronic antisense | inside a gene body, on the opposite strand, off its exons | gDNA, antisense transcription |
| exonic antisense | on a gene exon, on the opposite strand | strand leak from abundant mRNA, antisense transcription, a wrong `--strandedness` |
| intergenic | outside every gene body | gDNA, unannotated transcription |

- **TE-free.** Reads on TE features are TE reads, not featureless ones. So the scan meters never contain TE reads, and TE share cannot feed back into the meters it is compared with.
- **Unstranded runs.** The read strand is unknown, so every intronic read counts as intronic sense and the antisense meters are NA.
- **Units.**
  - Short reads: one count per primary alignment; paired-end mates count separately.
  - Long reads: one count per read. MAJEC takes the primary alignment if it survived the secondary-alignment filters, else the best surviving one. A read rescued by an annotated secondary alignment is a gene read here, as it is in the counts.

**When the scan meters are NA.** They come from counters in the compiled builder's BAM scan, so they are NA in runs with the pure-Python builder, and the notices that need them are skipped.

The count meters (`te_pct_*`, `te_ctx_*`) come from the EM counts. They are filled whenever the annotation includes TEs.

### Columns

Library and scan totals:

| Column | Meaning |
|---|---|
| `sample`, `mode`, `strandedness` | Sample name; `short_read` or `long_read`; the run's `--strandedness` (0, 1 or 2) |
| `total_assigned_frags` | Fragments (long reads: reads) the EM assigned, to genes and every RepeatMasker feature |
| `gene_frags`, `te_frags_all`, `te_frags_canonical` | The part on genes, on every RepeatMasker feature, and on canonical TE classes (LINE, SINE, LTR, DNA, Retroposon, RC) |
| `n_primary_reads` | Mapped primary alignments in the BAM |
| `n_gene_assigned` | Scan reads on a gene (non-TE) feature |
| `n_no_feature` | Scan reads on no feature: the four classes above added up |

Splicing and pre-mRNA:

| Column | Meaning |
|---|---|
| `spliced_frac_non_te` | Spliced gene reads / (gene reads + intronic-sense reads). The main splice meter. |
| `gene_spliced_frac` | Spliced gene reads / gene reads. It is blind to fully intronic reads but independent of them, so the coupling notice uses it as a cross-check. |
| `intronic_non_te_sense_ratio` | Intronic-sense reads per gene read: the pre-mRNA meter. |
| `junctions_per_gene_frag` | Annotated junction counts (`_junction_counts.tsv`) per EM gene fragment. |
| `no_feature_pct`, `no_feature_to_gene_ratio` | `n_no_feature` as a percentage of `n_primary_reads`, and per gene read. |

Strand and gDNA. The first three are NA on unstranded runs:

| Column | Meaning |
|---|---|
| `intronic_antisense_ratio` | Intronic-antisense reads per gene read. |
| `intronic_antisense_to_sense` | Intronic antisense / intronic sense reads: the gDNA meter. gDNA is strand-symmetric, so it pushes this toward 1. |
| `exonic_antisense_ratio` | Exonic-antisense reads per gene read: the strandedness check. |
| `intergenic_non_te_ratio` | Intergenic reads per gene read. |

Repeat burden, from the EM counts:

| Column | Meaning |
|---|---|
| `te_pct_all` | Every RepeatMasker feature, as % of all assigned fragments: the usual whole-library TE share. |
| `te_pct_canonical` | Canonical TE classes, as % of gene + canonical-TE fragments. Structural RNAs, satellites and simple repeats cannot dilute it. The coupling notices use it. |
| `te_pct_LINE`, `te_pct_SINE`, `te_pct_LTR`, `te_pct_DNA` | Each class, over the same denominator as `te_pct_canonical`. |
| `te_pct_satellite`, `rmsk_structural_rna_pct`, `rmsk_simple_low_pct` | Satellites; structural RNAs (srpRNA/7SL, rRNA, tRNA, snRNA, scRNA); simple repeats and low-complexity sequence. Each is % of all assigned fragments. |
| `top_rmsk_subfamily`, `top_rmsk_share_of_repeats_pct` | The RepeatMasker subfamily with the most fragments, and its share of `te_frags_all`. A structural RNA here (often 7SL) means most repeat counts are not TEs. |

TE genomic context, with a TE annotation:

| Column | Meaning |
|---|---|
| `te_ctx_exonic_sense_pct`, `te_ctx_exonic_antisense_pct`, `te_ctx_intronic_sense_pct`, `te_ctx_intronic_antisense_pct`, `te_ctx_near_gene_pct`, `te_ctx_intergenic_pct` | Canonical TE fragments by the context of their locus (next section), as % of `te_frags_canonical`. The six add up to 100. |
| `te_intergenic_pct_of_lib` | Canonical TE fragments on loci more than 5 kb from any gene, as % of gene + canonical-TE fragments. |
| `intergenic_to_intronic_te_ratio` | Intergenic / intronic-sense canonical TE fragments. Pre-mRNA raises the intronic share; TEs expressed from their own promoters need not. |

### TE genomic context

Each TE locus is placed once, from the annotation, relative to annotated genes (TE features excluded). The first matching row applies:

| Context | The locus |
|---|---|
| `exonic_sense` | overlaps a gene exon on the same strand |
| `exonic_antisense` | overlaps a gene exon on the opposite strand only |
| `intronic_sense` | lies inside a gene body on the same strand, off its exons |
| `intronic_antisense` | lies inside a gene body on the opposite strand only |
| `near_gene_5kb` | lies within 5 kb of a gene body |
| `intergenic_gt5kb` | lies more than 5 kb from any gene |

Intronic TE counts rise and fall with pre-mRNA. Intergenic TE counts do not, unless the library carries gDNA. A TE shift that lives in intronic loci and moves with `intronic_non_te_sense_ratio` is a composition effect until shown otherwise.

### Reading the meters

Absolute values depend on the library prep, so compare samples within a batch first. Some reference points:

- **`exonic_antisense_ratio`.**
  - Correctly stranded libraries: about 0.005–0.03. Even a library with 71% gDNA reached only 0.36.
  - A library run with the opposite `--strandedness` gave 4.1.
  - An unstranded library run as stranded gave 0.90.
- **`intronic_antisense_to_sense`.**
  - It was calibrated on 40 stranded total-RNA libraries whose gDNA share (0.4–73%) was measured independently, from reads in gene deserts. Within that prep it ranked gDNA almost perfectly (Spearman 0.98).
  - Its gDNA-free baseline differs between preps: 0.03–0.05 in some, up to 0.12 in others.
  - Treat 0.20 as the level that signals gDNA in any prep. In the calibration set it was reached at about 20% gDNA.
  - Milder contamination shows as a within-batch outlier, not as a fixed value.
- **Long reads.** A direct-RNA library cannot contain gDNA, yet one had an antisense/sense ratio of 0.80. MAJEC therefore reads no gDNA from long-read antisense.
- **`intronic_non_te_sense_ratio`, `spliced_frac_non_te`.** There is no fixed good range. They move with nuclear RNA content, RNA integrity and total-RNA versus poly(A) selection. They matter when they differ between the groups you compare.

### Cohort notices

After writing the table, MAJEC checks the cohort and logs each notice as a warning starting `[Sample QC]`. The notices also go into the run manifest (`sample_qc_warnings`) and the database (`sample_qc_notices`).

| Code | Fires when | Means |
|---|---|---|
| `pre_mrna_te_coupling` | `te_pct_canonical` tracks `intronic_non_te_sense_ratio` across samples | TE share differences may be pre-mRNA. The notice is *corroborated* when `gene_spliced_frac` falls as TE share rises (r ≤ −0.30); otherwise the shared driver may be another composition difference. On unstranded runs gDNA cannot be ruled out. |
| `gdna_te_coupling` | stranded short reads: `te_pct_canonical` tracks `intronic_antisense_to_sense`, and some sample reaches 0.20 | TE share differences are likely gDNA carryover. This is checked before the pre-mRNA notice. |
| `te_antisense_coupling` | the same tracking, but no sample reaches 0.20 and there is no pre-mRNA coupling | Mild gDNA, or antisense transcription rising with TE derepression. These meters cannot tell them apart. When pre-mRNA coupling also holds, this becomes a caveat inside that notice instead. |
| `structural_rna_rmsk_dominance` | structural RNAs make up 25% or more of all RepeatMasker counts in a sample | Use `te_pct_canonical`, not `te_pct_all`. |
| `potential_gdna_or_strand_mismatch` | stranded short reads, per sample: `intronic_antisense_to_sense` ≥ 0.20, `intronic_antisense_ratio` ≥ 0.05, `intergenic_non_te_ratio` ≥ 0.15, and at least 50,000 intronic reads | Heavy gDNA (in calibration, about 20% or more) or a strandedness mismatch. |
| `possible_strandedness_mismatch` | stranded runs, per sample: `exonic_antisense_ratio` ≥ 0.50 with at least 10,000 classified reads | `--strandedness` is probably wrong for that sample, and its counts are not usable. |

**What "tracks" means.** Each coupling notice needs all of the following:

- at least 6 samples with both values;
- a TE-share spread of at least 1.5 points or 1.25-fold;
- Pearson r ≥ 0.70;
- r ≥ 0.50 after dropping any one sample, so a single outlier cannot raise it.

The gDNA reading also needs antisense/sense to vary by at least 0.02.

**Limits.**

- `majec_run_pipeline` does not know your groups. A coupling across conditions can be the biology you are studying; check whether it also holds within each group (below). `majec_prepare_deseq2` runs these checks for each comparison and arm (see [Post-Quantification](post_quantification.md#transposable-elements-and-tpm)).
- The gDNA levels come from one kit. gDNA below about 20% is not flagged.
- A single-sample run gets only the per-sample notices.

**Re-checking a subset.** The notices need only the table, so you can re-evaluate them for one group or after dropping samples:

```python
import pandas as pd
from majec.sample_qc import cohort_qc_warnings

qc = pd.read_csv("results/my_experiment_sample_qc.tsv", sep="\t")
vehicle = qc[qc["sample"].str.contains("DMSO")]
for notice in cohort_qc_warnings(vehicle, strandedness=2, long_read=False,
                                 out_path="vehicle samples"):
    print(notice["code"], notice["message"])
```

---

## Run records

### Pipeline log (`_pipeline.log`)

The log is everything printed to the console, with timestamps. It is overwritten on each run with the same prefix. In order, it records:

1. **Version banner.** For example `MAJEC version: 0.3.0`.
2. **EqC builder.**
   - With the compiled builder (majec-core): `EqC builder: Rust majec_core 0.3.0 (sha256 a0a66b9495f48f67)`, giving the majec-core version and the start of the binary's SHA-256.
   - With the pure-Python builder (pysam): a warning that the fallback is in use, gives the same results and scans roughly 6× slower.
3. **The full command line.**
4. **Run settings.**
   - Number of BAMs and threads, strandedness, paired-end mode and prefix.
   - Whether light mode is on.
   - With `--output_tpm`, which fragment-length source TPM will use.
5. **The annotation.** Transcript count, GTF names, creation date, TSL distribution and junction counts.
6. **Per-sample cache status.** `No cache found`, `Valid cache found`, `Cache invalidated due to <key> change`, or `Cache saved to <path>`.
7. **Per-sample scan summary.** With the compiled builder:

   ```
   [sample1] Rust BAM scan: 118,542,500 reads in 185.3s (640K/s)
   [sample1] Junction stats: 32,547,358 spliced reads — 21,181,789 refined (65.1%), 362,796 novel (1.1%), 9,029 incompatible (0.0%)
   [sample1] Containment stats: 49,014,677 assigned reads — 15,886,030 refined (32.4%), 28,407 incompatible (0.1%)
   [sample1] Pre-mRNA/gDNA QC: gene_spliced=32.5% (31,611,428/97,369,520), no_feature intronic_sense=10,442,162, intronic_antisense=1,153,270, exonic_antisense=821,506, intergenic=3,602,543
   [sample1] Fragment length: n=45,584,872, mean=214.2, sd=109.9, median=194, p90=321, p99=504
   [sample1]   capped at 1000bp: mean=212.1, sd=84.5 (56,466 longer, 608,379 unique-pair spans unplaceable in exons)
   [sample1] EqC builder complete: 507,793 unique classes (47,847,331 reads), 57,221 multi classes (1,352,936 reads), 163,451 transcripts with junction metrics
   ```

   - **Junction stats** show how spliced alignments fared:
     - *refined*: annotated-junction compatibility narrowed the candidate transcripts;
     - *novel*: none of the read's junctions is annotated;
     - *incompatible*: the junctions fit none of the read's exon-overlap candidates, so the junction filter was not applied to that read.
   - **Containment stats** show the same for exon containment (reads overhanging an exon boundary drop transcripts they don't fit).
   - **Pre-mRNA/gDNA QC** gives the scan counters behind the sample-QC table: the spliced share of gene reads, then the featureless reads by class (see [Sample QC](#how-reads-are-classified)).
   - Treat these percentages as rough diagnostics. Refinements are tallied per alignment, so on paired-end data they can exceed 100%.
   - **Fragment length** summarises the measured fragment-length distribution. The capped line limits it to 1,000 bp, the range Salmon and RSEM model. It is absent for single-end data.
   - The **EqC builder complete** line gives the number of unique and multimapping EqCs. Its "reads" are fragments for paired-end data.
   - **Pure-Python builder.** It logs `BAM scan complete` and the EqC summary, but not the junction, containment, QC and fragment-length lines.
   - **Long reads.** In long-read derive mode, a `Multiplicity derived by read name (no NH tag)` line reports how many reads were unique and how many multimapping.
8. **Priors.** Junction boosts, TSL penalties by level, the completeness model summary (terminal recovery, penalty severity) and subset penalty strategies.
9. **Momentum bins.** The low and high expression thresholds, or the file given to `--use_bins`.
10. **EM progress.** Iterations, convergence checks, `Converged after N iterations` and momentum statistics, for each sample.
11. **Effective lengths.** For each sample, the source used. For example: `Using measured fragment distribution (n=... pairs, mean=..., sd=..., ... bins) for effective lengths`. Otherwise, the fallback and why.
12. **Results.** Confidence summaries, the path of every output written, any sample-QC cohort notices (warnings starting `[Sample QC]`), and the total run time.

### Run manifest (`_run_manifest.json`)

The run manifest records what produced the run and indexes its files for `majec_build_db`. It is written on every run and lists only files the run actually wrote.

```json
{
    "run_prefix": "results/my_experiment",
    "majec_version": "0.3.0",
    "eqc_builder": {
        "builder": "rust (majec_core)",
        "majec_core_version": "0.3.0",
        "majec_core_binary": "/path/to/site-packages/majec_core/majec_core.abi3.so",
        "majec_core_sha256": "0cd4f94f..."
    },
    "run_timestamp_utc": "2026-11-25T21:10:44.170168+00:00",
    "annotation_file": "/abs/path/ann_annotations.pkl.gz",
    "samples": ["sample1", "sample2"],
    "outputs": {"light": false, "output_tpm": true, "output_confidence": true,
                "verbose_output": false, "te_coordinates": false, "use_cache": true},
    "junction_counts": "fragment_1/NH",
    "coverage_profile": {"enabled": true, "backend": "rust"},
    "arguments": { "...": "every majec_run_pipeline argument" },
    "cache_files": { "sample1": "/abs/path/pipeline_cache/sample1_<key>.pkl" },
    "summary_files": {
        "transcript_counts": ".../my_experiment_total_EM_counts.tsv",
        "transcript_tpm": ".../my_experiment_total_EM_TPM.tsv",
        "aggregated_counts": ".../my_experiment_total_EM_aggregated_counts.tsv",
        "aggregated_tpm": ".../my_experiment_total_EM_aggregated_TPM.tsv",
        "junction_counts": ".../my_experiment_junction_counts.tsv",
        "group_confidence": ".../my_experiment_group_confidence_comprehensive.tsv.gz",
        "transcript_confidence_summary": ".../my_experiment_transcript_confidence_summary.tsv.gz",
        "prior_adjustment_summary": ".../my_experiment_prior_adjustment_summary.tsv",
        "sample_qc": ".../my_experiment_sample_qc.tsv"
    },
    "per_sample_files": {
        "sample1": {
            "priors": ".../my_experiment_sample1_prior_adjustments.tsv.gz",
            "metrics_sparse": ".../my_experiment_sample1_transcript_metrics_SPARSE.tsv.gz",
            "high_confidence": ".../my_experiment_sample1_high_confidence_counts.tsv.gz"
        }
    },
    "sample_qc_warnings": [
        {"code": "pre_mrna_te_coupling", "metric": "intronic_non_te_sense_ratio",
         "n_samples": 10, "pearson_r": 0.9934, "loo_min_r": 0.9631,
         "splice_corroborated": true, "message": "Across 10 samples, canonical TE share ..."}
    ]
}
```

- **`majec_version` and `eqc_builder`** record what produced the run. With the pure-Python builder, `eqc_builder` is `{"builder": "python (pysam fallback)", "pysam_version": "..."}`.
- **`samples`** lists the samples in `--bams` order; `majec_build_db` takes the sample list from here.
- **`outputs`** records the output switches, and **`arguments`** every argument of the run. `majec_build_db` copies both into its `run_info` table.
- **`junction_counts`** names the rule behind the junction counts (`fragment_1/NH`, per fragment and weighted 1/NH).
- **`coverage_profile`** records whether empirical coverage-profile priors ran (`enabled`) and which backend executed them (`backend`: `"rust"` or `"python"`; `"legacy"` when `--no_coverage_profile` is set, `"none"` when neither completeness nor subset penalties ran).
- **`summary_files`** and **`per_sample_files`** list only files that exist. A sample with no per-sample files is left out of `per_sample_files`. Paths are absolute.
- **`sample_qc_warnings`** holds the [sample-QC cohort notices](#cohort-notices), or an empty list. Each has a `code`, a `message` and the numbers behind it. `majec_build_db` stores them in its `sample_qc_notices` table.
- **`cache_files`** lists the sample caches when `--use_cache` was used. `majec_build_db` reads them only for runs from MAJEC before 0.3.0, which wrote no junction-count table.

### Momentum binning (`_joint_binning_info.json`)

This file holds the expression thresholds used to group transcripts for momentum acceleration (`global_thresholds.low_threshold` and `high_threshold`, the 25th and 75th percentiles across samples), together with the samples processed and the EM settings. It can be passed to `--use_bins` in a later run.

---

## Prior reports

### Priors & Penalties Report (`_prior_adjustments.tsv.gz`)

Written per sample with `--output_confidence` or `--verbose_output`. This is a detailed log of every adjustment made to a transcript's initial count before the EM, showing the effect of each penalty and boost.

- **Rows:** transcripts with a non-zero initial count, indexed by transcript ID.
- **Columns:** they appear only for the models that ran:
  - TSL columns need `--use_tsl_penalty`;
  - completeness columns need `--use_junction_completeness`;
  - subset columns need `--use_subset_penalty`.
- **No territory columns.** The 0.1.5 `territory_evidence_ratio` and `territory_confidence` columns no longer exist.

**Counts and boosts**

| Column | Description |
|:--|:--|
| `initial_count` | Count from uniquely mapped fragments before any adjustment. A fragment compatible with *k* transcripts contributes 1/*k* to each. |
| `raw_junction_evidence` | Junction evidence before `--junction_weight`: junction reads, each down-weighted by how many transcripts share the junction (`--junction_decay_exponent`). |
| `junction_weight` | The `--junction_weight` used. |
| `junction_boost` | Additive boost: `raw_junction_evidence × junction_weight`. |
| `post_junction_count` | Count after the junction boost. |

**TSL** (`--use_tsl_penalty`)

| Column | Description |
|:--|:--|
| `tsl` | Transcript Support Level from the annotation (`1`–`5` or `NA`). |
| `tsl_penalty` | Multiplicative factor for that level. It is 1.0 when TSL penalties are off. |

**Junction completeness** (`--use_junction_completeness`)

| Column | Description |
|:--|:--|
| `n_expected_junctions` / `n_observed_junctions` | Annotated junctions of the transcript, and how many were seen in the data. |
| `junction_observation_rate` | `n_observed_junctions / n_expected_junctions`. |
| `completeness_penalty` | Multiplicative factor (0–1); below 1.0 means some junctions were missing or under-covered. It is 1.0 when the model is off. |
| `completeness_model` | How the expectation was set. With the empirical coverage profile (the default): `profile_median`, `RMS` (very uneven coverage) or `no_junctions`. With `--no_coverage_profile` (legacy model): `median`, `median_with_competition` (alternative splice sites raised the expectation), `RMS`, `terminal_recovery_<library_type>` (terminal relaxation applied), `simple_complete`, `single_exon`, `no_junctions`, `no_data`, `none`. |
| `terminal_recovery_used` | True if terminal relaxation was applied (legacy model only; always False with the coverage profile). |
| `recovery_point` | Junction index (5′→3′) where coverage recovers from terminal drop-off; -1 if none. |
| `RMS_used` | True if the root-mean-square junction coverage replaced the median as the expectation. |
| `median_coverage` | The junction coverage used as the expectation. |
| `z_score` | Combined z-score of the worst-covered junctions. |
| `worst_junction_position` | Index (5′→3′) of the worst-covered junction; -1 if none. |
| `n_worst_junctions` | Number of worst junctions considered (up to 3). |
| `worst_junction_positions`, `worst_junction_counts`, `worst_junction_z_scores` | Comma-separated positions, read counts and z-scores of those junctions. |
| `worst_expected_vs_actual` | Comma-separated `actual/expected` read counts for those junctions. |
| `pure_median_1pct` | True if a junction had under 1% of the median coverage. |
| `used_splice_competition`, `n_competing_junctions` | Whether competing splice sites informed the expectation, and how many of the transcript's junctions have competitors. |
| `post_completeness_count` | Count after the completeness penalty. |

**Subset isoforms** (`--use_subset_penalty`)

| Column | Description |
|:--|:--|
| `is_subset` | True if the transcript's junction chain is contained in another isoform's. |
| `original_subset_penalty` | Factor (0–1) from the subset model, based on the subset's junction evidence relative to its superset partners. |
| `subset_z_score` | z-score behind `original_subset_penalty`; `inf` / `-inf` when the supersets predict no shared reads and some / none are observed. |
| `adjusted_subset_penalty` | Final factor for subset isoforms. It equals `original_subset_penalty` when there was no completeness penalty; otherwise it is the two combined as (min(*a*, *b*) + *a*·*b*) / 2, applied in place of the completeness penalty. |
| `penalty_combination_strategy` | `comb_completeness_subset` or `subset_only`. |

**Summary**

| Column | Description |
|:--|:--|
| `final_count` | Count after every boost and penalty: the prior that starts the EM. |
| `total_penalty` | Product of `tsl_penalty`, `completeness_penalty` and `subset_penalty`. |
| `subset_penalty` | The factor the subset step multiplied the count by: `adjusted_subset_penalty / completeness_penalty` for subset isoforms (the subset step replaces the completeness penalty with the combined one), 1.0 otherwise. With TSL penalties off, `final_count` = `post_completeness_count` × `subset_penalty`. |
| `total_prior_adjustment` | `final_count / initial_count`. Above 1.0, the transcript was boosted overall; below 1.0, penalized overall. |
| `had_junction_boost` | `junction_boost > 0`. |
| `had_penalty` | `total_penalty < 1`. |
| `penalty_types` | Underscore-joined list of the penalties below 1.0 among `tsl`, `completeness` and `subset` (for example `tsl_completeness`), or `none`. |

### Prior adjustment summary (`_prior_adjustment_summary.tsv`)

Written with `--output_confidence` or `--verbose_output`, one row per sample:

- `sample`
- `transcripts_total`, `transcripts_with_reads`, `transcripts_boosted`, `transcripts_penalized`
- `tsl_penalties`, `completeness_penalties`, `subset_penalties` (transcripts whose factor is below 1.0)
- `total_initial_reads`, `total_final_reads`
- `median_boost`, `median_penalty`

The file holds one row per sample and is rewritten on each run with the same prefix.

### Junction completeness statistics (`_junction_completeness_stats.json`)

Written per sample with `--verbose_output` and `--use_junction_completeness`. It holds transcript counts from the completeness model:

- `complete`, `partial`, `none`, `single_exon`
- `mild_penalty`, `moderate_penalty`, `severe_penalty`
- `simple_complete`, `complex_analyzed`, `terminal_recovery_used`, `pure_median_1pct`
- `splice_competition_used` and `rms_used`, when they occur
- `profile_n_cal` (calibration transcripts the coverage profile was fitted on) and `profile_used_fallback` (true if fewer than 20, so the profile is flat), with the coverage profile

---

## Confidence reports

These need `--output_confidence`. Metrics are computed for transcripts with a final count of at least `--confidence_min_expression` (default 1.0). See [Algorithm Details](algorithm_details.md#confidence-metrics) for the definitions.

### Transcript metrics (`_transcript_metrics_SPARSE.tsv.gz`)

One file per sample, with one row per transcript that has a non-zero count. This is the file `majec_build_db` loads. It has the columns described under [Transcript Confidence Report](#transcript-confidence-report-_counts_with_confidencetsvgz), plus:

| Column | Description |
|:--|:--|
| `ambiguous_fraction_distinguishability` | Distinguishability within the shared (ambiguous) part of the count only. It is 1.0 for transcripts with no shared reads. |
| `abs_inter_dist` | Holistic score (0–1) for distinguishability from **other genes**: `(1 − shared_read_fraction) + shared_read_fraction × ambiguous_fraction_abs_inter_dist`. Low = a near "dead heat" with another gene. |

### Transcript Confidence Report (`_counts_with_confidence.tsv.gz`)

One file per sample, written with `--output_confidence` and `--verbose_output`. It has one row per transcript in the annotation, sorted by count. Transcripts that are not expressed get placeholder values: `distinguishability_score` -1, and `competition_type` / `overall_confidence` set to `not_expressed`.

**Key columns**

| Column | Description | Interpretation |
|:--|:--|:--|
| **`count`** | Final count for the sample. | Primary expression estimate. |
| **`distinguishability_score`** | Holistic reliability (0–1): `(1 − shared_read_fraction) + shared_read_fraction × ambiguous_fraction_distinguishability`. | ~1.0: reliable. Below 0.5: ambiguous. -1: not computed. |
| **`strong_evidence_fraction`** | Fraction of the count from unambiguous evidence: unique fragments, unique multimapper classes and dominant shares of shared classes. | High = anchored by solid evidence. |
| **`shared_read_fraction`** | Fraction of the count from shared (ambiguous) classes. | High = heavy reliance on the EM. |
| **`inter_gene_competition_frac`** | Fraction of competing weight that comes from **other genes**. | High = warning flag for paralog or pseudogene contamination. |
| `intra_gene_competition_frac` | Fraction of competing weight from isoforms of the same gene. | High = isoform complexity rather than contamination. |
| **`hardest_competitor_gene`** | Gene (or TE subfamily) of the strongest competitor. | Pinpoints the locus causing ambiguity. |
| `competition_type` | Relation to the strongest competitor: `unique`, `intra-genic`, `inter-genic`, `gene-to-TE`, `TE-to-gene`, `intra-TE`, `inter-TE`. | |
| `has_unique_junction_support` | True if at least one observed splice junction belongs to this transcript alone in the annotation. | Strong independent evidence for the transcript. |
| `overall_confidence` | Category: `gold_standard`, `good`, `medium` or `low`. It combines `confidence_score`, distinguishability, unique junction support and `shared_read_fraction`. | Quick filter. |

**Assignment entropy**

| Column | Description |
|:--|:--|
| `entropy` | Shannon entropy (bits) of where the transcript's reads came from (classes); `inf` when the transcript has no read sources (`n_sources` 0), NULL in the database. |
| `confidence_score` | `1 / (1 + entropy)`; 1.0 = all reads from one source. |
| `normalized_entropy` | Entropy divided by its maximum for the number of sources. |
| `n_sources` | Number of classes contributing reads. |
| `unique_fraction` | Fraction of the count from fragments unique to this transcript. |
| `unique_multimapper_fraction` | Fraction from multimapping fragments whose class contains only this transcript. |
| `total_count` | Count used for these metrics. |

**Competition**

| Column | Description |
|:--|:--|
| `n_competitive_classes` | Shared classes the transcript appears in. |
| `n_unique_competitors` | Distinct transcripts it shares classes with. |
| `min_distinguishability` | Weighted mean of the smallest allocation gap to any competitor. |
| `hardest_competitor` | Strongest competing transcript (its transcript ID). |
| `hardest_competitor_weight_frac` | Share of competing weight held by the hardest competitor. |
| `ambiguous_fraction_abs_inter_dist` | Distinguishability from other genes within the shared part of the count. |
| `dominant_reads`, `dominant_fraction` | Reads credited from shared classes in which this transcript takes more than half the allocation (scaled by how far above half), and that as a fraction of `count`. |

**Junctions and discord**

| Column | Description |
|:--|:--|
| `junction_evidence_fraction` | Junction reads relative to the count (can exceed 1). |
| `junction_confidence_category` | `unique_junction_validated`, `specific_shared_junctions`, `ambiguous_shared_junctions` or `no_junctions`. |
| `discord_score` | 0–4. How far the EM moved the count down from its prior. 0 = no reduction; higher = the EM took reads away from a transcript the priors supported. |

### High-confidence subset (`_high_confidence_counts.tsv.gz`)

One file per sample, with the same columns as `_transcript_metrics_SPARSE.tsv.gz`. Rows are the expressed transcripts with `confidence_score` > 0.8, `distinguishability_score` > 0.8, **or** unique junction support. If none qualify, the file falls back to transcripts with count > 10, and the log warns.

### Distinguishability details (`_distinguishability_detailed.tsv.gz`)

One file per sample, written with `--output_confidence` and `--verbose_output`. It has one row per expressed transcript with distinguishability data, sorted by count. Columns:

- `distinguishability_score`: here, the score within the shared part only, before the holistic combination;
- `min_distinguishability`, `ambiguous_fraction_abs_inter_dist`
- `n_competitive_classes`, `n_unique_competitors`
- `hardest_competitor`, `hardest_competitor_gene`, `strongest_external_competitor_gene`, `hardest_competitor_weight_frac`
- `intra_gene_competition_frac`, `inter_gene_competition_frac`, `competition_type`
- `my_gene` (the transcript's own gene or TE subfamily), `transcript_type` (`gene` or `TE`)
- `dominant_reads`, `count`

### Transcript Confidence Summary (`_transcript_confidence_summary.tsv.gz`)

Consolidates key confidence metrics from all samples into a single wide-format matrix, for cohort-level quality control and cross-sample comparison.

- **Rows:** transcripts expressed in at least one sample.
- **Columns:** four per sample:
  - `{sample}_count`;
  - `{sample}_confidence`: `confidence_score`;
  - `{sample}_distinguishability`: holistic `distinguishability_score`;
  - `{sample}_junction_support`: 1.0 = unique junction support, 0.5–0.9 = mostly specific shared junctions, 0.25 = ambiguous shared junctions, 0 = none.

### Group Confidence Report (`_group_confidence_comprehensive.tsv.gz`)

Metrics aggregated to genes and TE subfamilies, written with `--output_confidence`.

- **Rows:** one per sample and group (long format).
- **Expressed:** a transcript counts as expressed if its count is at least `--confidence_min_expression`.
- **Companion file:** `_group_confidence_summary.json` records the number of gene and TE groups and the parameters used.

| Column | Description | Interpretation |
|:--|:--|:--|
| `sample` | Sample name. | |
| **`group_id`** | Gene ID or TE subfamily. | |
| `group_type` | `gene` or `te`. | |
| **`aggregated_count`** | Sum of the group's transcript counts. | Total expression estimate. |
| **`holistic_group_distinguishability`** | Expression-weighted reliability for the whole group, from internal and external ambiguity. | ~1.0: easy to quantify. Below 0.5: high ambiguity. |
| **`inter_group_competition`** | Expression-weighted fraction of ambiguity coming from other groups. | Above 0.5: contamination problem (paralogs). Below 0.5: isoform complexity. |
| **`holistic_group_external_distinguishability`** | Score (0–1) combining total ambiguity with its external source. | Single actionable score for filtering or variance weighting. 1.0 = reliable; 0.0 = unreliable due to external conflict. |
| `intra_group_competition` | Expression-weighted fraction of ambiguity from within the group. | |
| `ambiguous_fraction_group_distinguishability`, `ambiguous_fraction_external_distinguishability` | The two distinguishability scores above, restricted to the shared part of the count. | |
| `main_external_competitor` | Most significant expression-weighted external competitor. | Pinpoints the gene causing inter-group ambiguity. |
| `n_expressed_transcripts` / `n_total_transcripts` | Expressed and annotated transcripts (or loci) in the group. | Isoform usage complexity. |
| `dominant_transcript`, `dominant_fraction` | Most highly expressed member and its share of the group. | Above 0.8: one member dominates. About 1/n: spread evenly. |
| `is_dominated` | `dominant_fraction > 0.5`. | |
| `effective_copies` | Effective number of expressed members, 2^(entropy of the expression shares). | |
| `gini_coefficient` | Inequality of expression across expressed members. | |
| `strong_evidence_fraction` | `weighted_unique_fraction + weighted_dominant_reads_fraction`. | Proportion anchored by unambiguous evidence. |
| `weighted_unique_fraction`, `weighted_dominant_reads_fraction`, `weighted_shared_fraction` | Expression-weighted transcript fractions. | |
| `weighted_confidence`, `high_conf_fraction` | Expression-weighted `confidence_score`, and the weighted share of members with `confidence_score` > 0.8. | |
| `has_junction_validation` | True if any expressed member has unique junction support. | |

### Competition analysis (`_competition_summary.tsv`, `_complex_competition_genes.tsv`)

Written with `--analyze_competition`.

- **`_competition_summary.tsv`** gives the mean, median, standard deviation and count of distinguishability for each `competition_type`, pooled across samples.
- **`_complex_competition_genes.tsv`** lists genes with more than 10 transcript-sample competition records. It has one column per competition type, sorted by intra-genic competition.

---

## Debugging: EM classes (`_em_classes.pkl`)

Written per sample with `--dump_em_classes`. It is a Python pickle of a dictionary, with transcript IDs decoded to strings:

| Key | Contents |
|:--|:--|
| `sample_name` | Sample name. |
| `unique_mapper_groups` | Unique EqCs: tuple of transcript IDs → fragment count. |
| `multimapper_classes` | Multimapping EqCs: frozenset of transcript IDs → fragment count. |
| `initial_unique_counts`, `initial_multimapper_counts` | Initial per-transcript counts. |
| `boosted_unique_counts` | Unique counts after the priors. |
| `junction_evidence`, `junction_boosted_transcripts` | Junction evidence per transcript, and the transcripts it boosted. |
| `global_expression_thresholds` | Momentum bin thresholds. |

```python
import pickle
with open("results/my_experiment_sample1_em_classes.pkl", "rb") as f:
    classes = pickle.load(f)
```

---

## Other files

**Annotation precompute.** `majec_precompute_annotations --output PREFIX` writes:

- `{PREFIX}_annotations.pkl.gz`: the annotation used by `--annotation`;
- `{PREFIX}_annotations_summary.json`: source GTF paths and checksums, creation date, transcript, gene, TE and junction counts, TSL distribution, and per-transcript junction statistics.

It no longer writes `_subset_coverage_features.bed`.

**Cache directory** (`--cache_dir`, default `pipeline_cache`):

- `{sample}_{key}.pkl` per sample: the EqCs, junction counts and measured fragment-length histogram from the BAM scan (a Python pickle: load only caches you trust);
- `cache_metadata.json`: what each cache was built from.

Caches can be deleted at any time; they are rebuilt on the next `--use_cache` run. See [Usage Guide](usage_guide.md#caching).
