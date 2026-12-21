# Changelog

All notable changes to MAJEC are listed here. Version numbers follow the `majec` package on PyPI.

## 0.3.0

### Highlights

0.3.0 builds directly on 0.2.0 (folding in the unreleased 0.2.1 fixes and performance overhaul alongside empirical coverage-profile junction priors). It changes counts on most runs; to reproduce 0.2.0 numbers, use 0.2.0. It is also roughly twice as fast with about half the peak memory. Details are under Changed behaviour, Performance and Fixes. The white paper's benchmarks, rerun on 0.3.0, are summarised in its [Results with 0.3.0](docs/whitepaper.md#results-with-030) note.

- **Dedicated long-read RNA-seq mode (`--long_read`). Requires `majec-core 0.3.0`, the compiled Rust builder; there is no pure-Python long-read mode, and without majec-core `--long_read` stops with an install hint.** Quantifies ONT (direct RNA, direct cDNA, PCR-cDNA) and PacBio (Iso-Seq / Kinnex HiFi) reads with its own BAM scanner, separate from the short-read scanner. Adds CIGAR indel block merging (`--lr_indel_merge 20`), `±5 bp` fuzzy splice-junction snapping (`--lr_junc_slop 5`) with post-filter `1/NH` junction tallying, asymmetric outer-end vs internal exon containment (`--lr_term_slop 50`), automatic `ts:A`/`XS:A` splice-motif strand inference for unstranded cDNA (with unstranded fallback), molecule-count TPM (`TPM = CPM` for full-length reads), optional Full-Splice-Match preference (`--lr_fsm_prefer`), intron-free edit-count secondary filtering (`--lr_max_edit_diff`, default `3.0`, pass `-1` to disable) and optional gap-compressed divergence filtering (`--lr_max_de_diff`), read-in-TE overlap fraction guarding (`--lr_te_min_frac`, default `0.25`, preventing long genic/intronic reads from spraying onto short embedded TEs while preserving autonomous TEs), and a dual-backend BAM scanner (constant-memory streaming for BAMs grouped by read name, i.e. minimap2's raw `SO:unsorted GO:query` output or `samtools sort -n`, plus a compact buffer for coordinate-sorted BAMs, with bit-identical output from both). The secondary filters compare every alignment of a read, including ones on unannotated loci. See [docs/long_read_validation.md](docs/long_read_validation.md) for full benchmarks.
- **Empirical per-sample coverage-profile junction priors (on by default).** Replaces parametric `--terminal_relax` (and removes the need to specify `--library_type`) with a separable coverage profile `f(u) · h5(d5) · h3(d3)` fitted directly from each sample's clean multi-junction calibration transcripts (`n_cal >= 20`, falling back to flat expectations below 20), paired with score-sorted completeness and profile-aware subset penalties. Improves accuracy across 5′-biased, 3′-biased, uniform, and real short-read libraries without hurting TE false positives. Pass `--no_coverage_profile` to revert to the legacy model.
- **Nearly twice as fast, with about half the memory** (see Performance): full-depth LongBench (8 libraries, `--output_confidence`) in 5.2 minutes instead of 10.0 with 0.2.0 on the same exclusive node (1.9×), peak tree PSS 11.2 GB instead of 22.8 (−51%). The BAM scan is unchanged; the work after it is 4.8× faster. The coverage-profile priors run in Rust in 0.15–0.4 s per sample; on the TE benchmark's gene+TE library they take 0.16 s, where 0.2.0's completeness and subset penalties took about 11 s.
- **Library QC on every run** (`{prefix}_sample_qc.tsv`; see Added). Reports how spliced each library is, how much pre-mRNA and possible gDNA it carries, and its TE share by class and genomic context, and warns when a cohort's TE share tracks pre-mRNA or gDNA rather than derepression. `majec_build_db` carries it, and `majec_prepare_deseq2` checks each comparison with it. It only reports: the counts do not depend on it.
- **Junction evidence is counted once per fragment, weighted 1/NH**, instead of once per alignment record. Overlapping mates no longer count a junction twice, and a multimapping read no longer adds a full count at every locus.
- **Runs with and without `--light` now give the same counts.** Until now, runs without `--light` applied subset and TSL penalties to fewer transcripts. Both now behave like `--light`, so counts from runs without `--light` differ slightly from 0.2.0 (0.2–1.2% of values on SG-NEx); `--light` runs are unaffected by this change.
- **Splice competition now applies where legacy terminal recovery fires** (`--no_coverage_profile --use_junction_completeness --terminal_relax`; a bug in 0.2.0 and earlier, and handled natively by the default empirical profile).
- **Transcript lengths are no longer one base short per exon** (every release; TPM only, counts unchanged). Annotations from earlier versions are corrected when loaded.
- **`majec_build_db` stores missing values as NULL**, not as empty text that SQL counted as 0 in averages and sorted above every number in comparisons. Rebuild existing databases.

### Performance

The architectural speedups (CoW fork sharing, CSR structures, pre-encoded EM, flat confidence arrays) leave counts and TPM unchanged; confidence metrics agree to rounding (~1e-13 relative). The Rust prior kernels and their NumPy fallback give bit-identical priors.

- **Zero-copy Rust CSR kernels for junction priors (`majec-core 0.3.0`).** Static annotation junction graphs are packed once pre-fork into CoW-shared CSR arrays (no annotation rebuild or cache invalidation). Profile fitting, junction completeness and subset penalties run zero-copy in Rust via `PyBuffer`: 0.15–0.4 s per sample on the benchmark annotations (0.16 s on the TE benchmark's gene+TE library, where 0.2.0's completeness and subset penalties took about 11 s). Runs with `--output_confidence` or `--verbose_output` use the same kernels and take the per-transcript details for the prior reports from them. Without `majec-core` 0.3.0 they run in NumPy instead. The Rust kernels repeat the NumPy implementation's arithmetic operation for operation, so the two give bit-identical priors (tested on every pull request), and they check their inputs, raising `ValueError` on malformed arrays.
- **Nearly twice as fast as 0.2.0 with half the peak memory.** Full-depth LongBench (8 samples, 253k transcripts, fresh scan, `--output_confidence`; one exclusive node, ABBA order, two runs of each version): 10.0 to 5.2 minutes (1.9×). The BAM scans take as long as before; everything after the last scan (priors, EM, confidence, outputs) drops from 5.9 to 1.2 minutes (4.8×). Peak physical memory of the whole process tree (shared pages counted once) drops from 22.8 to 11.2 GB (−51%).
- **Single-sample speedup.** One SG-NEx library (`--light`, one exclusive node, ABBA order): 237 to 165 s (−30%; post-scan work 82 to 17 s, 4.8×), peak RSS 2.24 to 1.79 GB (−20%).
- **Priors, EM and confidence architecture:**
  - Subset and completeness penalties on flat CSR arrays without millions of per-element pandas or dict lookups.
  - Assignment entropy, distinguishability and group confidence on flat arrays instead of nested per-sample dictionaries.
  - The EM runs on pre-encoded equivalence classes.
  - No `multiprocessing.Manager`: stage-1 results reach stage 2 through a temporary directory, and static annotation data is built once and shared with the workers copy-on-write (`fork`, requested explicitly on Linux).
  - Per-sample confidence files and group confidence are written inside the EM workers.
  - Runs with one BAM, or with `--use_bins`, use a single pool.
- **`majec_build_db` memory:** 13.3 to 8.8 GB on a gene+TE annotation, with smaller database files.
- The harmless `OSError: [Errno 16] ... .nfs` traceback printed at exit on NFS filesystems is gone (it came from the removed `multiprocessing.Manager`).
- Multi-sample runs no longer fail when `TMPDIR` is a long path. The removed `multiprocessing.Manager` opened a Unix socket in `TMPDIR`, and those paths are limited to 108 characters, so a long `TMPDIR` stopped 0.2.0 within seconds with `OSError: AF_UNIX path too long`.

### Changed behaviour

- **Empirical per-sample coverage profile is on by default** whenever `--use_junction_completeness` or `--use_subset_penalty` is enabled.
  - Fits a separable relative-coverage model `g(u, d5, d3) = f(u) · h5(d5) · h3(d3)` per sample from clean multi-junction calibration transcripts (`≥3` junctions, single-isoform or all-unique junctions, `p75 ≥ 10` counts). Samples with fewer than 20 calibration transcripts fall back deterministically to a flat uniform profile (`g = 1`).
  - Uses score-sorted completeness penalties (ranking junctions by their per-junction penalty score rather than raw z-score) and profile-aware debiased contributor rates for subset penalties.
  - `--library_type` is no longer required. Passing `--terminal_relax` or `--library_type` without `--no_coverage_profile` logs a warning that they have no effect and runs the default empirical profile.
  - Pass `--no_coverage_profile` to disable the empirical profile and revert to the legacy completeness/subset model (where `--terminal_relax` requires `--library_type`).
  - `_run_manifest.json` now records a `coverage_profile` block (`enabled`, `backend`: `"rust"`, `"python"`, or `"legacy"`).
- **Temporary files go next to the output by default** (the directory of `--prefix`), not the system temp directory. A multi-sample run stages every sample between its two stages, about 350 MB per gene+TE sample without `--use_cache` (much less with it), and logs the estimate, warning if it exceeds the free space. Set `--tempdir` to put them elsewhere.
- The rows of `_prior_adjustment_summary.tsv` are in sample order.
- **Junction counts for the priors are tallied once per fragment and weighted 1/NH.** Each alignment of a fragment adds 1/NH to every annotated junction it crosses, and a junction crossed by both mates counts once. In 0.1.5 and 0.2.0 every alignment record added one: overlapping mates counted a junction twice (12–31% of all junction evidence on the libraries checked), and a multimapping read added one at every locus. The new unit matches the per-fragment EqC counts, so `--junction_weight` means the same thing at any insert size and read length.
  - The rule was chosen by comparing all six combinations of unit (per record, per fragment) and weighting (every alignment, 1/NH, unique alignments only) on a simulation with exact truth, on LongBench and on SG-NEx. Overall accuracy did not differ; unique-only was the least accurate for genes whose junctions are covered mostly by multimapping reads; 1/NH moved fewer reads onto silent paralogs.
  - To reproduce 0.2.0 counts, use 0.2.0.
  - Without NH tags (multiplicity derived from read names), junction counts stay per alignment and unweighted.
  - Caches written by 0.2.0 no longer match, so the first run rescans each BAM. The old cache files stay in `--cache_dir`; delete them to reclaim the space.
  - `majec_build_db` stores these counts, so junction counts in the database and arc plots are now fractional.
  - Needs `majec-core 0.3.0`: a 0.2.0 `majec-core` counts per alignment record, so `majec_run_pipeline` refuses it at startup and says how to upgrade. Without `majec-core`, the pure-Python builder computes the new counts too, and the coverage-profile priors run in NumPy.

- **Outputs are grouped by who needs them** (see [output_files.md](docs/output_files.md#overview)).
  - Every run writes a new `{prefix}_junction_counts.tsv` (annotated junction × sample, the counts the priors used). `majec_build_db` loads junction counts from it, so a database no longer needs `--use_cache` or reads cache pickles; runs from earlier versions still use their cache files.
  - `--output_confidence` now also writes the prior-adjustment reports and gene/TE group confidence, so it alone is enough for `majec_visualize`. `--calculate_group_confidence` is still accepted but no longer needed.
  - `--verbose_output` is for debugging detail: the per-sample `_junction_completeness_stats.json` files are now written only with it.
  - Prior tracking runs only when its reports are written (`--output_confidence` or `--verbose_output`), so other runs are faster. Counts are unchanged.
  - The run manifest lists only files that were written, and records the samples, the output switches and every argument.
- **`majec_build_db` builds from any run**, `--light` and runs without `--use_cache` included: it takes the sample list from the manifest and loads the confidence and prior tables when present. New tables: `run_info` (one row per run: version, annotation, samples, output switches, arguments) and `table_descriptions` (what every table and column holds, with row counts), so the database can be explored without the docs.
- **`majec_prepare_deseq2` defaults to `--confidence_mode none`.** `append` and `variance` need a database built from `--output_confidence` runs and stop with an explanation otherwise.

- **A missing optional piece gets a one-line install hint instead of a traceback.** `majec_build_db` checks for polars and the `sqlite3` program, `majec_visualize` for plotly, and `majec_calc_thresholds` for featureCounts, each before starting; `majec_run_pipeline` stops at startup if neither builder is installed (majec-core or pysam, either is enough), instead of failing per sample after loading the annotation. `majec_visualize` warns about kaleido, pypdf or xlsxwriter only when `--save_svg`, `--save_pdf` or `--export_excel` needs them, rather than on every run.
- **Packaging metadata moved to the standard `[project]` table (PEP 621).** Building majec from source needs poetry-core 2.0 or later. The published metadata gains `License-Expression: Apache-2.0` and links to the repository, documentation and changelog; the Python classifiers now list the tested versions, 3.11–3.14. Dependencies, extras and commands are unchanged.

- **majec-core wheels work on every Python from 3.11 up.** They are now built against Python's stable interface (abi3), so one wheel per platform serves 3.11, 3.12, 3.13, 3.14 and later releases; until now there were per-version wheels for 3.11–3.13 only, and on 3.14 `pip install "majec[rust]"` had to compile from source. Results and speed are unchanged (checked against the per-version build: identical output on 3.11–3.14, same scan time).

- **Tested on Python 3.14**, now listed as supported. A new CI workflow runs the test suite on Linux and macOS, Python 3.11 and 3.14, for every pull request, with majec-core compiled from the same commit, so the Rust-vs-pysam parity tests cover the code under review.
- **pandas 3 is supported** (`pandas>=2.3,<4`; previously `<3`). Under pandas 3 the pipeline's counts and TPM are byte-identical to pandas 2, other values agree to rounding (a few exact ties among competitors break differently), and `majec_build_db` and the full test suite pass. CI keeps its Python 3.11 jobs on pandas 2, so both stay tested.

### Added

- **Library QC (`{prefix}_sample_qc.tsv`)**, one row per sample, written by every run. It only reports: counts, TPM and junction counts do not depend on it.
  - The BAM scan classes each read with no annotated feature by its aligned blocks: intronic sense, intronic antisense, intergenic, or antisense to an exon. Short reads count per primary alignment, long reads once per read.
  - Meters: the spliced fraction of gene reads; non-TE intronic reads per gene read (pre-mRNA); intronic antisense/sense and intergenic reads per gene read (gDNA); exon-antisense reads per gene read (strandedness); TE share by RepeatMasker class and by genomic context.
  - Cohort notices are logged as `[Sample QC]` warnings and recorded in the run manifest (`sample_qc_warnings`). They cover TE share tracking pre-mRNA (corroborated by a falling spliced fraction) or gDNA (tracking antisense/sense), structural RNAs dominating repeat counts, libraries with strand-symmetric gDNA-like reads, and a likely wrong `--strandedness`. Coupling notices need at least 6 samples, r ≥ 0.70, and r ≥ 0.50 after dropping any one sample. The gDNA threshold (antisense/sense ≥ 0.20) was calibrated on 40 libraries whose gDNA share (0.4–73%) was measured independently.
  - The scan meters need majec-core; with the pure-Python builder they are NA. The gDNA and strand meters need a stranded run, and long reads get no gDNA reading.
  - `majec.sample_qc.cohort_qc_warnings()` re-evaluates the notices from a saved table, for example within one group.
- **TE genomic context.** Every TE locus is placed as exonic or intronic (sense or antisense to the gene), within 5 kb of a gene, or intergenic. `majec_precompute_annotations` stores it, and annotations from earlier versions are classified when loaded. `--te_coordinates` writes it as a `genomic_context` column.
- **`majec_build_db` carries library QC**: new tables `sample_qc` and `sample_qc_notices`, and `transcript_annotations.genomic_context` for TE loci. `sample_qc_notices` holds the notices each run raised and the same notices re-evaluated over every sample in the database, which for chunked runs is the only view of the whole cohort.
- **`majec_prepare_deseq2` checks each comparison** when the database has `sample_qc`. It runs the cohort notices on the comparison's samples, tests TE coupling to pre-mRNA or gDNA within each arm (at least 5 samples) and pre-mRNA or gDNA shifts between arms (Mann-Whitney), and flags comparisons that mix protocols. Results go to `{prefix}_qc_summary.tsv` and `{prefix}_qc_notices.json`, and the coldata gains `qc_*` columns.
  - `--size_factor_mode {all,gene,te,both}` chooses the features that estimate size factors. The default, `all`, uses every feature, as 0.2.0 did. `gene` keeps a shift in total TE reads out of the size factors; `te` and `both` test focal TE changes against canonical-TE size factors.
  - `--qc_covariate {none,intronic_ratio,spliced_frac}` adds a z-scored QC covariate to the design, with a warning when it is collinear with the contrast.
  - At `--level transcript`, each TE locus gets its host gene (intragenic) or its nearest gene with distance and orientation. A gene-level fit tests whether the locus moves with its host gene (`host_gene_*`, `host_coupled`), and `te_context_flag` summarises its position. `--no_host_gene_check` skips the extra fit.
  - The R script falls back to `poscounts` size factors, `fitType="mean"` or unshrunken log2 fold changes, with a warning, instead of stopping.

### Deprecated

- **`majec_calc_frag_len` and `majec_run_pipeline --frag_stats_dir`**, to be removed in 0.4.0. On paired-end data the pipeline measures the fragment-length distribution during the BAM scan, in transcript coordinates, which is better than the tool's genomic template length on spliced libraries; single-end data has nothing to measure (use `--mean_fragment_length`); and neither can reproduce TPM from before 0.2.0, because counts and the effective-length model changed. Both still work in 0.3.0 and print a deprecation warning.
- **The short-read scanner's no-NH mode and `--derive_multiplicity`**, to be removed in 0.4.0. This is 0.2.0's experimental path for BAMs without NH tags (minimap2, pbmm2): the short-read scanner derives each read's multiplicity from its name. `--long_read` supersedes it for long-read BAMs. It still works in 0.3.0 and prints a deprecation warning when it switches on. `--lr_score_ratio` and `--lr_min_mapq` stay, because the `--long_read` scanner uses them too.

### Fixes

- **Splice competition is now applied on transcripts where legacy terminal recovery fires** (`--no_coverage_profile --use_junction_completeness --terminal_relax`; every earlier release). When the legacy recovery model found a 5′/3′ dropout, the completeness step reset every junction's expectation to the median, not only those in the dropout zone, so junctions outside it lost their splice-competitor expectation, contrary to the documented algorithm. Recovery now replaces the expectation inside the dropout zone only. (In the default 0.3.0 empirical coverage-profile mode, splice competition is always applied cleanly across all junctions.)
- **Transcript lengths were one base short per exon** (every release). `majec_precompute_annotations` stored each transcript's length as the sum of end − start over its exons, but GTF exons are 1-based and inclusive, so a transcript with n exons came out n bases short. Lengths enter only TPM (through effective lengths), the database's `transcript_length` column and the optional `--use_unique_floor`; counts are unaffected. On SG-NEx (21 libraries) the median correction is 6 bases, and TPM changes by 1% or more for 1.3% of expressed transcripts (1.0–3.0% per library) and by 5% or more for 7–41 per library, all of them shorter than 150 bases. The largest changes, up to 10-fold, are in transcripts of about 100 bases: these libraries have almost no fragments shorter than 100 bases, so near that length the effective length changes several-fold per base (31 at 99 bases, 4.5 at 101). `majec_precompute_annotations` now writes correct lengths and marks the annotation (`transcript_length_inclusive`), and the pipeline and `majec_build_db` correct annotations built by earlier versions when they load them, so annotations need not be rebuilt. Rebuild databases to update `transcript_length`.
- **`majec_build_db` stored missing values as text, so SQL over them gave wrong answers** (every release with a database). CSV has no NULL, so a missing number reached REAL and INTEGER columns as the text `''`, which `AVG()` counts as 0 and comparisons sort above every number. On one SG-NEx database `AVG(entropy)` came to 0.83 instead of 1.70, `entropy > 100` matched every missing row, and `IS NULL` matched none. Missing values are now NULL. `has_junction_validation` and `is_dominated` hold 1/0 instead of the text `'true'`/`'false'` (`is_dominated` is now declared INTEGER). `subset_z_score` keeps its infinities as real ±Infinity: `+inf` used to be stored as missing and `-inf` as text. `entropy` is NULL where the TSVs write `inf` (no read sources). Every other value is unchanged. Rebuild existing databases to get the fix.
- **The `--verbose_output` isoform-discrimination report was always empty** (`_isoform_discrimination_summary.tsv` and `_detailed.tsv.gz` were never written): the pipeline discarded each sample's junction metrics before the report read them.
- **Confidence metrics could stop with `UnboundLocalError`** on a sample whose first multimapper class covered a single transcript before any shared unique class was seen. The variable involved fed a statistic that was never used, so no reported value was affected.
- **Transcript IDs instead of internal integer codes** in the `hardest_competitor` column of `_counts_with_confidence.tsv.gz` and `_distinguishability_detailed.tsv.gz`, and in `transcript1`/`transcript2` of `_isoform_discrimination_detailed.tsv.gz` (all `--verbose_output` files). The SPARSE metrics and the database already had the IDs.
- Smaller latent fixes: a misaligned index in the completeness model (no released annotation triggers it), a misspelt pandas method in the high-confidence fallback, and NaN subset attributions when `--junction_weight 0` leaves every transcript at a junction without expression.
- **No shell commands, and no predictable temporary files.** Security scanners flagged these; none was exploitable through normal use, but the shell commands broke on file paths containing quotes or `$`.
  - `majec_calc_frag_len` reads BAMs with pysam instead of a `samtools | awk` shell pipeline. It no longer needs samtools, and its statistics are no longer rounded to 6 significant digits (they agree with the old ones to that precision).
  - `majec_calc_thresholds` runs featureCounts with an argument list instead of a shell string (the same arguments).
  - `majec_build_db` writes its temporary CSV files with `tempfile` (unique, private, honouring `TMPDIR`, removed even if the import fails) instead of fixed names in `/tmp` and the working directory.
  - MD5, used only to fingerprint files and caches, is marked `usedforsecurity=False`. Cache keys are unchanged, and it works on FIPS-mode systems.
  - The docs now say to load only annotation and cache files you trust: both are Python pickles.
- **majec-core ships its license.** Its sdist and wheels now include `LICENSE` (Apache-2.0) and `THIRD_PARTY_LICENSES.md`, the notices of the 42 permissively licensed Rust crates compiled into the extension. `Cargo.toml` declares the license, and the package metadata uses the PEP 639 form (`License-Expression: Apache-2.0`). Building majec-core from source needs maturin 1.9.3 or later.
- **PyPDF2 replaced by pypdf** (`viz` extra, `>=6.21.4`) for joining `majec_visualize --save_pdf` reports. PyPDF2 is deprecated and has an unfixed advisory (CVE-2023-36464, an infinite loop on malformed PDFs); 6.21.4 is the first pypdf release with no known advisory. MAJEC only joins PDFs it has just rendered, so this was never reachable with untrusted input. Without pypdf, `--save_pdf` now says that the combined PDFs are skipped instead of printing a warning on every import.
- **`majec_visualize` failed on databases built with the documented flags**: it needs the prior-adjustment tables, which `--output_confidence` did not write (`no such table: priors`). It also failed on runs without `--use_subset_penalty` (`no such column`). Both work now, and a database without the tables gets a message naming the flag. Its arc plot labelled every tick of a gene with the same rounded position (`3.98M`); ticks now show exact coordinates.
- **`majec_prepare_deseq2 --confidence_mode append`** crashed on a database without confidence data; it now explains what is missing.
- **`majec_prepare_deseq2` never printed its summary of flags on significant features**: the R script looked for a `MAJEC_warning` column, but the flags are in `MAJEC_flags`.
- **`majec_build_db`** could not build a database from runs without `--use_cache` ("No samples found"), and blamed `--light` for missing tables that a run had simply not been asked for.
- **The `subset_penalty` column of the prior-adjustment report was always 1.0**, so `total_penalty`, `had_penalty` and `penalty_types` left subset penalties out, and the summary counted none. It now holds the factor the subset step applied (`adjusted_subset_penalty / completeness_penalty`). Counts were never affected: the penalties themselves were applied.
- **`--light` no longer changes the counts.** With prior tracking on (any run without `--light`), subset and TSL penalties were applied only to transcripts with unique reads; with `--light`, to every transcript with a non-zero prior. Both modes now do the latter, and tracking only records the penalties. The difference dates from 0.1.5 and is small: on SG-NEx libraries, 0–5 transcripts per library changed directly and 0.2–1.2% of values through the EM. In the 0.2.0 white paper, the Sequins, LongBench and ablation runs used tracking (the old behaviour), and the SG-NEx and TE runs used `--light`.

## 0.2.0

0.2.0 builds on 0.1.5 with a new way of forming equivalence classes. The EM, the prior models and the output layout carry over. Counts and TPM from the two versions are not directly comparable (see [Changed behaviour](#changed-behaviour)), so quantify all samples of one analysis with the same version. The [0.2.0 white paper](docs/whitepaper.md) compares the two versions on spike-in, long-read and TE benchmarks.

### Highlights

- **Single-pass, junction-aware equivalence classes (EqCs).** MAJEC reads each BAM once. Each fragment's candidate transcripts are the intersection of exon overlap, annotated-junction compatibility, and exon containment; the two mates' candidate sets are intersected, and every fragment is counted once. This replaces the three-pass featureCounts flow used in 0.1.x.
- **Two builders with the same results.**
  - The compiled builder (majec-core) is a separate Rust package, installed with `pip install "majec[rust]"`.
  - The pure-Python builder (pysam) is always installed and is roughly 6× slower on the BAM scan.
  - The pipeline log and the run manifest record which builder ran.
- **Measured fragment-length distribution.** On paired-end data, fragment lengths are measured during the BAM scan, in transcript coordinates, and used for TPM effective lengths. No separate prepass is needed.
- **No external tools in the quantification path.** `majec_run_pipeline` no longer calls featureCounts, samtools, or bedtools.
- **Portable annotations.** Annotation files built by `majec_precompute_annotations` no longer need the source GTFs at their original paths.
- **Experimental: aligners without NH tags.** BAMs from aligners such as minimap2 can be quantified, with read multiplicity derived from read names.

### Changed behaviour

These changes apply without any change to your command line.

- **Counting unit for paired-end data.** Each fragment is counted once. In 0.1.5, each mate of a uniquely mapped pair was counted separately, while multimapping pairs were counted per fragment. Unique counts on paired-end data are therefore about half of 0.1.5's, and the balance between unique and multimapping counts shifts accordingly. Single-end data is unaffected.
- **TPM effective lengths.** With `--output_tpm` on paired-end data, effective lengths now come from the measured fragment-length distribution by default. In 0.1.5 they came from annotated transcript lengths unless `--frag_stats_dir` was given.
  - `--frag_stats_dir` (from `majec_calc_frag_len`) still works and takes precedence when given. `majec_calc_frag_len` estimates from genomic template length (TLEN), while the in-scan measurement works in transcript coordinates, so the two can differ on spliced libraries. The pipeline logs a warning when the override is used.
  - The truncated-normal model used with `--frag_stats_dir` is now renormalised by P(fragment length ≤ transcript length). With the same fragment statistics, transcripts too short to hold every modelled fragment length get larger effective lengths, and so lower TPM, than in 0.1.5. The difference is large only for transcripts shorter than about the mean fragment length.
  - Single-end data falls back to annotated lengths with a warning. Pass `--mean_fragment_length` to use a fragment-length model.
  - Caveats for interpreting TPM: on 3′-biased polyA libraries, long transcripts receive fewer reads than their length implies, so any length correction (MAJEC's or another tool's) over-corrects them. For TE loci, use counts rather than TPM; TE loci are genomic intervals, and very short loci get inflated TPM.
- **Junction compatibility and exon containment act when classes are built.** A spliced fragment is assigned only to transcripts that contain its annotated junctions. A read that overhangs an exon boundary drops the transcripts whose exons it does not fit. If no transcript passes every test, the builder falls back to the less strict candidate sets. In 0.1.5, featureCounts assigned reads by exon overlap, and junction evidence entered through the priors.
- **Effect on priors.** The recommended prior flags are unchanged. Because junction evidence now acts directly when classes are built, the junction boost (`--junction_weight`) has much less influence than in 0.1.5, and subset penalties somewhat less. Completeness penalties remain important.
- **Junction counts for the priors are tallied in the BAM scan.** As in 0.1.5 (featureCounts `-J`), every alignment that crosses an annotated junction adds one, including multimapping and secondary alignments, and the two mates of a pair are counted separately. New in 0.2.0: an alignment counts only if it overlaps an annotated exon on the strand inferred from `--strandedness`; featureCounts counted junctions regardless of strand.
- **Unique/multimapper split.** The split is read from the NH tag. Alignments with NH = 1 are unique and are kept if MAPQ ≥ 30; alignments with NH > 1 are multimappers. For STAR output this matches 0.1.5.
- **Sample names.** A BAM whose file name reduces to nothing informative is now named after its parent directory. This applies to STAR's default `Aligned.sortedByCoord.out.bam`, and to names that reduce to `output` or `results`. In 0.1.5 such files were named `Aligned`. Names such as `sample1_Aligned.sortedByCoord.out.bam` still give `sample1`.
- **Threading.** The per-sample BAM scan is single-threaded with either builder. `--threads` sets how many samples are processed in parallel, so a single-sample run uses one core for the scan. In 0.1.5, spare threads were passed to featureCounts and samtools within each sample.

### Added

- `majec_run_pipeline --version`.
- The `rust` extra (`pip install "majec[rust]"`), which installs majec-core.
- Builder provenance:
  - The log reports `EqC builder: Rust majec_core <version> (sha256 <hash prefix>)`, or warns that the pure-Python pysam builder is in use.
  - The run manifest has new `majec_version` and `eqc_builder` fields. For majec-core, `eqc_builder` records the version, the path of the loaded binary, and its SHA-256; for the pure-Python builder, it records the pysam version.
  - The run manifest is now written on every run; in 0.1.5 it was written only when a cache was used. Without caching, its `cache_files` entry is empty.
- The measured fragment-length histogram is cached per sample with `--use_cache`. The log reports the number of pairs and the mean and SD used for effective lengths.
- **Experimental** option group for aligners without NH tags (minimap2 / long reads). Turning them on needs majec-core; with the pure-Python builder the pipeline stops with an error rather than ignoring them (`--derive_multiplicity auto` then behaves as `off`). Long-read quantification has been checked for correctness on ONT libraries, but its accuracy against dedicated long-read quantifiers has not been established.
  - `--derive_multiplicity {auto,on,off}` (default `auto`): derive multiplicity from read names instead of NH. `auto` switches on only when none of the first 10,000 mapped records carries NH, so short-read runs are unaffected.
  - `--lr_score_ratio`: keep only alignments scoring within this fraction of the read's best AS (default 0, keep all).
  - `--lr_min_mapq`: MAPQ floor for reads that resolve as unique in derive mode (default off).
  - These options join the cache key when set away from their defaults, so changing them builds a separate cache.

### Removed

| Removed | Notes |
|---|---|
| `majec_run_pipeline --use_subset_coverage_data` | Coverage-based ("territory") subset rescue. Subset/superset discrimination is now handled when classes are built, by exon containment and junction compatibility. `--use_subset_penalty` and its parameters are unchanged. |
| `majec_run_pipeline --use_paired_rescue`, `--no_paired_rescue`, `--paired_rescue_decay` | Paired-junction rescue (on by default in 0.1.5). Junction evidence is now gathered directly during the BAM scan, and mates are intersected when classes are built. |
| `majec_precompute_annotations --generate_rescue_features`, `--genome_file_path` | Only needed for coverage-based subset rescue. |
| `{output}_subset_coverage_features.bed` | Was written by `--generate_rescue_features`. |
| featureCounts, samtools and bedtools in `majec_run_pipeline` | Replaced by the built-in EqC builders. featureCounts is still used by `majec_calc_thresholds`, and samtools by `majec_calc_frag_len`. |

### Fixed

- `majec_calc_thresholds` could not run: its featureCounts command lacked a space before the BAM path. Paths are now quoted in `majec_calc_thresholds` and `majec_calc_frag_len`, so paths with spaces work.
- `majec_calc_thresholds` now counts paired-end data as fragments (`--countReadPairs`), the unit `majec_run_pipeline` uses. This needs Subread ≥ 2.0.2.
- `majec_prepare_deseq2 --confidence_mode variance` wrote an R script that stopped before producing results.
- `majec_prepare_deseq2 --variance_base` failed when given a value.
- `majec_prepare_deseq2` now rounds fractional counts to the nearest integer for DESeq2; it previously truncated them.
- `majec_build_db` rejected metadata files that list `sample_id` under `#id_variables:`.
- `majec_build_db` skipped the count tables for runs without `--output_tpm`. It now loads the counts and leaves `tpm` empty.
- `--analyze_competition` without `--output_confidence` stopped the run after the counts were written. It is now switched off with a warning.
- `{prefix}_prior_adjustment_summary.tsv` gained rows on every rerun with the same prefix. It is now rewritten each run.
- `pip install "majec[viz]"` and `pip install "majec[full_analysis]"` failed to resolve: the extras required `python-kaleido`, the conda-forge name. They now require `kaleido`, its name on PyPI.
- `majec_build_db` failed with polars 2.x (`DataFrame.melt` was removed in polars 2.0). It now uses `unpivot`, which works with polars 1.x and 2.x.

### Compatibility and migration

- **Re-run `majec_precompute_annotations` with 0.2.0.** Annotation files from 0.1.x lack the precomputed exon index the builders use. They still load, but the pipeline then rebuilds the index by re-reading the GTFs from the paths recorded in the file. That is slow and needs those GTFs to still exist.
- **Annotation files are portable.** Files built by 0.2.0 contain everything quantification needs, so the GTFs can be moved or deleted afterwards.
- **Caches from 0.1.x are not reused.** The cache format is now 2.0, and 0.1.x caches do not match it. The first 0.2.0 run with `--use_cache` rebuilds them; run it without `--read_only_cache` so the new caches are saved. Old cache directories can be deleted.
- **Removed flags.**
  - On the command line, removed flags make `majec_run_pipeline` or `majec_precompute_annotations` exit with an "unrecognized arguments" error.
  - In a JSON `--config` file, the same keys are silently ignored. Remove `use_subset_coverage_data`, `use_paired_rescue`, `no_paired_rescue` and `paired_rescue_decay` from saved configs so that a config does not appear to enable something it no longer does.
- **Output and table changes.**
  - `{prefix}_{sample}_prior_adjustments.tsv.gz` no longer has the `territory_evidence_ratio` and `territory_confidence` columns.
  - `majec_build_db` no longer creates the `territory_regions`, `transcript_territories` and `territory_coverage` tables.
  - `majec_visualize` no longer draws territory coverage panels.
  - `_subset_coverage_features.bed` is no longer produced.
- **Sample names** may change for BAMs named only `Aligned.sortedByCoord.out.bam` (see [Changed behaviour](#changed-behaviour)). Update any metadata file passed to `majec_build_db --metadata_file` to match.
- **Unchanged since 0.1.5:**
  - TE subfamily IDs (`name:family:class`);
  - `--te_coordinates` and `{prefix}_TE_locus_coordinates.tsv`;
  - output file names;
  - the defaults of every `majec_run_pipeline` and `majec_precompute_annotations` option present in both versions.

### Dependencies

- **Python** ≥ 3.11 (unchanged).
- **Core:** numpy, pandas, scipy, pysam. scipy was previously in the `tools` extra; pysam is new and provides the pure-Python builder. intervaltree is no longer used.
- **Extras:**
  - `rust`: majec-core (new). Prebuilt wheels; on platforms without one, pip builds from source, which needs a Rust toolchain.
    majec-core is built against PyO3 0.29, which includes fixes for two PyO3 security advisories (GHSA-36hh-v3qg-5jq4, GHSA-chgr-c6px-7xpp); majec-core does not use the affected APIs.
  - `database`: polars.
  - `viz`: plotly, python-kaleido, pypdf2, xlsxwriter.
  - `full_analysis`: everything in `database` and `viz`.
  - `tools`: now empty; kept so existing install commands still resolve.
- **External tools:**
  - bedtools is no longer needed.
  - samtools is needed only by `majec_calc_frag_len`, and featureCounts (Subread ≥ 2.0.2) only by `majec_calc_thresholds`.
  - `majec_build_db` calls the `sqlite3` command-line program.
- **Conda:**
  - `majec.yml` drops bedtools and intervaltree and adds pysam.
  - The bioconda package is `noarch` and uses the pure-Python builder; add `pip install majec-core` in the same environment for the compiled builder.

See [docs/installation.md](docs/installation.md).

## 0.1.5

The release described in Lim & Firestone (2026); the citation is in the [README](README.md#citation). For details, see the [0.1.5 release on PyPI](https://pypi.org/project/majec/0.1.5/) and the repository history.
