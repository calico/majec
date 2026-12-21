# MAJEC 0.3.0: Long-Read RNA-seq Mode (`--long_read`) — Design and Validation

**Tian-Yeh Lim and Ari J. Firestone**  
Calico Life Sciences

Technical note accompanying the MAJEC 0.3.0 release, December 2026

---

## Summary

MAJEC 0.3.0 adds `--long_read`, a scanner for ONT direct RNA, ONT cDNA and PacBio HiFi reads aligned to the genome. It feeds the same joint gene + TE EM as the short-read scanner and needs the compiled Rust builder (`pip install "majec[rust]"`); there is no pure-Python long-read mode. Section 1 describes the design and Section 2 the recommended settings.

**Bottom line.** On transcripts, `--long_read` is about as accurate as dedicated long-read quantifiers (`oarfish`, `bambu`, `salmon_lr`): tied on most comparisons, ahead on some, behind on a few. What it adds is joint gene + TE quantification from a genome BAM, in minutes on one thread.

Main findings:

1. **Accuracy is comparable to dedicated long-read tools.** On SG-NEx spike-ins with known molar amounts, the five quantifiers tie on most panels; MAJEC's one clear lead is lower abundance error on `Hct116` sequins than `oarfish` and `NanoCount` (Section 3). On a full human transcriptome it agrees with matched Illumina better than `bambu`, `salmon_lr` and `NanoCount`, and ties `oarfish` against an independent Illumina quantification ($\rho$ `0.530–0.532` vs `0.536`). On T-cell PacBio Iso-Seq it ties `IsoQuant` on dominant-isoform accuracy, leads it by about one point on the genes both report, and assigns more reads (Section 4).
2. **Transcript estimates are the most consistent across platforms.** On LongBench SHP77, MAJEC's PacBio and direct-RNA estimates agree more closely (`r = 0.888`) than LongBench's own `oarfish` matrices (`0.867`) and than every tool in a five-quantifier panel run on identical reads (by `r`). On the held-out line H1975, MAJEC is again ahead of the published matrices at transcript level (Section 5).
3. **Joint gene + TE quantification carries over to long reads.** Two guards, on by default, keep long genic reads off the short TEs they graze and stop secondary alignments to paralogs and processed pseudogenes from competing with a read's best alignment. In simulation they cut off-target TE counts from `1,897` to `52` and place young `L1HS` and `HERVK` reads on the exact locus at `97–100%`; on A549, `FTLP3` processed-pseudogene bleed falls from `18.9%` to `0.5%` (Section 7).
4. **Long reads confirm the paper's exonic TE result on real data, and show a blind spot shared by short-read methods.** [Lim and Firestone (2026)](https://doi.org/10.1093/bioinformatics/btag737) found that the `1.1%` of TE loci overlapping exons carry `43%` of Telescope's TE signal and that joint gene + TE EM cuts this to `5%`, and supported the host-gene reading with a simulation. The pattern repeats on SHP77 with strand resolved: `42.1%` of Telescope's TE counts sit in sense exons, and MAJEC-SR removes `93.9%` of the protein-coding share. At Telescope's top `500` protein-coding sense-exonic loci, `~98%` of long reads are host-gene transcripts. At intronic-sense loci, where short reads cannot separate a TE from host pre-mRNA and MAJEC-SR agrees with Telescope, `67%` (PacBio) to `90%` (direct RNA) of long reads are host-gene transcripts (Section 6).
5. **Fast.** Quantification takes `3.7–4.4 min` per `10M` reads on one thread against the 4.95M-feature gene + TE annotation (Section 8).

Known weaknesses:

- **Isoform splits on SIRV cDNA.** On `SIRV E2`, MAJEC's median within-gene TVD is `0.385`, above the baseline without `--long_read` (`0.238`) and the transcriptome-space tools `salmon_lr` (`0.214`) and `oarfish` (`0.259`); the genome-space `bambu` is at `0.470`. With `7` genes the panel cannot rank tools (Section 1.3), so this is an unfavourable point estimate, not an established difference (Sections 3.1, 9).
- **Short transcripts.** Tight equivalence classes leave small counts on transcripts under `600 bp`. This lowers MAJEC's gene-level agreement across platforms (behind `oarfish` and `bambu` on PacBio vs ONT cDNA, tied on the other pairs) and puts it tied lowest by Spearman $\rho$ against independent short-read references; on transcripts of `>= 600 bp` it ties the leading tools at gene level (Section 5.3).
- **Defaults chosen on the data shown.** Both guard defaults were picked from a few values on these data. The held-out line tests cross-platform agreement but has no TE truth (Section 9).

Differences smaller than the tie thresholds of Section 1.3 are reported as ties.

Benchmarks:

| Section | Data | Compared against | Question |
|---|---|---|---|
| 3 | SG-NEx ONT cDNA and direct RNA spike-ins (`Hct116`, `HEYA8`) | Pipetted molar amounts; `oarfish`, `bambu`, `salmon_lr`, `NanoCount` | Isoform and abundance accuracy |
| 4.1 | SG-NEx `A549` ONT direct cDNA and PCR-cDNA | Matched Illumina (`MAJEC`, `Salmon`); `oarfish`, `bambu`, `salmon_lr`, `NanoCount` | Agreement on a full human transcriptome |
| 4.2 | T-cell PacBio Iso-Seq (`pbmm2`), three time points | Matched Illumina (three quantifiers); `IsoQuant` | Dominant isoform, detection, fold change |
| 5 | LongBench `SHP77` (Illumina, PacBio, ONT dRNA, ONT cDNA); `H1975` held out | LongBench's own `Salmon` + `oarfish` matrices; `oarfish`, `bambu`, `IsoQuant`, `salmon` on identical reads | Cross-platform consistency; where MAJEC sits among long-read tools |
| 6 | `SHP77` Illumina, checked with its long reads; `H1975` Illumina | Telescope | Are exonic TE calls host-gene reads? |
| 7 | `SHP77` long reads; simulated PacBio and ONT reads on `hg38` | Matched Illumina; simulated truth | The two TE and paralog guards |
| 8 | BAMs from Sections 2–4, one exclusive node | Coordinate-sorted vs read-name-grouped input | Speed, memory, streaming parity |

---

## 1. Design

Long-read RNA-seq differs from short-read RNA-seq in five ways that degraded accuracy when long-read BAMs were fed through the short-read builder in 0.2.0:

1. **Molecule-count units.** Full-length reads represent roughly one read per RNA molecule regardless of transcript length, so `--long_read` sets a uniform effective length (`1,000 bp`) and writes exact CPM in `--output_tpm` rather than dividing by transcript length.
2. **Indels and splice-site jitter.** Sequencing insertions/deletions and ±1–5 bp splice-boundary shifts broke strict 0 bp exon containment and exact junction matching.
3. **5′/3′ end heterogeneity.** Natural TSS/TES variation and poly(A) soft-clipping overhang annotated outer transcript ends while internal splice boundaries remain sharp.
4. **Unstranded cDNA orientation.** Unstranded ONT cDNA libraries align to both strands, even though `minimap2` records splice-motif orientation in `ts:A`.
5. **Passenger TE overlap.** A 1.5–3 kb pre-mRNA or UTR read grazing a 200–300 bp embedded `Alu` or `MIR` fails 0 bp containment on the TE and falls back to 1 bp overlap, inflating long-read TE counts and bloating equivalence classes.

The long-read scanner lives in a separate compilation unit (`rust/majec-core/src/bam_processing_lr.rs`) invoked only when `--long_read` is passed. Short-read runs never enter this code path, and short-read cache keys do not include long-read fields when `long_read=False`. Like the rest of `majec-core`, it is compiled Rust; the pure-Python builder has no long-read path, so `--long_read` stops at startup when `majec-core` is missing.

```mermaid
flowchart LR
  bam["Genome-aligned LR BAM<br/>(minimap2 or pbmm2)"] --> hdr{"Grouped by read name?<br/>SO:queryname, or GO:query<br/>on an unsorted file"}
  hdr -- "Yes" --> qstream["Constant-memory streaming<br/>(flush each read; grouping checked)"]
  hdr -- "No (coordinate)" --> cbuf["Compact read buffer<br/>(interned EqC + junction IDs, 128-bit name hash)"]
  qstream --> scan["Per-alignment processing (Section 1.1)<br/>indel merge, strand inference, junction snapping,<br/>containment, TE guard, edit filter;<br/>then unique / multimapper, 1/NH junction counts"]
  cbuf --> scan
  scan --> priors["0.3.0 Empirical Coverage-Profile Priors<br/>f(u) · h5(d5) · h3(d3)"]
  priors --> em["Two-Phase Momentum EM<br/>+ Molecule-Count TPM (TPM = CPM)"]
```

### 1.1 Mechanisms Controlled by `--long_read`

| Option | Default | Role |
|---|---|---|
| `--long_read` | off | Selects `process_bam_long_read`, forces single-end mode, derives read multiplicity from read names, and sets uniform effective length (`1,000 bp`, so `--output_tpm` writes exact CPM) unless overridden by `--mean_fragment_length` or `--frag_stats_dir`. |
| `--lr_indel_merge` | `20` | Merges CIGAR aligned blocks separated by insertions or deletions `<= 20 bp` before overlap and containment checks. |
| `--lr_junc_slop` | `5` | Strand-aware `O(1)` exact + `O(log J)` binary-search snapping of splice junctions within `±5 bp`; also sets internal splice-boundary containment tolerance. |
| `--lr_term_slop` | `50` | Outer 5′ and 3′ transcript-end overhang tolerance for exon containment (requires genuine exon overlap, so adjacent non-overlapping exons are not matched). |
| `--no_lr_ts_strand` | off | Disables per-read strand inference from `minimap2`'s `ts:A` / `XS:A` tags when `--strandedness 0`. Enabled by default with automatic unstranded fallback when no strand-matched candidate exists (e.g. unspliced reads). |
| `--lr_te_min_frac` | `0.25` | Minimum fraction of a read's merged aligned blocks overlapping a TE locus for that TE to remain a candidate (`0` disables; no-op on gene-only annotations). |
| `--lr_max_edit_diff` | `3.0` | **Default secondary filter under `--long_read`** (`-1` disables; `0` keeps exact ties only). Retains alignments whose intron-free effective edit count `E(a) = de_a · L_max + 0.2 · max(0, 0.90 · L_max − gc_len_a)` is within `E` of the read's best alignment (`L_max` = max gap-compressed aligned length across the read's alignments). Ignores introns, so a spliced alignment is not penalised against an unspliced paralog (Section 7.3). Skipped automatically with an info log notice when `de:f` is absent (`pbmm2`). |
| `--lr_max_de_diff` | off | Additive filter on `minimap2`'s gap-compressed divergence rate (`de:f <= best_de + margin`). Rate-based alternative to `--lr_max_edit_diff` (Section 7.3 compares them); ignored with a notice when `de:f` is absent (`pbmm2`). |
| `--lr_fsm_prefer` | off | Restricts spliced reads to Full-Splice-Match transcripts when at least one candidate transcript's full intron chain equals the read's junction chain. |

### 1.2 Priors

Before the EM, MAJEC adjusts each transcript's starting abundance with priors built from splice-junction evidence that the equivalence classes do not carry ([Algorithm Details](algorithm_details.md#prior-adjustment-models)). Two of them are recommended for long reads, and every MAJEC-LR run in this note uses them unless a row says *no priors*:

- **Junction completeness** (`--use_junction_completeness`) lowers the starting abundance of a multi-exon transcript when some of its annotated junctions have far fewer reads than expected. The expectation comes from the library's own coverage profile, `f(u) · h5(d5) · h3(d3)`: relative junction coverage by position along the mature transcript (`u`, 5′→3′) and by distance from each end. MAJEC fits it per library from transcripts whose junctions are unambiguous, so 5′-truncated cDNA, 3′-biased direct RNA and near-uniform PacBio reads each get their own expectation. The fitted profiles are given with the data (Sections 4.1 and 5.1).
- **Subset penalty** (`--use_subset_penalty`) lowers the starting abundance of a transcript whose junctions all belong to a longer transcript, unless the shared junctions carry more reads than the longer transcript's own junctions predict.

The priors change where the EM starts, not which transcripts a read is compatible with, so they matter most where the equivalence classes cannot separate isoforms, such as a transcript whose junctions are all shared with a longer one. *No priors* means both flags off; the junction boost, which is always on, stays on.

### 1.3 Names, Units and Ties

| Name | Meaning |
|---|---|
| Baseline | MAJEC 0.3.0 on the same long-read BAM without `--long_read` (the short-read scanner), with counts as CPM |
| MAJEC-LR | MAJEC 0.3.0 with `--long_read` at its defaults (`--lr_te_min_frac 0.25 --lr_max_edit_diff 3`) and the priors of Section 1.2 |
| MAJEC-SR, Salmon-SR, RSEM-SR | Our quantifications of the matched Illumina library with MAJEC 0.3.0 (short-read mode, same flags for every Illumina run in this note), `Salmon` and `RSEM` |
| LongBench Salmon, LongBench oarfish | The quantifications the LongBench authors deposited in GEO for their libraries: `Salmon v1.10.2` for Illumina and `oarfish v0.6.2` for long reads. Together, *LongBench's matrices* (Sections 5 and 7.2) |
| `te`, `edit`, `de` | `--lr_te_min_frac`, `--lr_max_edit_diff` and `--lr_max_de_diff` in the labels of other settings |

Long-read values are CPM: full-length reads count molecules, so dividing by transcript length would be wrong (Section 1, item 1). Short-read values are TPM where a table says so.

Main tables show the baseline, MAJEC-LR and the other tools. Other MAJEC settings (no priors, `--lr_fsm_prefer`, other secondary filters) and the full metric tables are in Appendix A.

**Ties.** Many comparisons here differ in the second or third decimal, so each headline comparison was bootstrapped: transcripts or genes were resampled with replacement (`2,000` paired resamples, the same resample for both methods), giving a 95% interval for the difference. A difference counts as a win or a loss only if that interval excludes zero **and** the difference is at least the threshold declared for its metric family; otherwise it is a tie. Where a value has no interval, the threshold applies alone.

| Metric family | Tie threshold | Typical 95% half-width |
|---|---:|---:|
| Correlations (`r`, $\rho$; transcripts, genes or fold changes) | `0.01` | `0.002–0.008` |
| Top-1 isoform accuracy | `0.5` points | `0.2–0.7` points |
| Median `\|log2 err\|` (spike-ins) | `0.15` | `0.11–0.29` |
| Median within-gene TVD (spike-ins) | `0.04` | `0.03–0.08` |
| `SIRV E0` and `SIRV E2` (`7` genes), long SIRV (`12` transcripts) | not ranked | — |

The bootstrap resamples features within one library, so it does not capture variation between libraries. The correlation threshold is about twice the typical interval and just above the largest change in any MAJEC-vs-comparator difference between the two LongBench lines (`0.009`). The SIRV panels are too small for a usable interval, so their values are reported without a winner. Bold in the two-way tables of Sections 5.1 and 5.4 marks a win under this rule.

---

## 2. Recommended Settings and Alignment Pitfalls

In short: align with `--junc-bed`, keep the priors and both guards at their defaults, and choose the BAM order by memory. Full command lines are in [BAM Preparation — Long Reads](bam_preparation.md#long-reads-ont--pacbio) and [Usage Guide — Long-Read RNA-seq](usage_guide.md#long-read-rna-seq); the evidence for each item is in the section cited.

1. **Pass `--junc-bed` to `minimap2`, and check that the BED holds all introns.** `paftools.js gff2bed` assumes each transcript's exons are contiguous in the GTF. On SG-NEx's interleaved GTF it split transcripts into single-exon records and kept only `55,239` of the `354,211` unique introns (`84.4%` lost). GENCODE and Ensembl GTFs are already grouped by transcript.
2. **Budget memory for `minimap2`.** With `-G 1000k --secondary=yes -N 20 --junc-bed` and 14–15 threads, `minimap2` peaked at `38–62 GB` on the ONT libraries here (`hg38`). Changing `-G` is not the main lever: the one ONT run with the default `-G 200k` (`HEYA8` direct RNA, `-k14`, no `--junc-bed`) peaked at `38.7 GB`, and the PacBio runs (default `-G`, `-ax splice:hq -N 50`, 15 threads) at `23 GB`. The default `-G 200k` covers `99.6%` of GENCODE v44 introns (`1,443` of `402,549` are longer). For RNA004 direct RNA use `-ax splice -uf`; the slow `-k14` setting is for RNA002.
3. **Keep the priors on** (`--use_junction_completeness --use_subset_penalty`; Section 1.2). On T-cell PacBio Iso-Seq they raised dominant-isoform accuracy against all three Illumina judges by `0.7–1.1` points, beyond the tie threshold; with `--lr_fsm_prefer` the gain (`0.1–0.3` points) is a tie (Appendix A.4). Elsewhere they make no difference beyond the tie thresholds: every spike-in difference is a tie or, on the SIRV panels, not ranked (Appendix A.1, A.2), and on A549 every change in agreement with Illumina is under `0.01` (Appendix A.3).
4. **Leave the two guards at their defaults** (Section 7). `--lr_max_edit_diff 3` works like STAR's `--outFilterMultimapScoreRange 1` on an intron-free edit count: sequencing errors are shared by all of a read's alignments, so the difference between them reflects paralog divergence. It gives nearly the same results anywhere from `2` to `5`, is disabled with `-1`, and is skipped automatically when `de:f` is absent (`pbmm2`); the rate-based `--lr_max_de_diff` remains available as an alternative. `--lr_te_min_frac 0.25` is disabled with `0`.
5. **`--lr_fsm_prefer` is optional; nothing here favours it beyond the tie thresholds.** On T-cell PacBio Iso-Seq its dominant-isoform accuracy is level with the default (`91.6%` vs `91.9%` against MAJEC-SR, `80.3%` for both against Salmon-SR). On A549 cDNA it is level with, or slightly below, the same run without it (Appendix A.3). Its spike-in gains (direct RNA `SIRV E2` $\rho$ `0.897 → 0.939`; cDNA `SIRV E2` median `|log2 err|` `1.172 → 1.097`) are on panels too small to rank (Appendix A.1, A.2).
6. **Choose the BAM order by the constraint.** A coordinate-sorted BAM scans faster. A read-name-grouped BAM (`minimap2`'s raw `SO:unsorted GO:query` output, `samtools collate` or `samtools sort -n`) gives byte-identical output with no read buffer, which matters on deep libraries (`9.8` instead of `18.8 GB` on `63.2M` PacBio reads), but scans `26–65%` slower (Section 8).
7. **Prefer a reference without alt-haplotype contigs.** On UCSC `hg38.fa`, used for the SHP77 and simulated libraries here, reads in alt-covered regions (MHC, KIR, LILR) map equally well to the primary locus and its alt copies. MAJEC still counts such a read as unique at its one annotated locus but weights its junction counts `1/NH`, which weakens the coverage-profile priors there (on the simulated `LILRB4` locus, `397` of `400` PacBio and `390` of `400` ONT reads land on the true isoform). GENCODE's primary-assembly genome or the GRCh38 no-alt analysis set avoids this.

---

## 3. Spike-Ins with Known Molar Amounts: SG-NEx cDNA and Direct RNA

Spike-ins are the only real reads here with known truth, but their panels are small (`39–68` multi-isoform genes for the sequins, `7` for each SIRV panel), so most differences between tools are ties. `--long_read` lowers abundance error against the baseline beyond the tie threshold on `Hct116` sequins, where MAJEC-LR's error is also below `oarfish`'s and `NanoCount`'s; every other comparison is a tie or, on the SIRV panels, not ranked.

SG-NEx ONT libraries contain synthetic RNA spike-ins at known pipetted molar concentrations (`sequinMixAV2`, `SIRV E0`/`E2`, `ERCC`, `longSIRV`). Every tool is evaluated in CPM (MAJEC-LR's `--output_tpm` writes CPM directly, agreeing with CPM to `<= 1.3e-6`). Following the [0.2.0 white paper](whitepaper.md), we report **within-gene TVD** (the fraction of a multi-isoform gene's abundance placed on the wrong isoforms; lower is better), summarized by its median over the panel's multi-isoform genes with the mean (the white paper's summary) alongside, and **median `|log2-fold error|`** after median centering (lower is better). Appendix A.1 adds fraction within 2-fold, Spearman $\rho$, Pearson $r_{\log_2}$, log-log slope and gene-level error for every MAJEC setting; Figure 1 shows the main metrics.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/lr_spikeins_dark.png">
  <img alt="SG-NEx spike-in molar truth in CPM units: median within-gene TVD on the four multi-isoform cDNA panels and median absolute log2-fold error on all six cDNA panels, for the baseline without --long_read, MAJEC --long_read, oarfish v0.13, salmon_lr, bambu and NanoCount; and Spearman rho and median absolute log2-fold error for every HEYA8 direct RNA SIRV E2 arm." src="figures/lr_spikeins_light.png">
</picture>

**Figure 1. SG-NEx ONT spike-in panels with known molar amounts (all methods in CPM).**
- **(a)** Within-gene isoform allocation error (median within-gene TVD over multi-isoform genes; lower is better) on the four multi-isoform cDNA panels (`Hct116` and `HEYA8` `sequinMixAV2`, `HEYA8` `SIRV E2`, `Hct116` `SIRV E0`), for every tool, on the transcripts every method reports (the first table of Section 3.1). Each tool has its own vertical slot within a row, in legend order.
- **(b)** Transcript median `|log2-fold error|` on all six cDNA panels, same tools and transcripts. On the unspliced panels (`ERCC`, `longSIRV`), MAJEC-LR matches the baseline. MAJEC is lowest on both sequin panels; `salmon_lr` is lowest on `SIRV E0`, `ERCC` and `longSIRV`, and `oarfish` on `SIRV E2` (point estimates; most differences are ties, Section 3.1).
- **(c)** `HEYA8` direct RNA `SIRV E2` Spearman $\rho$ (left) and median `|log2-fold error|` (right) for every arm of Section 3.2 and Appendix A.2: the baseline, unguided alignment, annotation-guided `--junc-bed` with and without priors and edit filter, Full-Splice-Match preference (`--lr_fsm_prefer`), and `oarfish v0.13` coverage and truncation models. `--lr_fsm_prefer` and the truncation model have the highest $\rho$ (`0.939`, `0.940`); `oarfish` has the lowest error in both models (`0.242`, `0.257` vs `0.304` for MAJEC-LR); with `7` genes none of these is ranked.

### 3.1 ONT PCR-cDNA (`HEYA8` & `Hct116`) vs `bambu`, `salmon_lr`, `NanoCount`, and `oarfish v0.13.0`

- **`--long_read` vs the baseline.** Median `|log2 err|` falls on all four spliced panels (both `sequinMixAV2` panels, `SIRV E2`, `SIRV E0`), beyond the tie threshold only on `Hct116` sequins (`0.754 → 0.548`), and is the same on the unspliced `ERCC` and long SIRV panels. Within-gene TVD falls on both sequin panels (median `0.141 → 0.119`, `0.102 → 0.077`), both ties. On the SIRV panels it rises on `SIRV E2` (median `0.238 → 0.385`, mean `0.270 → 0.325`) and, by its mean, on `SIRV E0` (`0.404 → 0.416`; the median falls, `0.417 → 0.403`); with `7` genes per panel these are not ranked. On the full 162-transcript `Hct116` sequin set, mean TVD also rises slightly (`0.194 → 0.197`) and $r_{\log_2}$ falls (`0.910 → 0.888`; Appendix A.1).
- **Against the other quantifiers (first table).** On `Hct116` sequins MAJEC-LR has the lowest median `|log2 err|`, ahead of `oarfish` (`0.548` vs `0.719`) and `NanoCount` (`1.030`) beyond the threshold and tied with `salmon_lr` and `bambu`. On `HEYA8` sequins it is also lowest (`0.669`), but every difference there is a tie, as is every difference on `ERCC`. Every within-gene TVD difference on the sequin panels is a tie. On the unranked SIRV panels, `salmon_lr` or `oarfish` has the lowest point estimates.
- **Against `oarfish` on the same reads (second table).** Every difference is a tie: median `|log2 err|` `0.733` vs `0.785` (`Hct116`) and `0.718` vs `0.769` (`HEYA8`), where MAJEC-LR is lower, and median TVD `0.156` vs `0.125` and `0.122` vs `0.083`, where `oarfish` is lower.

First, against the published SG-NEx comparator set (`bambu`, `salmon_lr`, `NanoCount`) and `oarfish v0.13.0`, in CPM on the transcripts that every method reports. Within-gene TVD needs genes with several isoforms, which `ERCC` and long SIRV lack (`n/a`).

| Library & Panel | Method | `n>0 / n` | Median within-gene TVD | Mean within-gene TVD | Median `\|log2 err\|` |
|---|---|---:|---:|---:|---:|
| **`Hct116` `sequinMixAV2`** | Baseline | `104/104` | `0.141` | `0.156` | `0.754` |
| *(104 tx, 39 multi-isoform genes)* | **MAJEC-LR** | `103/104` | `0.119` | `0.138` | `0.548` |
|  | `oarfish v0.13` (coverage) | `104/104` | `0.118` | `0.128` | `0.719` |
|  | `salmon_lr` | `103/104` | `0.124` | `0.138` | `0.590` |
|  | `bambu` | `104/104` | `0.113` | `0.135` | `0.654` |
|  | `NanoCount` | `104/104` | `0.163` | `0.164` | `1.030` |
| **`HEYA8` `sequinMixAV2`** | Baseline | `125/128` | `0.102` | `0.138` | `0.728` |
| *(128 tx, 48 multi-isoform genes)* | **MAJEC-LR** | `126/128` | `0.077` | `0.123` | `0.669` |
|  | `oarfish v0.13` (coverage) | `127/128` | `0.057` | `0.102` | `0.763` |
|  | `salmon_lr` | `126/128` | `0.073` | `0.102` | `0.678` |
|  | `bambu` | `126/128` | `0.083` | `0.115` | `0.707` |
|  | `NanoCount` | `128/128` | `0.084` | `0.127` | `0.834` |
| **`HEYA8` `SIRV E2`** | Baseline | `64/69` | `0.238` | `0.270` | `1.245` |
| *(69 tx, 7 genes, 128× range)* | **MAJEC-LR** | `69/69` | `0.385` | `0.325` | `1.172` |
|  | `oarfish v0.13` (coverage) | `63/69` | `0.259` | `0.298` | `0.976` |
|  | `salmon_lr` | `67/69` | `0.214` | `0.271` | `0.988` |
|  | `bambu` | `68/69` | `0.470` | `0.352` | `1.424` |
|  | `NanoCount` | `69/69` | `0.442` | `0.365` | `1.352` |
| **`Hct116` `SIRV E0`** | Baseline | `66/69` | `0.417` | `0.404` | `1.618` |
| *(69 tx, 7 genes, equimolar)* | **MAJEC-LR** | `69/69` | `0.403` | `0.416` | `1.434` |
|  | `oarfish v0.13` (coverage) | `67/69` | `0.413` | `0.399` | `1.449` |
|  | `salmon_lr` | `68/69` | `0.384` | `0.383` | `1.294` |
|  | `bambu` | `69/69` | `0.441` | `0.462` | `1.672` |
|  | `NanoCount` | `69/69` | `0.419` | `0.422` | `1.428` |
| **`Hct116` `ERCC`** | Baseline and MAJEC-LR (identical) | `63/63` | n/a | n/a | `0.861` |
| *(63 tx, one per gene)* | `oarfish v0.13` (coverage) | `62/63` | n/a | n/a | `0.822` |
|  | `salmon_lr` | `62/63` | n/a | n/a | `0.807` |
|  | `bambu` | `63/63` | n/a | n/a | `0.900` |
|  | `NanoCount` | `63/63` | n/a | n/a | `0.911` |
| **`Hct116` `long SIRV`** | Baseline and MAJEC-LR (identical) | `12/12` | n/a | n/a | `0.513` |
| *(12 tx, one per gene, equimolar)* | `oarfish v0.13` (coverage) | `12/12` | n/a | n/a | `0.568` |
|  | `salmon_lr` | `12/12` | n/a | n/a | `0.402` |
|  | `bambu` | `12/12` | n/a | n/a | `0.485` |
|  | `NanoCount` | `12/12` | n/a | n/a | `1.542` |

Second, head-to-head against **`oarfish v0.13.0`** (`--reads ... --annotated hg38_sequins_SIRV_ERCCs_longSIRVs_cdna.fa --seq-tech ont-cdna --model-coverage`) on the **exact same extracted spike-in reads**, scored on every transcript of the panel that both tools report. Only `sequinMixAV2` and `ERCC` have more transcripts here than in the table above; on `SIRV E2`, `SIRV E0` and long SIRV every method reports every transcript, so their rows would repeat the table above.

| Library & Panel | Method | `n>0 / n` | Median within-gene TVD | Mean within-gene TVD | Median `\|log2 err\|` |
|---|---|---:|---:|---:|---:|
| **`Hct116` `sequinMixAV2`** | Baseline | `135/162` | `0.164` | `0.194` | `0.862` |
| *(162 tx, 68 multi-isoform genes)* | **MAJEC-LR** | `134/162` | `0.156` | `0.197` | `0.733` |
|  | `oarfish v0.13` (coverage) | `125/162` | `0.125` | `0.185` | `0.785` |
| **`HEYA8` `sequinMixAV2`** | Baseline | `140/162` | `0.126` | `0.167` | `0.771` |
| *(162 tx, 68 multi-isoform genes)* | **MAJEC-LR** | `140/162` | `0.122` | `0.159` | `0.718` |
|  | `oarfish v0.13` (coverage) | `141/162` | `0.083` | `0.139` | `0.769` |
| **`Hct116` `ERCC`** | Baseline and MAJEC-LR (identical) | `72/92` | n/a | n/a | `0.928` |
| *(92 tx, one per gene)* | `oarfish v0.13` (coverage) | `68/92` | n/a | n/a | `0.863` |

### 3.2 Spiked ONT Direct RNA (`SGNex_HEYA8_directRNA_replicate3_run1`)

On direct RNA, annotation-guided alignment (`--junc-bed`) removes most splice-boundary shifts before MAJEC sees the reads, and MAJEC's own snapping helps an unguided alignment. Against `oarfish` on `SIRV E2` the point estimates split, lower abundance error for `oarfish` and higher $r_{\log_2}$ for MAJEC-LR, but with `7` genes none of these differences is ranked.

We aligned `HEYA8 directRNA` (`1.30M` reads, legacy RNA002 chemistry) with unguided `minimap2 -ax splice -uf -k14` and with annotation-guided `--junc-bed` (`354,211` introns), and compared both with `oarfish v0.13.0` (coverage and truncation models). Passing `--junc-bed` removes `92.2%` of splice-boundary shifts upstream: MAJEC-LR snaps `81,690` junctions on the unguided BAM and `6,353` on the guided one. MAJEC-LR rows use the `--junc-bed` alignment unless marked unguided; the baseline uses the unguided one, and the coordinate-sorted and read-name-grouped runs give identical counts. Run times are in Section 8.

On `SIRV E2` (`69` transcripts, `7` genes, all multi-isoform), in CPM, on the panel's transcripts that every method reports:

| Method | `n>0 / n` | Median within-gene TVD | Median `\|log2 err\|` | Spearman $\rho$ | $r_{\log_2}$ | Gene `\|log2 err\|` |
|---|---:|---:|---:|---:|---:|---:|
| Baseline, unguided | `68/69` | `0.169` | `0.345` | `0.866` | `0.854` | `0.038` |
| MAJEC-LR, unguided, edit filter off | `68/69` | `0.101` | `0.313` | `0.894` | `0.892` | `0.038` |
| **MAJEC-LR** | `67/69` | `0.092` | `0.304` | `0.897` | `0.958` | `0.038` |
| `oarfish v0.13` (coverage model) | `62/69` | `0.105` | `0.242` | `0.770` | `0.928` | `0.031` |
| `oarfish v0.13` (truncation model) | `69/69` | `0.058` | `0.257` | `0.940` | `0.925` | `0.031` |

- **Junction hinting and snapping.** Without `--junc-bed`, MAJEC's `±5 bp` snapping moves the unguided BAM's `SIRV E2` values in the right direction without realignment (median `|log2 err|` `0.345 → 0.313`, $\rho$ `0.866 → 0.894`, median TVD `0.169 → 0.101`), though the panel is too small to rank these changes.
- **Against `oarfish`.** `oarfish` has the lower median `|log2 err|` (coverage model `0.242`, truncation model `0.257`, MAJEC-LR `0.304`; the bootstrap intervals, `−0.16` to `0.04` and `−0.14` to `0.02`, include zero) and the lower gene-level error (`0.031` vs `0.038`). Its truncation model has the lowest median within-gene TVD (`0.058` vs `0.092` for MAJEC-LR; the coverage model is `0.105`), and with `--lr_fsm_prefer` MAJEC matches its rank correlation (Appendix A.2). MAJEC-LR has the highest $r_{\log_2}$ (`0.958`, against `0.925–0.928` for `oarfish`).
- **Sequins.** Direct RNA detects only `40` of the `162` sequins, so `24` of the `68` multi-isoform genes can be scored and the comparison is thin. MAJEC-LR and `oarfish` tie on median `|log2 err|` (`0.945` vs `0.993–0.997`) and median TVD (`0.253` vs `0.270`); `oarfish` has the higher $r_{\log_2}$ (`0.658–0.666` vs `0.445`) and the lower gene-level error (`0.804` vs `0.881`). Every setting is in Appendix A.2.

---

## 4. Full Human Transcriptomes: SG-NEx ONT & T-Cell PacBio Iso-Seq

On a full human transcriptome (A549 ONT cDNA), MAJEC-LR agrees with matched Illumina better than the baseline, `bambu`, `salmon_lr` and `NanoCount`, and ties `oarfish` against an independent Illumina quantification. On T-cell PacBio Iso-Seq it ties `IsoQuant` on dominant-isoform accuracy, leads it by about one point on the genes both report, and assigns more reads.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/lr_human_tx_dark.png">
  <img alt="Full human transcriptomes: SG-NEx A549 ONT transcript Spearman correlation vs MAJEC-Illumina and Salmon-Illumina, T-cell PacBio Iso-Seq top-1 dominant isoform agreement vs IsoQuant across three Illumina references, and apples-to-apples transcript detection split by Illumina confirmation." src="figures/lr_human_tx_light.png">
</picture>

**Figure 2. Full human transcriptomes across ONT cDNA and PacBio Iso-Seq.**
- **(a)** `SG-NEx A549` direct cDNA (top) and PCR-cDNA (bottom) transcript Spearman $\rho$ against matched MAJEC-SR (filled circles) and Salmon-SR (open circles) across the shared comparator transcript set, for MAJEC-LR, the baseline, `bambu`, `salmon_lr` and `NanoCount`. On the full all-ENST `A549 directcDNA` comparison against `oarfish v0.13.0` (coverage model), MAJEC-LR (`--junc-bed` realignment) leads on MAJEC-SR (`0.666` vs `0.612`) and ties on Salmon-SR (`0.532` vs `0.536`).
- **(b)** Human T-cell PacBio Iso-Seq (`pbmm2`, 48h) top-1 dominant-isoform agreement against three Illumina references (MAJEC-SR, Salmon-SR, RSEM-SR; labelled `MAJEC-Ill`, `Salmon-Ill`, `RSEM-Ill` in the figure), for all five MAJEC runs and `IsoQuant`. On each tool's own genes, `IsoQuant` is `0.03–0.16` points above MAJEC-LR against every reference, a tie; on the genes both report, MAJEC-LR is about one point ahead (Section 4.2).
- **(c)** Apples-to-apples T-cell transcript detection at `>=5` and `>=1` PacBio reads, split by independent confirmation (`>=1 TPM` in Salmon-SR, RSEM-SR or MAJEC-SR). At `>=5` reads, MAJEC-LR detects `16.4k` transcripts (`90.2%` Illumina-confirmed) versus `IsoQuant`'s `10.8k` (`96.1%`), `4,466` more confirmed transcripts, with higher `4h → 48h` fold-change concordance (`0.833` vs `0.820`). Every MAJEC setting is in Appendix A.4. MAJEC's fractional `<1`-read EM tail (`12.9k` entries carrying `0.17%` of reads) is excluded here so thresholds match `IsoQuant`'s hard `>=1`-read floor.

### 4.1 SG-NEx Human ONT (`A549 directcDNA` & `A549 PCR-cDNA`)

MAJEC-LR agrees with matched Illumina better than the baseline, `bambu`, `salmon_lr` and `NanoCount` on both chemistries and against both references, by `0.016` or more in every comparison. On all expressed transcripts of `A549 directcDNA` it ties `oarfish` against Salmon-SR (`0.532` vs `0.536` in $\rho$) and leads it against MAJEC-SR (`0.666` vs `0.612`), partly through shared method.

Evaluated against matched A549 Illumina references (three replicates, averaged) quantified with MAJEC-SR and Salmon-SR, on transcripts at `>= 1 TPM` in the reference. `n>0` is the number of those transcripts the method detects.

| Dataset & Method | vs MAJEC-SR: `n>0`; $\rho$ / $r_{\log 1p}$ | vs Salmon-SR: `n>0`; $\rho$ / $r_{\log 1p}$ |
|---|---:|---:|
| **`A549 directcDNA`** *(SG-NEx BAM, shared comparator set, `n = 15,081 / 15,881`)* | | |
| Baseline | `13,551`; `0.756` / `0.778` | `13,215`; `0.570` / `0.602` |
| **MAJEC-LR** | `13,811`; `0.786` / `0.809` | `13,657`; `0.602` / `0.637` |
| `bambu` | `12,573`; `0.695` / `0.730` | `12,441`; `0.560` / `0.602` |
| `salmon_lr` | `12,554`; `0.614` / `0.634` | `12,753`; `0.548` / `0.565` |
| `NanoCount` | `15,081`; `0.490` / `0.543` | `15,881`; `0.510` / `0.556` |
| **`A549 directcDNA`** *(all expressed ENSTs vs `oarfish`, `n = 32,544 / 34,773`; detected transcripts in parentheses)* | | |
| MAJEC-LR, SG-NEx BAM | `0.665` / `0.764` (`24,005` det) | `0.530` / `0.631` (`23,342` det) |
| **MAJEC-LR, `--junc-bed` realignment** | `0.666` / `0.765` (`23,966` det) | `0.532` / `0.634` (`23,346` det) |
| `oarfish v0.13` (coverage) | `0.612` / `0.713` (`19,454` det) | `0.536` / `0.638` (`19,364` det) |
| **`A549 PCR-cDNA`** *(SG-NEx BAM, shared comparator set, `n = 18,148 / 19,680`)* | | |
| Baseline | `15,750`; `0.660` / `0.733` | `15,500`; `0.509` / `0.597` |
| **MAJEC-LR** | `16,064`; `0.676` / `0.753` | `15,949`; `0.526` / `0.622` |
| `bambu` | `13,391`; `0.580` / `0.674` | `13,495`; `0.493` / `0.590` |
| `salmon_lr` | `13,596`; `0.592` / `0.681` | `13,690`; `0.494` / `0.588` |
| `NanoCount` | `18,148`; `0.404` / `0.507` | `19,680`; `0.429` / `0.547` |

Across both A549 chemistries, `ts:A` resolved strand automatically on `98.1–98.6%` of spliced cDNA reads, and the coverage profile (Section 1.2) was fitted per library (`f_u[5′→3′] = 0.87..1.00..1.99` on directcDNA; `1.30..1.00..2.64` on PCR-cDNA). The edit filter's effect on `FTL`/`FTLP3` processed-pseudogene bleed in these libraries is in Section 7.2, and the runs with other settings are in Appendix A.3.

- **Against Salmon-SR**, `oarfish` and MAJEC-LR are level on the all-transcript comparison (`0.536` / `0.638` vs `0.532` / `0.634` on the realignment and `0.530` / `0.631` on the SG-NEx BAM; every difference is under `0.01`).
- **Against MAJEC-SR**, MAJEC-LR leads `oarfish` (`0.666` vs `0.612` on the realignment; interval `0.048–0.059`), partly through shared method (same annotation and EM).

### 4.2 Human T-Cell PacBio Iso-Seq (`pbmm2`, 4h / 16h / 48h) vs `IsoQuant`

Scored on the genes both tools report, MAJEC-LR's dominant-isoform accuracy is about one point above `IsoQuant`'s against all three Illumina judges; scored on each tool's own genes, the two tie. MAJEC-LR also has the higher fold-change concordance with Illumina and assigns `94%` of primary alignments to annotated transcripts against `IsoQuant`'s `61%`, reporting more transcripts at `>= 5` reads with a smaller confirmed share.

`pbmm2` writes neither `AS`, `de`, nor `ts` tags, making this a clean test of non-`minimap2` BAMs (`--strandedness 1`). The 48h library has `1,585,773` primary alignments (GENCODE v29); `--long_read` snapped `86,846` shifted splice junctions and assigned `1.49M` reads. Without `de:f` the edit filter is skipped and GENCODE v29 has no TE loci, so these runs equal the defaults. The three short-read judges are MAJEC-SR (`--paired_end --strandedness 2 --use_junction_completeness --use_subset_penalty`), Salmon-SR and RSEM-SR on matched Illumina libraries. A gene is scored for top-1 accuracy when the judge has a confident winner (top isoform `>= 5` TPM and `>= 1.5×` the next) and the tool reports the gene. Under the three judges, `6,283` / `5,911` / `5,629` genes have a confident winner; MAJEC-LR reports `6,228` / `5,849` / `5,568` of them and `IsoQuant` `6,007` / `5,626` / `5,367`. The fold-change column compares `4h → 48h` log2 fold changes with Salmon-SR's on transcripts at `>= 5` TPM/CPM.

| Method | `tx > 0` | Isoforms / gene | Top-isoform share | `tx >= 1` (`>= 5`) | Top-1 vs MAJEC-SR | Top-1 vs Salmon-SR | Top-1 vs RSEM-SR | `4h → 48h` LFC $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `46,530` | `2.91` | `0.839` | `32,141` (`16,355`) | `91.2%` | `79.5%` | `78.5%` | `0.829` |
| **MAJEC-LR** | `45,277` | `2.83` | `0.838` | `32,410` (`16,436`) | `91.9%` | `80.3%` | `79.5%` | `0.833` |
| `IsoQuant` | `19,225` | `1.75` | `0.905` | `19,225` (`10,776`) | `92.0%` | `80.5%` | `79.6%` | `0.820` |

Each tool's top-1 accuracy in the table is over the genes it reports, so the two tools are scored on different genes. On those denominators they tie on all three judges (`IsoQuant` ahead by `0.03–0.16` points, with 95% intervals of about `±0.7` points). On the genes both report (`6,007` / `5,623` / `5,363`), MAJEC-LR is ahead on all three judges: `93.0%` vs `92.0%`, `81.4%` vs `80.5%` and `80.6%` vs `79.5%`, differences of `0.9–1.0` points whose intervals exclude zero (`0.5–1.6`, `0.2–1.5`, `0.4–1.7`). MAJEC-LR also scores `205–226` genes that `IsoQuant` does not report, at lower accuracy, which brings its overall figure down to `IsoQuant`'s. Its fold-change concordance is higher (`0.833` vs `0.820`; interval `0.008–0.020`). `IsoQuant` concentrates each gene on fewer isoforms (`1.75` per gene, top isoform `0.905` of the gene, against `2.83` and `0.838` for MAJEC-LR).

**Why MAJEC reports more transcripts than `IsoQuant`.** Checked against the three matched Illumina references, the difference has two parts. A transcript counts as confirmed if it has `>= 1` TPM at 48h in any of them.
1. **EM fractional tail (`0 < count < 1`).** `IsoQuant` reports whole reads, so its smallest nonzero count is `1` (`19,225` transcripts at `> 0` and at `>= 1`). The EM leaves `12,867` transcripts below one read (MAJEC-LR), carrying `2,609` reads (`0.17%` of the library), `19.2%` of them confirmed. Comparing raw `tx > 0` (`45.3k` vs `19.2k`) is therefore misleading; downstream analyses should apply a `>= 1` or `>= 5` read filter.
2. **More reads assigned, and more transcripts at `>= 1` and `>= 5` reads.** `IsoQuant` assigns `967,639` reads to annotated transcripts, `61%` of the `1,585,773` primary alignments, against MAJEC's `1.49M` (`94%`). Its default `unique_only` counting drops the `169,255` reads ambiguous between isoforms, and `60,638` more match no annotated feature. At `>= 5` reads, MAJEC-LR detects `16,436` transcripts, `90.2%` of them confirmed (`95.0%` above `0.1` TPM in `Salmon`), against `IsoQuant`'s `10,776` (`96.1%`). That is `4,466` more confirmed transcripts. Among them are `3,294` transcripts with `>= 5` MAJEC reads and none in `IsoQuant` (`7.0%` of the library); `75.4%` of these are confirmed (`85.3%` above `0.1` TPM in `Salmon`). At `>= 1` read, MAJEC has `32,410` transcripts (`67.6%` confirmed) against `IsoQuant`'s `19,225` (`81.7%`).

At 48h (confirmed = `>= 1` TPM in any of the three Illumina references):

| Method | `>= 5` reads (confirmed) | `>= 1` read (confirmed) | `0 < count < 1`: transcripts, reads (confirmed) | `>= 5` reads, zero in `IsoQuant`: transcripts, share of library (confirmed) |
|---|---:|---:|---:|---:|
| Baseline | `16,355` (`89.8%`) | `32,141` (`67.5%`) | `14,389`, `2,787` (`19.4%`) | `3,367`, `6.8%` (`73.8%`) |
| **MAJEC-LR** | `16,436` (`90.2%`) | `32,410` (`67.6%`) | `12,867`, `2,609` (`19.2%`) | `3,294`, `7.0%` (`75.4%`) |
| `IsoQuant` | `10,776` (`96.1%`) | `19,225` (`81.7%`) | — | — |

The same tables for the runs without priors and with `--lr_fsm_prefer`, and the priors' effect on top-1 accuracy, are in Appendix A.4.

---

## 5. Four Matched Platforms: LongBench SHP77 and H1975

The LongBench study sequenced the same RNA on four platforms, so a quantifier should give the same answer whichever platform it reads; how closely two platforms' estimates agree is the main measure in this section. MAJEC is compared two ways:

- **With LongBench's own quantification** (Sections 5.1 and 5.4), the `Salmon` and `oarfish` matrices LongBench deposited in GEO. Between long-read platforms, MAJEC-LR's transcript estimates agree more closely than LongBench oarfish's. At gene level the two are tied on PacBio vs dRNA, and LongBench oarfish agrees more closely on the two pairs with ONT cDNA.
- **With other long-read tools on identical reads** (Section 5.2). MAJEC-LR agrees with `oarfish` and `bambu` at least as closely as they agree with each other, and its transcript estimates agree across platforms at least as closely as any other tool's. At gene level it ties the leading tools on two platform pairs and trails `oarfish` and `bambu` on PacBio vs ONT cDNA.

MAJEC's gene-level shortfalls come from the small counts it leaves on short transcripts (Section 5.3). Consistency is not accuracy: an estimator that is stable but biased the same way on every platform also scores well here, so these comparisons complement the spike-in truth of Section 3 rather than replace it. The same pattern holds on a held-out line (Section 5.4).

We quantified all four sequencing platforms generated from the same SHP77 small-cell lung cancer RNA (BioProject `PRJNA1171488`) against the full **4,946,405-feature** GENCODE v44 + RepeatMasker annotation:

- **Illumina paired-end** (`SRR30947472`, `52.1M` assigned pairs, STAR `--outFilterMultimapNmax 100`)
- **PacBio Revio HiFi** (`SRR30947491`, `63.2M` reads, `minimap2 --secondary=yes`)
- **ONT RNA004 direct RNA** (`SRR30947482` + top-up `SRR31770141`, `34.8M` reads, `28.1M` primary-mapped, `minimap2 -ax splice -uf --junc-bed`)
- **ONT R10.4.1 PCR-cDNA** (`SRR30947503`, `36.6M` reads, `32.9M` primary-mapped, `minimap2 -ax splice --junc-bed`)

ONT alignments add `--secondary=yes -N 20 -p 0.8 -G 1000k`; PacBio uses `-ax splice:hq -uf --secondary=yes -N 50 -p 0.8`.

The comparator is LongBench's own quantification of the same read sets, deposited in GEO (`GSE303762`): LongBench Salmon (`Salmon v1.10.2`) for Illumina, and LongBench oarfish (`oarfish v0.6.2` in alignment mode, on `minimap2 2.28` transcriptome alignments against GENCODE v44 plus SIRV/Sequins spike-ins) for long reads. The LongBench dRNA matrix pools both dRNA runs. Section 5.4 repeats the main comparisons on a second LongBench line, `H1975`.

**What is compared.** Each library has two sets of estimates, MAJEC's (MAJEC-SR TPM for Illumina, MAJEC-LR CPM for long reads) and LongBench's, and three measures use them:

1. **Agreement between platforms:** the correlation between one pipeline's estimates on two platforms. For example, MAJEC-LR on PacBio against MAJEC-LR on dRNA is set beside LongBench oarfish on PacBio against LongBench oarfish on dRNA. Pairs with Illumina compare each pipeline's short-read tool with its own long-read tool. The two long-read pipelines differ in alignment route (genome vs transcriptome), annotation and `oarfish` version as well as in the quantifier; Section 5.2 runs every tool on the same reads to remove those differences.
2. **Agreement between tools on the same library:** MAJEC-LR against LongBench oarfish.
3. **Agreement with a short-read quantification of the same RNA**, MAJEC-SR or LongBench Salmon. Neither is neutral: MAJEC-SR shares annotation and EM with MAJEC-LR, and LongBench Salmon quantifies in transcriptome space like `oarfish`. Section 5.2 adds two more short-read references.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/lr_4platform_shp77_dark.png">
  <img alt="LongBench SHP77 four-platform comparison: MAJEC 4x4 concordance heatmap using Illumina TPM vs long-read CPM, cross-platform consistency vs LongBench's Salmon and oarfish matrices, and direct MAJEC-LR vs LongBench oarfish hexbin scatter on RNA004 direct RNA." src="figures/lr_4platform_shp77_light.png">
</picture>

**Figure 3. Matched four-platform LongBench SHP77 transcriptome vs LongBench's `Salmon` + `oarfish` matrices.**
- **(a)** MAJEC pairwise transcript concordance across all four matched SHP77 libraries (`n = 67,114` transcripts `>=1 TPM` in MAJEC-SR or LongBench Salmon), comparing MAJEC's **Illumina TPM** against molecule-count **long-read CPM** (lower triangle = Spearman $\rho$, upper triangle = Pearson $r_{\log(1+x)}$).
- **(b)** Cross-platform consistency (`Pearson r` on `log1p`) for MAJEC (MAJEC-SR TPM + MAJEC-LR CPM, blue) versus LongBench's matrices (LongBench Salmon TPM + LongBench oarfish CPM, gray diamonds) across all six platform pairs. MAJEC is higher on all three long-read pairs. Scored against LongBench Salmon, MAJEC-LR tracks LongBench oarfish closely on PacBio and dRNA (`r = 0.503` vs `0.495`; `0.576` vs `0.582`) and trails it on ONT cDNA (`0.562` vs `0.589`). The Illumina rows pair each pipeline with its own short-read tool (MAJEC with MAJEC, `oarfish` with `Salmon`), so part of MAJEC's lead there is shared method (Section 5.1).
- **(c)** Direct tool-to-tool comparison on the same SHP77 RNA004 direct RNA reads (both runs, `34.8M` reads): MAJEC-LR vs LongBench oarfish (`r = 0.919`, `ρ = 0.830` across `67,114` transcripts; `r = 0.970`, `ρ = 0.966` at gene level).

### 5.1 Cross-Platform Transcript and Gene Concordance

MAJEC-LR's transcript estimates agree more closely between long-read platforms than LongBench oarfish's, on all three pairs (by `0.021–0.054`). At gene level the two are tied on PacBio vs dRNA, and LongBench oarfish agrees more closely on the two pairs with ONT cDNA (by `0.011–0.027`).

Each cell is the agreement between one pipeline's estimates on two platforms (measure 1 above): MAJEC's (MAJEC-SR TPM with fragment-length-aware effective lengths, MAJEC-LR CPM) or LongBench's (LongBench Salmon TPM, LongBench oarfish CPM). Scores cover the transcripts (`n = 67,114`) and genes (`n = 19,765`) at `>= 1 TPM` in MAJEC-SR or LongBench Salmon. Bold marks the higher pipeline where the difference is beyond the tie threshold (Section 1.3). The three Illumina rows are not marked: each pairs a pipeline's short-read tool with its own long-read tool, so either pipeline's lead there is partly shared method.

| Platform Pair | **Transcripts** (`n = 67,114`): MAJEC ($\rho$ / $r_{\log 1p}$) | **Transcripts**: LongBench ($\rho$ / $r$) | **Genes** (`n = 19,765`): MAJEC ($\rho$ / $r_{\log 1p}$) | **Genes**: LongBench ($\rho$ / $r$) |
|---|---:|---:|---:|---:|
| **`PacBio HiFi` vs `ONT RNA004 dRNA`** | **`0.869`** / **`0.888`** | `0.843` / `0.867` | `0.889` / `0.876` | `0.891` / `0.876` |
| **`ONT RNA004 dRNA` vs `ONT R10 cDNA`** | **`0.863`** / **`0.853`** | `0.808` / `0.831` | `0.880` / `0.847` | **`0.891`** / **`0.858`** |
| **`PacBio HiFi` vs `ONT R10 cDNA`** | **`0.786`** / **`0.722`** | `0.734` / `0.697` | `0.792` / `0.700` | **`0.819`** / **`0.720`** |
| **`Illumina (TPM)` vs `ONT RNA004 dRNA`** | `0.573` / `0.762` | `0.384` / `0.582` | `0.857` / `0.869` | `0.909` / `0.915` |
| **`Illumina (TPM)` vs `PacBio HiFi`** | `0.512` / `0.672` | `0.341` / `0.495` | `0.776` / `0.767` | `0.833` / `0.819` |
| **`Illumina (TPM)` vs `ONT R10 cDNA`** | `0.539` / `0.706` | `0.415` / `0.589` | `0.769` / `0.786` | `0.833` / `0.831` |

- **MAJEC-LR vs LongBench oarfish on the same library:** `r_log1p = 0.894` (`ρ = 0.782`) on PacBio HiFi, **`0.919` (`ρ = 0.830`)** on native RNA004 dRNA, and `0.909` (`ρ = 0.805`) on ONT R10 cDNA at the transcript level; **`0.964` / `0.970` / `0.964`** at the gene level. Against our own `oarfish v0.13.0` read-mode runs on the same full libraries, MAJEC reaches `0.908` / `0.923` / `0.912`, while the two `oarfish` versions agree with each other at `0.963` / `0.981` / `0.975`.
- **Both long-read tools scored against each Illumina quantification.** Scored against LongBench Salmon, MAJEC-LR is close to LongBench oarfish on PacBio and dRNA (`r = 0.503` vs `0.495`, $\rho$ `0.345` vs `0.341`; `r = 0.576` vs `0.582`, $\rho$ `0.376` vs `0.384`) and lower on ONT cDNA (`r = 0.562` vs `0.589`, $\rho$ `0.368` vs `0.415`); at gene level it is level on PacBio and dRNA (`0.824` vs `0.819`; `0.906` vs `0.915`) and lower on ONT cDNA (`0.800` vs `0.831`). Scored against MAJEC-SR instead, both score higher (`dRNA r = 0.762` / `0.737`, $\rho$ `0.573` / `0.567`; `PacBio 0.672` / `0.635`, $\rho$ `0.512` / `0.509`; `ONT cDNA 0.706` / `0.657`, $\rho$ `0.539` / `0.489`). MAJEC-LR's larger gain there partly reflects shared method (same annotation and EM). At gene level, MAJEC-SR agrees less well with every long-read platform than LongBench Salmon does (`r = 0.869` vs `0.915` against dRNA), because of MAJEC's TPM for transcripts shorter than the fragment length (Section 5.3). Section 5.2 scores every long-read tool against three independent short-read references.
- **The coverage profile (Section 1.2) is fitted per library:** `f_u[5′→3′] = 0.94..1.00..0.77` on PacBio Revio, `0.79..1.00..1.44` on native `RNA004 dRNA`, and `1.46..1.00..0.83` on R10.4.1 ONT cDNA (`98.5%` of spliced reads strand-resolved via `ts:A`).

### 5.2 Long-Read Quantifier Panel on Identical Reads

Five long-read quantifiers were run on the same `10M` reads per platform and compared three ways:

- **With each other:** MAJEC-LR agrees with `oarfish` and `bambu` at least as closely as they agree with each other.
- **Same tool on two platforms:** MAJEC-LR's transcript estimates agree across platforms at least as closely as any other tool's. At gene level it ties the leading tools on two platform pairs and trails `oarfish` and `bambu` on PacBio vs ONT cDNA.
- **With short-read quantifications of the matched Illumina library:** against three references independent of MAJEC, the main tools are within `0.02–0.04` of each other in `r`, and MAJEC-LR is tied lowest by $\rho$.

The gene-level and $\rho$ gaps come from short transcripts (Section 5.3).

Section 5.1 compares two pipelines that differ in alignment route, annotation and `oarfish` version as well as in the quantifier. To compare quantifiers alone, we ran five long-read quantifiers on identical reads. From each SHP77 library's full genome BAM we drew `10M` reads uniformly at random (seeded; all primary records, including unmapped reads). In every draw, each chromosome and each tenth of the file is sampled within `0.5%` of the expected rate. The genome-BAM tools therefore see exactly the full runs' alignments, and the FASTQ for the transcriptome-based tools is recovered from the same reads. Every tool uses GENCODE v44 and its defaults:

- **MAJEC-LR** (genome BAM, same flags as Section 5.1);
- **`oarfish v0.13.0`**, coverage model, in two modes:
  - read mode, which aligns reads to the transcriptome with `rammap` (a Rust reimplementation of `minimap2`);
  - genome-alignment mode, which projects the same genome BAM MAJEC reads onto the annotated transcripts;
- **`bambu 3.12.1`** (`discovery = FALSE`, genome BAM);
- **`IsoQuant 4.1.0`** (quantification only, genome BAM). Its default transcript counting is `unique_only`, so reads ambiguous between isoforms are dropped;
- **`salmon 1.10.3 --ont`** on `minimap2 -ax map-ont -N 100 -p 1.0` transcriptome alignments (`map-hifi` for PacBio). This is the recipe SG-NEx used. With `minimap2`'s default `-p 0.8`, `salmon`'s agreement with every other tool is `0.030–0.057` lower.

Scores use the same transcript and gene universes as Section 5.1, with Pearson `r` on `log1p` CPM; Spearman $\rho$ is given where noted. At `10M` reads, MAJEC–`oarfish` agreement is within `0.003` of its full-depth value in `r` and within `0.025` in $\rho$ on every platform (largest gap: $\rho$ `0.784` vs `0.809` against the genome-BAM mode on ONT cDNA), so the subsample does not change the comparison. On the ONT cDNA subsample, `oarfish`'s read-mode EM stopped at its `1,000`-iteration limit just short of its own convergence threshold (largest relative change `1.7e-3`, threshold `1e-3`); it is used as run.

Median transcript-level agreement of each tool with the five others:

| Tool | PacBio HiFi | ONT RNA004 dRNA | ONT R10 cDNA |
|---|---:|---:|---:|
| MAJEC-LR | `0.906` | `0.919` | `0.905` |
| `oarfish` (read mode) | `0.897` | `0.896` | `0.906` |
| `oarfish` (genome-BAM mode) | `0.894` | `0.919` | `0.895` |
| `bambu` | `0.884` | `0.896` | `0.890` |
| `IsoQuant` | `0.701` | `0.871` | `0.837` |
| `salmon --ont` | `0.852` | `0.812` | `0.880` |

Selected pairs (transcript `r` / gene `r`):

| Pair | PacBio HiFi | ONT RNA004 dRNA | ONT R10 cDNA |
|---|---:|---:|---:|
| MAJEC vs `oarfish` (read mode) | `0.906` / `0.967` | `0.921` / `0.971` | `0.909` / `0.966` |
| MAJEC vs `oarfish` (genome-BAM mode) | `0.907` / `0.954` | `0.919` / `0.961` | `0.905` / `0.957` |
| MAJEC vs `bambu` | `0.917` / `0.969` | `0.931` / `0.969` | `0.916` / `0.963` |
| `oarfish` (read mode) vs `bambu` | `0.884` / `0.962` | `0.896` / `0.965` | `0.890` / `0.962` |
| `oarfish` (genome-BAM mode) vs `bambu` | `0.894` / `0.969` | `0.904` / `0.971` | `0.895` / `0.973` |
| `oarfish` read mode vs genome-BAM mode | `0.939` / `0.971` | `0.948` / `0.976` | `0.936` / `0.972` |
| `oarfish` (read mode) vs `salmon --ont` | `0.897` / `0.990` | `0.852` / `0.986` | `0.906` / `0.982` |
| MAJEC vs `IsoQuant` | `0.701` / `0.821` | `0.871` / `0.925` | `0.837` / `0.909` |
| `oarfish` (genome-BAM mode) vs `IsoQuant` | `0.763` / `0.850` | `0.921` / `0.950` | `0.881` / `0.923` |

- **MAJEC sits near the centre of the panel.** It agrees with `oarfish` (`0.905–0.921`) and `bambu` (`0.916–0.931`) at least as closely as `oarfish` and `bambu` agree with each other (`0.884–0.904`). Its median agreement ties the highest on all three platforms: `0.009` above `oarfish`'s read mode on PacBio, level with its genome-BAM mode on dRNA and `0.001` below its read mode on ONT cDNA. Agreement with other tools measures consensus, not accuracy; Section 3 has the spike-in truth.
- **The alignment route alone costs about `0.05–0.06`:** `oarfish` in read mode (transcriptome alignment) and in genome-BAM mode agree at only `0.936–0.948`.
- **`IsoQuant` depends strongly on the platform.** It agrees with MAJEC, `oarfish` and `bambu` at `0.87–0.92` on dRNA but only `0.70–0.76` on PacBio. It also detects fewer transcripts in the universe: `24–30k`, against `31–37k` for `oarfish`, `bambu` and `salmon`, and `41–45k` for MAJEC, whose count includes the EM's fractional tail (Section 4.2).
- **Gene level:** agreement is `0.95–0.99` among all tools except `IsoQuant` (`0.82–0.95`).

Platform matters more than tool, above all for ONT cDNA. With depth matched at `10M`, the same tool on two platforms agrees at (transcript `r` / transcript $\rho$ / gene `r`):

| Tool | PacBio vs dRNA | dRNA vs ONT cDNA | PacBio vs ONT cDNA |
|---|---:|---:|---:|
| MAJEC-LR | `0.881` / `0.845` / `0.874` | `0.844` / `0.832` / `0.844` | `0.713` / `0.753` / `0.696` |
| `oarfish` (read mode) | `0.869` / `0.841` / `0.878` | `0.826` / `0.780` / `0.851` | `0.690` / `0.704` / `0.708` |
| `oarfish` (genome-BAM mode) | `0.871` / `0.826` / `0.879` | `0.833` / `0.782` / `0.852` | `0.681` / `0.692` / `0.700` |
| `bambu` | `0.857` / `0.806` / `0.883` | `0.807` / `0.750` / `0.847` | `0.686` / `0.683` / `0.712` |
| `IsoQuant` | `0.767` / `0.724` / `0.805` | `0.785` / `0.692` / `0.786` | `0.590` / `0.556` / `0.614` |
| `salmon --ont` | `0.814` / `0.745` / `0.876` | `0.757` / `0.690` / `0.843` | `0.661` / `0.658` / `0.702` |

For MAJEC, `oarfish` and `bambu`, PacBio vs dRNA (`0.86–0.88`) is close to the agreement between tools on one platform (`0.88–0.95`). Pairs involving ONT cDNA fall to `0.81–0.84` (with dRNA) and `0.68–0.71` (with PacBio). At transcript level MAJEC-LR has the highest value on all three pairs, by `0.010–0.023` in `r` and `0.004–0.050` in $\rho$. The smallest margins, both on PacBio vs dRNA, are at the tie threshold (`0.010` in `r` over `oarfish`'s genome-BAM mode) and below it (`0.004` in $\rho$ over its read mode). Its values are slightly below the full-depth ones in Section 5.1 (`0.888` / `0.853` / `0.722`) because `10M` reads carry more counting noise.

At gene level MAJEC-LR's values are the lowest except `IsoQuant`'s on two pairs and second lowest on the third (`0.874` / `0.844` / `0.696`, against `0.876–0.883` / `0.843–0.852` / `0.700–0.712`), but only on PacBio vs ONT cDNA is a gap beyond the tie threshold (behind `oarfish`'s read mode by `0.012` and `bambu` by `0.016`). The cause is the small counts MAJEC leaves on short transcripts; summing only transcripts of `>= 600 bp`, MAJEC-LR ties the leading tools on all three pairs (Section 5.3).

**Long-read vs short-read.** Each long-read tool is scored against four short-read quantifications of the matched Illumina library (long-read CPM vs short-read TPM): MAJEC-SR, and three references independent of MAJEC: our `salmon 1.10.3` and `RSEM 1.2.28` runs and LongBench Salmon (`1.10.2`). Each cell gives transcript `r` / transcript $\rho$ / gene `r`; the independent value is the mean over the three.

| Tool (`10M` reads) | PacBio HiFi: vs MAJEC-SR | PacBio HiFi: vs independent | dRNA: vs MAJEC-SR | dRNA: vs independent | ONT cDNA: vs MAJEC-SR | ONT cDNA: vs independent |
|---|---:|---:|---:|---:|---:|---:|
| MAJEC-LR | `0.669` / `0.514` / `0.766` | `0.545` / `0.397` / `0.830` | `0.760` / `0.573` / `0.867` | `0.618` / `0.434` / `0.913` | `0.700` / `0.529` / `0.784` | `0.591` / `0.419` / `0.802` |
| `oarfish` (read mode) | `0.636` / `0.490` / `0.735` | `0.541` / `0.413` / `0.823` | `0.733` / `0.555` / `0.842` | `0.622` / `0.448` / `0.911` | `0.655` / `0.484` / `0.770` | `0.608` / `0.458` / `0.821` |
| `oarfish` (genome-BAM mode) | `0.639` / `0.483` / `0.740` | `0.554` / `0.420` / `0.811` | `0.729` / `0.541` / `0.839` | `0.633` / `0.457` / `0.895` | `0.655` / `0.483` / `0.769` | `0.609` / `0.465` / `0.808` |
| `bambu` | `0.631` / `0.471` / `0.749` | `0.540` / `0.414` / `0.817` | `0.719` / `0.527` / `0.841` | `0.610` / `0.444` / `0.897` | `0.658` / `0.493` / `0.773` | `0.578` / `0.429` / `0.805` |
| `IsoQuant` | `0.526` / `0.377` / `0.698` | `0.537` / `0.401` / `0.734` | `0.701` / `0.511` / `0.816` | `0.644` / `0.466` / `0.853` | `0.583` / `0.411` / `0.686` | `0.574` / `0.419` / `0.693` |
| `salmon --ont` | `0.608` / `0.483` / `0.739` | `0.480` / `0.361` / `0.822` | `0.661` / `0.516` / `0.839` | `0.504` / `0.359` / `0.905` | `0.657` / `0.499` / `0.768` | `0.546` / `0.400` / `0.810` |

The full libraries give the same picture; that table, which adds LongBench oarfish, is in Appendix A.5.

- **The short-read references disagree with each other at transcript level:** `salmon` vs `RSEM` `0.86`, the two `salmon` runs `0.92`, and MAJEC-SR vs the others only `0.58–0.66`, largely because of MAJEC's TPM for very short transcripts (Section 5.3). At gene level all pairs agree at `0.87–0.99`.
- **Against the independent references, the main long-read tools lie within `0.02–0.04` of each other in `r`.** `oarfish`'s genome-BAM mode is slightly highest on PacBio and ONT cDNA, and `IsoQuant` on dRNA. MAJEC is level with `oarfish`'s read mode and `bambu` on PacBio and dRNA, and between them on ONT cDNA.
- **By $\rho$, MAJEC-LR is at the low end.** It is tied lowest of the five main tools on all three platforms, with `IsoQuant` on PacBio and ONT cDNA and with `bambu` on dRNA (`0.397` / `0.434` / `0.419`, against `0.401–0.420` / `0.444–0.466` / `0.419–0.465`); only `salmon --ont` is lower. This is the short-transcript effect of Section 5.3: on transcripts of `>= 600 bp`, MAJEC-LR is within the range of `oarfish`, `bambu` and `IsoQuant`.
- **At gene level** MAJEC-LR has the highest value on PacBio (`0.830` vs `0.734–0.823` for the others) and dRNA (`0.913` vs `0.853–0.911`), tied with `oarfish`'s read mode and `salmon --ont`, and on ONT cDNA it is slightly below every tool except `IsoQuant` (`0.802` vs `0.805–0.821`).
- **Each reference favours tools built like it.** MAJEC-LR leads against MAJEC-SR mostly through shared method (same annotation and EM); in the same way, our `salmon` run, which like `oarfish` quantifies in transcriptome space, scores both `oarfish` modes above MAJEC-LR on every platform.

### 5.3 Short Transcripts

Two separate effects make MAJEC's values on short transcripts differ from other tools': small long-read counts on transcripts under `600 bp`, and inflated short-read TPM on transcripts under `300 bp`. Both follow from assigning reads by compatibility rather than by a per-read length likelihood, and between them they explain MAJEC's gene-level gaps in Sections 5.1, 5.2 and 5.4.

**Long reads: small counts under `600 bp`.** This is the cost of MAJEC's tight equivalence classes. A read or two can fall in a class compatible only with a short transcript, and the EM has nowhere else to move those counts. At `10M` reads MAJEC-LR gives a small nonzero CPM (median `0.3–0.4`) to `3,683–4,201` transcripts of `300–600 bp` per platform, against `297–3,411` for the other tools. On dRNA and ONT cDNA its share of CPM in that length range is level with theirs (`8.1%` and `20.2%`, against `6.5–9.9%` and `17.9–28.9%`); on PacBio, where short transcripts carry little, MAJEC-LR puts `2.0%` of CPM below `600 bp`, against `0.05–0.59%`. These scattered counts differ between platforms, and summed into genes they lower cross-platform agreement. Summing only transcripts of `>= 600 bp`, with each library renormalised to CPM, MAJEC-LR has the highest or equal-highest gene `r` on all three pairs, within `0.005` of `oarfish`'s read mode and `bambu` (a tie; `10M` reads, Section 5.2):

| Gene `r`, transcripts `>= 600 bp` only | PacBio vs dRNA | dRNA vs ONT cDNA | PacBio vs ONT cDNA |
|---|---:|---:|---:|
| MAJEC-LR | `0.909` | `0.866` | `0.775` |
| `oarfish` (read mode) | `0.906` | `0.863` | `0.770` |
| `oarfish` (genome-BAM mode) | `0.905` | `0.866` | `0.760` |
| `bambu` | `0.907` | `0.864` | `0.770` |
| `IsoQuant` | `0.831` | `0.797` | `0.685` |
| `salmon --ont` | `0.899` | `0.861` | `0.761` |

The same counts lower MAJEC-LR's Spearman $\rho$ against the independent short-read references of Section 5.2. On transcripts under `600 bp`, its $\rho$ is `0.077` / `0.159` / `0.171` (PacBio / dRNA / ONT cDNA), against `0.166–0.194` / `0.168–0.236` / `0.220–0.264` for the other five tools. On transcripts of `>= 600 bp` it is within the range of `oarfish`, `bambu` and `IsoQuant` (`0.434` vs `0.418–0.448`; `0.466` vs `0.466–0.494`; `0.445` vs `0.436–0.483`), below both `oarfish` modes on all three platforms, and above `salmon --ont`. The full libraries give the same picture.

**Short reads: TPM under `300 bp`.** TPM divides each transcript's reads by an effective length that shrinks towards zero as the transcript approaches the fragment length (SHP77 Illumina: mean fragment `214 bp`). Transcripts under `300 bp` receive `0.45%` of MAJEC's reads and `0.38%` of `salmon`'s (RSEM `0.23%`), but `16.2%` of MAJEC's TPM (`salmon` `8.7%`, RSEM `6.7%`), while the matched long reads put them at only `1.4–2.7%` of molecules. All shares are over GENCODE transcripts, with TPM renormalised after dropping TE and other features. Two effects contribute about equally:

- **Shared by every effective-length quantifier (`8.8%` of MAJEC's TPM, on `1,663` transcripts that `salmon` also gives reads; `salmon`'s total is `8.7%`).** Real, abundant short mRNAs, confirmed by tens of thousands of long reads, get TPM far above their molecule fraction. Mitochondrial `MT-ATP8` (`207 bp`) gets `42,160` TPM in MAJEC, `42,607` in `salmon` and `37,324` in RSEM; `MT-ND4L` (`297 bp`) gets `28,903`, `26,933` and `20,583`. Counts are right; the TPM is not. `MT-ATP8`'s TPM share is `21–28×` its share of direct-RNA and PacBio molecules in MAJEC and in `salmon` alike (`MT-ND4L`: `2–9×`); ONT cDNA has almost no mitochondrial reads (`0.006%` for `MT-ATP8`), so it gives no usable ratio.
- **Specific to MAJEC (`7.4%`, on `1,543` transcripts that `salmon` gives no reads).** MAJEC's EM assigns reads by compatibility, not by a per-fragment length likelihood, so it keeps reads on features shorter than most fragments. The visible cost is `78–81 bp` processed-pseudogene fragments absorbing parent-gene multimappers. `RPL41P1` (`81 bp`) gets `8,209` reads and `34,636` TPM in MAJEC, `0` in `salmon` and RSEM, and `153` dRNA and `0` PacBio reads, because long reads go to the parent `RPL41`; `RPL41P5` (`78 bp`) gets `336` reads and `1,467` TPM. This is the short-read counterpart of the `FTL`/`FTLP3` bleed that `--lr_max_edit_diff` removes for long reads, and a candidate for a `0.3.x` fix.

Keeping reads on short features is deliberate: it is what lets MAJEC quantify short TE loci such as `~300 bp` `Alu` and `MIR` insertions. RSEM gives features with zero effective length no reads at all, counts as well as TPM: its `6,254` such transcripts on SHP77 hold `11` expected counts in total. For gene-level TPM summaries or comparisons with long-read molecule counts, use counts or exclude transcripts under ~`300 bp`. This is also why MAJEC-SR's gene-level agreement with long reads (Section 5.1) is below LongBench Salmon's. With transcripts under `300 bp` dropped from both Illumina TPMs (and the expressed gene set reselected, `18,775` genes), MAJEC's Illumina-vs-long-read gene $\rho$ becomes `0.921` / `0.836` / `0.823` (dRNA / PacBio / ONT cDNA) against `0.916` / `0.830` / `0.828` for LongBench's matrices, from `0.857` / `0.776` / `0.769` against `0.909` / `0.833` / `0.833` with all transcripts.

### 5.4 Held-Out Replication: LongBench H1975

On the held-out line the SHP77 pattern repeats. MAJEC-LR's transcript estimates agree more closely between long-read platforms than LongBench oarfish's (by `0.014–0.055`); at gene level the two are tied on PacBio vs dRNA, and LongBench oarfish agrees more closely on the pairs with ONT cDNA. Fold changes between the two lines (H1975 vs SHP77) give the same result: MAJEC-LR's agree more closely between long-read platforms at transcript level, and the two are tied at gene level.

The `--long_read` defaults were chosen on SHP77 (Sections 7.1, 7.2 and 9). After the code and defaults were frozen, we repeated the analysis on a second LongBench line from the same BioProject, the lung adenocarcinoma line `H1975`, with SHP77's alignment commands, annotation and MAJEC flags:

- Illumina paired-end `SRR30947507` (`64.9M` pairs);
- PacBio Revio HiFi `SRR30947499` (`47.2M` primary-mapped reads);
- ONT RNA004 direct RNA `SRR30947490` + top-up `SRR31770145` (`26.5M` primary-mapped);
- ONT R10.4.1 PCR-cDNA `SRR30947471` (`38.3M` primary-mapped).

The comparator is again LongBench's matrices for the same read sets (LongBench Salmon and LongBench oarfish; `GSM9135488`, `GSM9135496`, `GSM9135472`, `GSM9135480`), and the universe is built as in Section 5.1 (`n = 57,908` transcripts, `17,320` genes):

| Platform Pair | **Transcripts**: MAJEC ($\rho$ / $r_{\log 1p}$) | **Transcripts**: LongBench ($\rho$ / $r$) | **Genes**: MAJEC ($\rho$ / $r_{\log 1p}$) | **Genes**: LongBench ($\rho$ / $r$) |
|---|---:|---:|---:|---:|
| **`PacBio HiFi` vs `ONT RNA004 dRNA`** | **`0.886`** / **`0.902`** | `0.866` / `0.888` | `0.899` / `0.886` | `0.904` / `0.891` |
| **`ONT RNA004 dRNA` vs `ONT R10 cDNA`** | **`0.883`** / **`0.874`** | `0.828` / `0.848` | `0.890` / `0.867` | **`0.902`** / **`0.878`** |
| **`PacBio HiFi` vs `ONT R10 cDNA`** | **`0.813`** / **`0.765`** | `0.766` / `0.742` | `0.815` / `0.736` | **`0.843`** / **`0.759`** |
| **`Illumina (TPM)` vs `ONT RNA004 dRNA`** | `0.611` / `0.791` | `0.371` / `0.574` | `0.874` / `0.879` | `0.926` / `0.929` |
| **`Illumina (TPM)` vs `PacBio HiFi`** | `0.550` / `0.707` | `0.337` / `0.501` | `0.794` / `0.779` | `0.862` / `0.844` |
| **`Illumina (TPM)` vs `ONT R10 cDNA`** | `0.584` / `0.746` | `0.413` / `0.591` | `0.792` / `0.812` | `0.855` / `0.854` |

- **Platform pairs.** MAJEC is higher on all three long-read pairs at transcript level. At gene level the two are tied on PacBio vs dRNA (`0.005` in `r`), and LongBench's matrices are higher on the pairs with ONT cDNA (by `0.010–0.023`) and on the Illumina pairs, there because of MAJEC-SR's short-transcript TPM (Section 5.3). As in Section 5.1, the Illumina rows pair each pipeline with its own short-read tool.
- **MAJEC-LR vs LongBench oarfish on the same library:** `r_log1p = 0.915` / `0.927` / `0.910` (PacBio / dRNA / ONT cDNA) at transcript level and `0.980` / `0.973` / `0.966` at gene level (SHP77: `0.894` / `0.919` / `0.909`). Scored against LongBench Salmon, MAJEC-LR is level with LongBench oarfish on PacBio by `r` (`0.503` vs `0.501`; gene `r` `0.844` for both) and ahead by $\rho$ (`0.350` vs `0.337`). On dRNA it is marginally lower by `r` (`0.564` vs `0.574`; gene `0.918` vs `0.929`) and level by $\rho$ (`0.368` vs `0.371`), and on ONT cDNA it is lower (`r = 0.559` vs `0.591`, $\rho$ `0.362` vs `0.413`, gene `0.824` vs `0.854`).

**Fold changes between the two lines.** Most analyses compare conditions, so we also computed per-platform `log2((H1975 + 1) / (SHP77 + 1))` (TPM for Illumina, CPM for long reads) on the `80,374` transcripts (`21,457` genes) expressed `>= 1 TPM` in any of the four Illumina quantifications (MAJEC-SR and LongBench Salmon, in each line), then correlated each pipeline's fold changes between two platforms, as in the tables above (Pearson `r`):

| Platform Pair | Transcripts: MAJEC | Transcripts: LongBench | Genes: MAJEC | Genes: LongBench |
|---|---:|---:|---:|---:|
| `PacBio HiFi` vs `ONT RNA004 dRNA` | **`0.888`** | `0.863` | `0.933` | `0.924` |
| `ONT RNA004 dRNA` vs `ONT R10 cDNA` | **`0.849`** | `0.820` | `0.903` | `0.895` |
| `PacBio HiFi` vs `ONT R10 cDNA` | **`0.763`** | `0.734` | `0.840` | `0.832` |
| `Illumina` vs `ONT RNA004 dRNA` | `0.761` | `0.655` | `0.883` | `0.911` |
| `Illumina` vs `PacBio HiFi` | `0.730` | `0.638` | `0.854` | `0.875` |
| `Illumina` vs `ONT R10 cDNA` | `0.686` | `0.603` | `0.813` | `0.839` |

Between long-read platforms, MAJEC's fold changes agree more closely than LongBench oarfish's at transcript level (`+0.025–0.029`) and are tied with it at gene level (differences under `0.01`). Between Illumina and long reads LongBench's matrices lead at gene level, and the transcript-level Illumina rows again share method within each pipeline.

The Telescope comparison of Section 6 is also repeated on the H1975 Illumina library, in Section 6.3.

---

## 6. Transposable Elements: Checking Telescope and MAJEC Calls with Long Reads

Long reads from the same RNA show that Telescope's TE calls inside annotated sense exons are almost all host-gene transcripts (`97.7%` of PacBio and `98.6%` of direct-RNA reads at its top `500` protein-coding loci). MAJEC-SR's joint gene + TE EM removes `93.9%` of Telescope's protein-coding exonic TE counts while staying within `8%` of Telescope outside sense exons. Intronic TE calls are a blind spot for both: most long reads at Telescope's intronic-sense loci are host pre-mRNA, which no short-read method can see.

[Lim and Firestone (2026)](https://doi.org/10.1093/bioinformatics/btag737) showed on FaDu cells that the `1.1%` of TE loci overlapping annotated exons carry `43%` of Telescope's TE signal, and that MAJEC's joint gene + TE EM reduces this to `5%`. That comparison used refGene gene models and classified exon overlap without regard to strand, which the paper notes leaves loci overlapping antisense genes ambiguous. It allowed that part of the exonic signal could be genuine TE transcription, and supported the host-gene reading with a simulation in which no TEs were transcribed. This section repeats the comparison in a second system with strand resolved (GENCODE v44; SHP77 in Section 6.1, H1975 in Section 6.3) and tests the host-gene reading directly with long reads from the same RNA (Section 6.2).

TE-only quantifiers such as Telescope assign reads across a TE-only annotation without competing gene models. To test what fraction of Telescope's exonic and intronic TE calls on short-read RNA-seq come from host-gene transcripts, we ran canonical **Telescope (`v1.0.3+48.g4cf1859`, `--stranded_mode RF`)** on the exact same name-collated SHP77 Illumina BAM (`SRR30947472`, `63.56M` pairs) using the exact same `4,693,511` RepeatMasker TE loci exported from MAJEC's annotation (Figure 4; run times are in Section 8).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/lr_telescope_audit_dark.png">
  <img alt="Long-read audit of Telescope vs MAJEC on LongBench SHP77: share of total TE counts by genomic context, PacBio HiFi and ONT RNA004 direct RNA read composition across Telescope top 500 loci per stratum, and per-locus Telescope vs MAJEC-SR scatter for exonic vs intergenic loci." src="figures/lr_telescope_audit_light.png">
</picture>

**Figure 4. Long-read check of Telescope vs MAJEC TE quantification on SHP77.**
- **(a)** Share of total TE counts falling in each GENCODE v44 genomic context: `42.1%` of Telescope's TE counts sit inside annotated sense exons (`33.15%` protein-coding + `8.97%` noncoding), compared with `6.1%` in MAJEC-SR (`−93.9%` on protein-coding sense exons) and `1.9%` in MAJEC-LR on PacBio.
- **(b)** Long-read composition across Telescope's top `500` called TE loci per stratum (`<=200` primary sense reads/locus) on both PacBio Revio HiFi (`PB`) and native ONT RNA004 direct RNA (`dRNA`). On protein-coding sense exons, `97.7%` of PacBio reads (`74.9%` spliced) and `98.6%` of dRNA reads (`77.6%` spliced) are host-gene transcripts.
- **(c)** Per-locus short-read counts (`Telescope SR` vs `MAJEC-SR`, `log10(1 + count)`) across Telescope's top `500` protein-coding sense-exonic loci (vermilion, collapsing toward `0` in MAJEC-SR: `YWHAZ`, `HSPA8`, `NCR3LG1`) versus top `500` strictly intergenic `>5 kb` loci (teal, staying concordant along the diagonal: `L1PA6_dup3351`, `L1PA4_dup10695`).

### 6.1 Genomic-Context Breakdown of Called TEs (Telescope vs MAJEC-SR vs MAJEC-LR)

| GENCODE v44 Context | Telescope Share (% TE counts) | MAJEC-SR Share | MAJEC-LR (PacBio) Share | Telescope Loci ($\ge 10$) | MAJEC-SR Loci ($\ge 10$) | MAJEC-LR Loci ($\ge 10$) | `MAJEC_SR / Telescope` | Telescope Calls `<1` in MAJEC-SR / MAJEC-LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`exonic_pc_sense`** | **`33.15%`** | **`3.12%`** | **`0.86%`** | **`14,020`** | `1,455` | `203` | **`0.061`** | **`80.3%` / `97.5%`** |
| **`exonic_noncoding_sense`** | **`8.97%`** | **`2.94%`** | **`1.05%`** | **`4,589`** | `992` | `223` | **`0.219`** | **`62.4%` / `90.6%`** |
| `exonic_antisense` | `1.64%` | `2.69%` | `1.80%` | `1,454` | `1,593` | `566` | `1.077` | `0.1%` / `54.5%` |
| `intronic_sense` | `36.35%` | `59.13%` | `61.41%` | `34,563` | `38,034` | `21,233` | `1.059` | `0.1%` / `58.6%` |
| `intronic_antisense` | `6.71%` | `10.91%` | `9.97%` | `4,949` | `5,464` | `2,927` | `1.060` | `0.1%` / `45.5%` |
| `near_gene_5kb` | `6.66%` | `10.80%` | `5.37%` | `5,119` | `5,649` | `1,675` | `1.057` | `0.2%` / `52.6%` |
| `intergenic_gt5kb` | `6.53%` | `10.40%` | `19.54%` | `4,845` | `5,289` | `5,941` | `1.035` | `0.1%` / `33.8%` |

The shares are computed on the loci with `>= 5` counts in any method (`3.79M` of Telescope's `4.20M` TE counts); the last three columns use the loci Telescope calls with `>= 10` counts. On the first set, `42.12%` of Telescope's TE counts lie inside annotated sense exons. Its `18,609` called sense-exonic loci hold `1,551,248` counts (`1,226,527` protein-coding, `324,721` noncoding). Joint gene+TE EM in MAJEC-SR removes **`93.9%`** of Telescope's protein-coding exonic TE counts (`MAJEC_SR/Tel = 0.061`, `80.3%` set to `<1` count) and `78.1%` of its noncoding exonic counts (`0.219`), while staying `1.035–1.077×` Telescope (`<= 0.2%` zeroed) outside sense exons.

### 6.2 Long-Read Evidence at Telescope's Top-Called TE Loci

We inspected up to `200` primary sense-strand full-length reads crossing each of Telescope's top `500` called loci ($\ge 20$ counts) per stratum on **two independent long-read chemistries**: **PacBio Revio HiFi** (`SRR30947491`) and **native ONT RNA004 direct RNA** (`SRR30947482`, zero RT/PCR). A locus is scored when it has `>= 5` such reads. Reads are classed as *spliced* (a splice junction in the alignment), *genic* (spliced, or unspliced but spanning a host exon or extending `> 500 bp` beyond the TE with `< 25%` of the read inside it) and *TE-confined* (`>= 50%` of aligned bases inside the TE and no splicing); the rest are unclassified.

| Genomic Context | **PacBio**: Loci Scored | **PacBio**: Spliced / Genic / TE-Confined | **PacBio**: Loci $\ge 50\%$ Genic | **dRNA**: Loci Scored | **dRNA**: Spliced / Genic / TE-Confined | **dRNA**: Loci $\ge 50\%$ Genic | Median Read-in-TE Frac (PB / dRNA) |
|---|---:|---|---:|---:|---|---:|---:|
| **`exonic_pc_sense`** | `496` | **`74.9%` / `97.7%` / `2.2%`** | **`98.6%`** | `495` | **`77.6%` / `98.6%` / `1.4%`** | **`98.6%`** | `0.087` / `0.085` |
| **`exonic_noncoding_sense`** | `495` | `64.8%` / `92.6%` / `6.4%` | `93.9%` | `445` | `68.2%` / `95.7%` / `4.1%` | `96.9%` | `0.159` / `0.141` |
| `exonic_antisense` | `484` | `41.1%` / `78.2%` / `16.5%` | `78.9%` | `230` | `47.2%` / `93.2%` / `3.6%` | `94.8%` | `0.124` / `0.063` |
| `intronic_sense` | `492` | `44.5%` / `67.1%` / `25.0%` | `67.5%` | `331` | `60.2%` / `90.1%` / `6.6%` | `90.0%` | `0.253` / `0.105` |
| `intronic_antisense` | `486` | `35.5%` / `67.0%` / `24.2%` | `64.0%` | `325` | `50.1%` / `88.8%` / `6.1%` | `88.6%` | `0.202` / `0.087` |
| `near_gene_5kb` | `481` | `47.0%` / `77.1%` / `14.5%` | `75.7%` | `344` | `53.9%` / `88.9%` / `5.3%` | `88.1%` | `0.182` / `0.098` |
| `intergenic_gt5kb` | `476` | `42.0%` / `62.0%` / **`29.4%`** | `56.7%` | `244` | `65.4%` / `86.7%` / `7.4%` | `85.7%` | **`0.376`** / `0.159` |

Six of Telescope's `22` highest-count loci, chosen to show each outcome (PacBio reads: `200` per locus); all `22` are in Appendix A.6:

| Locus | Context / Host | Length | Telescope SR | MAJEC-SR | MAJEC-LR (PacBio) | PacBio Reads: Spliced / Genic / TE-Confined | Median Read-in-TE Frac |
|---|---|---:|---:|---:|---:|---|---:|
| `MER34B-int_dup351` | Exonic / `YWHAZ` | `318 bp` | `7,040` | `0.0` | `0.0` | `68.0%` / `100.0%` / `0.0%` | `0.109` |
| `MamRTE1_dup6654` | Exonic / `HSPA8` | `123 bp` | `6,301` | `0.0` | `0.0` | `100.0%` / `100.0%` / `0.0%` | `0.050` |
| `HUERS-P3-int_dup466` | Exonic / `NCR3LG1` | `6,007 bp` | `3,852` | `501.2` | `0.0` | `100.0%` / `100.0%` / `0.0%` | `0.477` |
| `L1PA6_dup4692` | Exonic / `SLC38A1` | `6,138 bp` | `3,988` | `3,930.9` | `1,428.7` | `22.0%` / `95.0%` / `5.0%` | `0.207` |
| `L1PA5_dup10351` | Intergenic (`>5 kb`) | `723 bp` | `1,608` | `1,667.8` | `623.1` | `100.0%` / `100.0%` / `0.0%` | `0.126` |
| `L1PA6_dup3351` | Intergenic (`>5 kb`) | `6,022 bp` | `1,098` | `984.8` | `713.7` | `7.0%` / `11.0%` / `84.5%` | `1.000` |

- **Protein-coding exons.** Of Telescope's `12` highest-count protein-coding exonic loci, MAJEC-SR gives fewer than one count to `9` and MAJEC-LR (PacBio) to `11`; on all `12`, `95–100%` of PacBio reads are host-gene transcripts. Two are missed. At the `6 kb` `HUERS-P3-int_dup466` in `NCR3LG1`, MAJEC-SR keeps `501` of Telescope's `3,852` counts, although every PacBio read is spliced `NCR3LG1` mRNA; MAJEC-LR gives it none. At the `6.1 kb` `L1PA6_dup4692` in `SLC38A1`, Telescope (`3,988`), MAJEC-SR (`3,931`) and MAJEC-LR (`1,429`) all keep counts, although `95%` of PacBio reads are host-gene transcripts and only `5%` are TE-confined.
- **Intergenic loci.** On Telescope's `10` highest-count intergenic loci, Telescope and MAJEC-SR agree (`0.9–1.1×`, except `L1PA12_dup198` at `0.5×`). The `6 kb` `L1PA6_dup3351` and `L1PA4_dup10695` are `85–92%` TE-confined on PacBio, and `L1PA12_dup198` `53%`.

The long reads show two more things:
1. **Intronic pre-mRNA contamination cannot be seen by short reads alone.** On `intronic_sense`, Telescope and MAJEC-SR necessarily agree (`MAJEC_SR/Tel = 1.059`) because a 100 bp intronic read cannot see flanking exons 2 kb away; full-length PacBio HiFi (`67.1%` genic) and native RNA004 dRNA (`90.1%` genic) reveal that most intronic TE calls come from host-gene pre-mRNAs / retained introns, and with `--lr_te_min_frac 0.25` MAJEC-LR (PacBio) gives fewer than one count to `58.6%` of Telescope's intronic-sense calls. The paper's joint model likewise left intronic counts essentially unchanged (`r = 0.96` against TE-only, median log2FC `0.00`). This is a blind spot of short reads in any method, not agreement on the truth: intronic TE changes called from short reads, by MAJEC-SR as by Telescope, may partly reflect host pre-mRNA.
2. **Short "intergenic" TEs frequently sit inside unannotated spliced transcripts.** All six top-10 intergenic loci shorter than `800 bp` (`L1PA5_dup10351`, `MLT1C_dup7967`, `L1MC5_dup13416`, `MLT2B2_dup993`, `HERV16-int_dup1468`, `HERV9-int_dup73`) have no TE-confined PacBio reads; `54–100%` of their reads are spliced (`med_frac 0.059–0.249`). MAJEC-SR keeps their counts, as Telescope does, and MAJEC-LR keeps `167–885` counts on four of them. The `6 kb` intergenic `L1PA6`/`L1PA4` loci, by contrast, are `85–92%` TE-confined (`med_frac 1.000`).

### 6.3 Held-Out Line: H1975

Running Telescope with the same settings on the H1975 Illumina library (Section 5.4), `53.6%` of its TE counts fall inside annotated sense exons, against `43.3%` for SHP77 computed the same way (loci with `>= 5` counts in Telescope or MAJEC-SR; Section 6.1's `42.1%` also admits loci with `>= 5` MAJEC-LR counts, and no long-read MAJEC run enters the H1975 comparison). MAJEC-SR removes `94.9%` of Telescope's protein-coding exonic TE counts (SHP77: `93.9%`) and stays at `1.01–1.06×` Telescope on every other stratum (antisense-exonic, intronic, intergenic).

Fold changes between the two lines show what this does to a comparison. For the `16,249` protein-coding sense-exonic TE loci with `>= 10` Telescope counts in either line, Telescope's TE fold change tracks the host gene's (Spearman $\rho$ = `0.73`; host fold change from MAJEC-SR gene TPM), whereas MAJEC-SR's does much less ($\rho$ = `0.24`). Telescope calls `1,768` of these loci changed more than 2-fold between the lines, and in `81%` of them the host gene also changed more than 2-fold in the same direction. MAJEC-SR calls `107`, of which `71%` move with their host; these data cannot tell co-regulated TE transcription from residual host-gene reads.

---

## 7. Long-Read TE and Paralog Guards

Both guards cut long-read false positives without losing autonomous TEs. In simulation, together they cut off-target TE counts from `1,897` to `52` (PacBio) and put young `L1HS` and `HERVK` reads on the exact locus at `97–100%`; on deep PacBio the TE guard cuts TE mass from `10.67%` to `3.38%` and raises agreement with Illumina on the TE loci that every setting keeps; on A549 the edit filter removes `FTLP3` processed-pseudogene bleed (`18.9%` to `0.5%`).

Two filters run by default under `--long_read`. `--lr_te_min_frac` stops long genic reads from being shared with short TEs they merely overlap, and `--lr_max_edit_diff` stops secondary alignments to diverged paralogs and processed pseudogenes from competing with a read's best alignment. Sections 7.1 and 7.2 show their effect on the full SHP77 libraries of Section 5; Section 7.3 tests them on simulated reads of known origin.

### 7.1 Why `--lr_te_min_frac 0.25` Is the Default

On the TE loci that every setting keeps, agreement between deep PacBio and matched Illumina peaks at `te = 0.25–0.375`; `0.25` keeps `53%` more scorable loci than `0.375`, so it is the default. In simulation it cuts off-target TE counts from `877` to `52` (PacBio) without losing autonomous TEs.

Five values of `--lr_te_min_frac` (`0`, `0.10`, `0.25`, `0.375`, `0.50`), all with the default `--lr_max_edit_diff 3`, on all `63.2M` SHP77 PacBio reads vs matched SHP77 Illumina (`52.1M` pairs). The filter keeps a TE as a candidate for a read only if at least the given fraction of the read's aligned bases fall inside that TE, so a `2.5 kb` read across a `1 kb` LTR (`40%`) is kept at `0.25` and dropped at `0.50`. The default was chosen earlier, from `0`, `0.25` and `0.50` run with different secondary filters (Appendix A.7); the other four `edit=3` arms were run afterwards on the same code. Illumina is a comparator here, not truth: its intronic TE counts include host pre-mRNA reads (Section 6.2).

Higher thresholds keep fewer loci (`45,336 → 11,061` with `>= 5` reads in both libraries), dropping mostly TEs under `600 bp` and intronic TEs, which agree less with Illumina, and that selection alone raises agreement. To separate it from better estimates, Spearman $\rho$ with Illumina on the `10,299` loci that every arm keeps:

| Arm (same `10,299` loci) | Overall $\rho$ | `intronic_sense` (`5,503`) | `intergenic_gt5kb` (`2,160`) | Intergenic `600–1.5k` (`602`) | Intergenic `1.5–4 kb` (`715`) | Intergenic `>4 kb` (`778`) |
|---|---:|---:|---:|---:|---:|---:|
| `te=0 edit=3` | `0.334` | `0.255` | `0.412` | `0.298` | `0.309` | `0.667` |
| `te=0.10 edit=3` | `0.348` | `0.274` | `0.424` | `0.332` | `0.329` | `0.672` |
| **`te=0.25 edit=3` (default)** | `0.365` | `0.288` | `0.449` | `0.377` | `0.353` | `0.667` |
| `te=0.375 edit=3` | `0.371` | `0.292` | `0.457` | `0.367` | `0.350` | `0.666` |
| `te=0.50 edit=3` | `0.352` | `0.279` | `0.425` | `0.271` | `0.335` | `0.667` |

- **On the same loci, agreement peaks at `0.25–0.375`.** Overall $\rho$ goes `0.334 → 0.348 → 0.365 → 0.371 → 0.352` from `te=0` to `0.50`. Intergenic `600–1,500 bp` and `1.5–4 kb` TEs peak at `0.25` (`0.377`, `0.353`), and `0.50` is below `0.25` in every column except `>4 kb`. On intergenic `>4 kb` TEs the TE fraction makes no difference (`0.666–0.672`); the edit filter does (`0.647 → 0.667` at `te=0`; Appendix A.7).
- **`0.25` vs `0.375`.** On the same loci they are within `0.01`, a tie (Section 1.3): `0.375` is ahead overall, intronic and on `intergenic_gt5kb` (by `0.004–0.008`), `0.25` on intergenic `600 bp–4 kb` (by `0.003–0.010`). `0.25` keeps `53%` more scorable loci (`21,872` vs `14,328`), `1.6×` the TE mass (`3.38%` vs `2.11%`) and `17%` more intergenic `600–1,500 bp` loci (`1,076` vs `917`). It is the default for that sensitivity; `0.375` is a reasonable stricter setting.

On each arm's own loci (`>= 5` reads in both libraries):

| Arm (`SHP77 PacBio`) | Active Features | TE Mass | Shared TE $\rho$ (overall, `n`) | `intronic_sense` $\rho$ | `intergenic_gt5kb` $\rho$ | Intergenic `600–1.5k` $\rho$ (`n`) | Intergenic `1.5–4 kb` $\rho$ (`n`) | Intergenic `>4 kb` $\rho$ (`n`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Illumina (MAJEC-SR) | — | `5.76%` | — | — | — | — | — | — |
| `te=0 edit=3` | `1,314,350` | `10.67%` | `0.261` (`45,336`) | `0.190` | `0.372` | `0.348` (`1,031`) | `0.319` (`801`) | `0.669` (`803`) |
| `te=0.10 edit=3` | `889,215` | `7.55%` | `0.283` (`38,816`) | `0.212` | `0.397` | `0.397` (`1,128`) | `0.322` (`819`) | `0.668` (`796`) |
| **`te=0.25 edit=3` (default)** | `473,837` | `3.38%` | `0.310` (`21,872`) | `0.235` | `0.409` | `0.416` (`1,076`) | `0.337` (`835`) | `0.663` (`795`) |
| `te=0.375 edit=3` | `326,846` | `2.11%` | `0.339` (`14,328`) | `0.263` | `0.427` | `0.381` (`917`) | `0.343` (`815`) | `0.663` (`796`) |
| `te=0.50 edit=3` | `275,654` | `1.51%` | `0.349` (`11,061`) | `0.278` | `0.417` | `0.289` (`692`) | `0.304` (`776`) | `0.664` (`792`) |

- **Against `te=0`:** `0.25` removes `11.92M` passenger-TE overlaps and cuts TE mass from `10.67%` to `3.38%`. By TE length it is above `te=0` at `300 bp–4 kb` and level at `>4 kb` (`0.585` vs `0.588`); under `300 bp` it keeps `1,513` of `19,617` loci (`0.178` vs `0.184`).
- **Against `0.50`:** `0.50` keeps about half the scorable loci of `0.25` (`11,061`) and `45%` of its TE mass (`1.51%`), removing TE candidates that cover `25–50%` of a read's aligned bases. Strictly intergenic `600–1,500 bp` loci fall from `1,076` to `692` and their $\rho$ from `0.416` to `0.289`. By TE length it is lower at `600 bp–4 kb`, level at `>4 kb` (`0.588` vs `0.585`) and higher at `300–600 bp` (`0.265` vs `0.226`, on `525` of `7,166` loci); it keeps `9` loci under `300 bp`. The arms with `de=0.02` show the same pattern (Appendix A.7).
- **In the simulation** (Section 7.3, with the edit filter), `te=0`, `0.25` and `0.50` recover the autonomous TEs identically (exact-locus recall `98.0%` PacBio, `93.0%` ONT); `0.25` cuts off-target TE counts from `877` to `52` (PacBio) and `997` to `148` (ONT) and raises the share of host-gene reads on their true host from `93.0%` to `98.7%` on both. `0.50` gives the same results as `0.25`, so the simulation does not separate them.

### 7.2 Why `--lr_max_edit_diff 3` Is the Default

The edit filter removes processed-pseudogene bleed and most multimapping on deep PacBio. On the SHP77 libraries it never lowers agreement with either Illumina quantification or with LongBench oarfish: the gains are largest at gene level (up to `0.035` in `r`) and mostly below the tie threshold at transcript level, and transcript-level agreement between long-read platforms moves by at most `0.004`.

On the full SHP77 libraries, switching the secondary filter from `--lr_max_de_diff 0.02` to `--lr_max_edit_diff 3` changes the following:

- **63.2M PacBio HiFi:** full-length intergenic `>4 kb` TE Spearman $\rho$ rises from `0.638` (`de=0.02`) and `0.651` (`de=0.005`) to **`0.663`** (`n = 795`), and multimapper reads drop `88%` (`3.43M → 0.43M`).
- **34.8M ONT RNA004 dRNA & 36.6M ONT R10.4.1 cDNA:** multimapper EqCs fall by `54%` on dRNA (`49,834 → 22,842`) and `59%` on ONT cDNA (`111,390 → 45,316`). TE-level agreement with Illumina does not move consistently: `intergenic_gt5kb` $\rho$ goes `0.350 → 0.359` on dRNA (`~850` loci) and `0.184 → 0.175` on ONT cDNA (`~880` loci).
- **Transcript and gene agreement** (`de=0.02 → edit=3`; `67,114` transcripts and `19,765` genes expressed `>=1 TPM` in MAJEC-SR or LongBench Salmon; in long-read pairs both libraries switch filter). Agreement with both Illumina quantifications and with LongBench oarfish on the same reads rises in every comparison except PacBio vs MAJEC-SR transcript $\rho$, which is unchanged. Between long-read platforms, transcript-level agreement moves by at most `0.004` in either direction.

| Comparison | Transcript $\rho$ | Transcript $r_{\log 1p}$ | Gene $\rho$ | Gene $r_{\log 1p}$ |
|---|---:|---:|---:|---:|
| PacBio vs MAJEC-SR | `0.512 → 0.512` | `0.669 → 0.672` | `0.772 → 0.776` | `0.761 → 0.767` |
| PacBio vs LongBench Salmon | `0.338 → 0.345` | `0.495 → 0.503` | `0.824 → 0.835` | `0.810 → 0.824` |
| PacBio vs LongBench oarfish | `0.777 → 0.782` | `0.886 → 0.894` | `0.943 → 0.958` | `0.948 → 0.964` |
| dRNA vs MAJEC-SR | `0.570 → 0.573` | `0.757 → 0.762` | `0.849 → 0.857` | `0.859 → 0.869` |
| dRNA vs LongBench Salmon | `0.369 → 0.376` | `0.562 → 0.576` | `0.876 → 0.896` | `0.879 → 0.906` |
| dRNA vs LongBench oarfish | `0.824 → 0.830` | `0.905 → 0.919` | `0.941 → 0.966` | `0.941 → 0.970` |
| ONT cDNA vs MAJEC-SR | `0.536 → 0.539` | `0.697 → 0.706` | `0.759 → 0.769` | `0.767 → 0.786` |
| ONT cDNA vs LongBench Salmon | `0.362 → 0.368` | `0.544 → 0.562` | `0.781 → 0.798` | `0.765 → 0.800` |
| ONT cDNA vs LongBench oarfish | `0.800 → 0.805` | `0.889 → 0.909` | `0.925 → 0.942` | `0.930 → 0.964` |
| PacBio vs dRNA | `0.870 → 0.869` | `0.884 → 0.888` | `0.881 → 0.889` | `0.867 → 0.876` |
| PacBio vs ONT cDNA | `0.790 → 0.786` | `0.719 → 0.722` | `0.790 → 0.792` | `0.687 → 0.700` |
| dRNA vs ONT cDNA | `0.863 → 0.863` | `0.854 → 0.853` | `0.881 → 0.880` | `0.847 → 0.847` |

**Processed-pseudogene bleed on A549.** `FTLP3` is a processed pseudogene of `FTL`; without the filter, secondary alignments to it compete with the spliced `FTL` alignment of the same read. `FTL` CPM and `FTLP3`'s share of the pair (`FTLP3 / (FTL + FTLP3)`) in each A549 run of Section 4.1:

| Run | `A549 directcDNA`, SG-NEx BAM | `A549 directcDNA`, `--junc-bed` realignment | `A549 PCR-cDNA`, SG-NEx BAM |
|---|---:|---:|---:|
| Baseline | `12,600` / `21.1%` | — | `23,075` / `12.8%` |
| MAJEC-LR, edit filter off | `12,600` / `21.1%` | `12,944` / `18.9%` | `23,076` / `12.8%` |
| MAJEC-LR, `de=0.03` instead of the edit filter | `13,795` / `13.5%` | `14,042` / `11.9%` | `23,734` / `10.2%` |
| **MAJEC-LR** (`edit=3`) | `15,845` / `0.5%` | `15,847` / `0.5%` | `26,241` / `0.6%` |
| MAJEC-LR, `edit=5` | — | `15,856` / `0.4%` | — |
| `oarfish v0.13` (coverage; reads, not a BAM) | — | `17,131` / `0.0%` | — |
| `bambu` | `17,529` / `0.2%` | — | `27,426` / `0.0%` |
| `salmon_lr` | `8,328` / `10.2%` | — | `26,087` / `0.0%` |
| `NanoCount` | `16,320` / `1.4%` | — | `29,369` / `3.5%` |

The default removes nearly all `FTLP3` spillover on the SG-NEx BAMs (`21.1% → 0.5%`, `12.8% → 0.6%`) and on the `--junc-bed` realignment (`18.9% → 0.5%`, against `11.9%` with `de=0.03`); `edit=5` gives `0.4%` and nearly identical correlations (Appendix A.3). Against Salmon-SR the default gives the highest $\rho$ and $r_{\log 1p}$ of the MAJEC settings on every A549 comparison (`r_log1p` `0.627 → 0.634` against the filter off on the realignment). Against MAJEC-SR it is `0.003` lower in `r_log1p` (`0.005` in $\rho$) than with the filter off on the realignment, because the STAR short-read reference still carries the bleed (`FTLP3` at `425 TPM` in MAJEC-SR vs `0.5 TPM` in Salmon-SR).

### 7.3 Full-Genome Simulation

To measure locus-level sensitivity and false-positive control under realistic genome-wide multimapping, we simulated `24,900` PacBio HiFi reads (`0.4%` sub / `0.2%` ins / `0.2%` del; `--strandedness 1`) and `24,900` unstranded ONT R10.4.1 cDNA reads (`1.8%` sub / `0.9%` ins / `1.3%` del, 50% reverse-complemented; `--strandedness 0` to test `ts:A`) from real `hg38` sequences. Reads from host transcripts longer than `600 bp` (spliced and retained-intron) were 5′-truncated with probability `8%` (PacBio) or `30%` (ONT), keeping at least `45%` of the transcript; reads from TE loci longer than `400 bp` were trimmed by up to `20 bp` at each end; `70%` of all reads carry a `15–40 nt` poly(A) tail. The simulated molecules:

- `40` strictly intergenic (`>5 kb`) autonomous TE loci: `10` full-length `L1HS` (`6.0 kb`), `10` `HERVK-int`/`LTR5_Hs` (`0.95–3.1 kb`), `10` `LTR12C` (`1.4–1.8 kb`), and `10` short `AluY` (`289–319 bp`, testing whether `--lr_te_min_frac` preserves short autonomous TEs).
- `20` MANE Select spliced protein-coding transcripts carrying `31` embedded sense 3′-UTR TEs (`truth = 0`).
- `20` MANE Select protein-coding genes with `80%` spliced mRNA and `20%` retained-intron pre-mRNA reads spanning `54` sense intronic TEs (`truth = 0`).

Reads were aligned to full `hg38.fa` (`minimap2 --junc-bed gencode_v44.junc.bed --secondary=yes -N 50 -p 0.8`) and quantified against all **4,946,405** GENCODE v44 + RMSK features (Figure 5):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/lr_sim_te_and_perf_dark.png">
  <img alt="Full-genome simulated TE benchmark and resource scaling: simulated true vs MAJEC lr_te25_ed3 counts across AluY, L1HS, LTR12C, HERVK, and 85 passenger TEs, comparison of --lr_max_edit_diff 3 vs --lr_max_de_diff 0.005 and 0.003 on 6 kb L1HS and 1 kb HERVK plus host-gene reads assigned to their true host at --lr_te_min_frac 0, 0.25, and 0.25 with the edit filter, and peak RSS with byte-identical output from streamed and coordinate-sorted BAMs." src="figures/lr_sim_te_and_perf_light.png">
</picture>

**Figure 5. Full-genome simulated long-read TE benchmark and streaming resource profile.**
- **(a)** Simulated true counts vs MAJEC-LR (`--lr_te_min_frac 0.25 --lr_max_edit_diff 3`) estimates on PacBio HiFi mapped against all `4.95M` `hg38` features. Exact-locus recovery is `100.0%` for full-length `6 kb L1HS`, `100.0%` for `LTR12C`, `97.0%` for `HERVK / LTR5_Hs` and `94.7%` for short `~300 bp AluY`, with `10/10` loci of each class receiving `>=10` reads. The one split `HERVK` locus (`LTR5_Hs_dup317`, `50/100`) differs from its nearest genomic paralog by a single SNP and remains an even tie in the EM. The `85` embedded passenger TEs (`31` exonic + `54` retained-intron) receive no counts, as they do in every arm including the baseline, so they do not separate the guards; genome-wide off-target TE counts do (table below).
- **(b)** Both long-read TE guards: (top) secondary-alignment filters on PacBio HiFi — `--lr_max_de_diff 0.005` raises `1 kb HERVK / LTR5_Hs` exact-locus assignment from `53.7% → 97.0%` but leaves `6 kb L1HS` at `90.2%` due to `1/L` rate dilution on `L1HS_dup904`, and the stricter `0.003` only reaches `94.1%`, whereas the intron-free edit-count filter **`--lr_max_edit_diff 3`** resolves **both** (`HERVK 97.0%`, `L1HS 100.0%`); (bottom) `--lr_te_min_frac 0.25` raises the percentage of simulated host-gene reads assigned to their true host transcript from `92.3%` to `98.4%` (PacBio HiFi) and from `92.4%` to `98.5%` (unstranded ONT R10.4.1) without a secondary filter; with the default edit filter both reach `98.7%` (`93.0%` at `te=0`).
- **(c)** Peak resident set size (RSS) and total wall time on one exclusive node (Section 8; the streamed `63.2M`-read PacBio run was on a shared batch node), with byte-identical output from read-name-grouped (streamed) and coordinate-sorted BAMs, across `200k`-feature SG-NEx and `4.95M`-feature GENCODE+RMSK runs (dashed line: ~`9.8 GB` footprint of the `4.95M`-feature annotation index).

Six settings per platform (`te` = `--lr_te_min_frac`, `de` = `--lr_max_de_diff`, `edit` = `--lr_max_edit_diff`; per-class cells give exact-locus recovery and, in brackets, loci with `>=10` reads at the true locus). Columns that do not vary are left out: short `AluY` loci are recovered at `94.7%` (PacBio) and `75.7%` (ONT) and `LTR12C` at `100.0%` in every arm, `10/10` loci each, and no arm gives any count to the `85` passenger TEs. Every arm, with all columns, is in Appendix A.8.

| Platform & Arm | Exact-Locus Recall | AutoTE $\rho$ | AutoTE MAE | `L1HS` (6 kb) | `HERVK / LTR5_Hs` | Off-Target TE Counts | Host-Gene Reads to True Host |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PacBio** baseline | `87.8%` | `0.838` | `32.0` | `93.3%` (9/10) | `53.7%` (5/10) | `1,900` | `92.3%` |
| **PacBio** `te=0`, no secondary filter | `87.8%` | `0.840` | `32.0` | `93.3%` (9/10) | `53.7%` (5/10) | `1,897` | `92.3%` |
| **PacBio** `te=0 edit=3` | `98.0%` | `0.992` | `4.4` | `100.0%` (10/10) | `97.0%` (10/10) | `877` | `93.0%` |
| **PacBio** `te=0.25`, no secondary filter | `86.7%` | `0.844` | `29.5` | `90.2%` (10/10) | `53.7%` (5/10) | `1,049` | `98.4%` |
| **PacBio** `te=0.25 de=0.005` | `94.8%` | `0.898` | `11.6` | `90.2%` (10/10) | `97.0%` (10/10) | `340` | `98.7%` |
| **PacBio** **`te=0.25 edit=3` (default)** | `98.0%` | `0.994` | `4.4` | `100.0%` (10/10) | `97.0%` (10/10) | `52` | `98.7%` |
| **ONT R10** baseline | `83.1%` | `0.743` | `39.7` | `92.1%` (10/10) | `57.7%` (7/10) | `2,035` | `91.9%` |
| **ONT R10** `te=0`, no secondary filter | `83.2%` | `0.743` | `39.6` | `92.2%` (10/10) | `57.7%` (7/10) | `1,957` | `92.4%` |
| **ONT R10** `te=0 edit=3` | `93.0%` | `0.871` | `15.6` | `99.9%` (10/10) | `97.0%` (10/10) | `997` | `93.0%` |
| **ONT R10** `te=0.25`, no secondary filter | `82.7%` | `0.744` | `38.5` | `90.8%` (10/10) | `57.7%` (7/10) | `1,052` | `98.5%` |
| **ONT R10** `te=0.25 de=0.005` | `90.0%` | `0.784` | `22.2` | `90.9%` (10/10) | `97.0%` (10/10) | `412` | `98.6%` |
| **ONT R10** **`te=0.25 edit=3` (default)** | `93.0%` | `0.873` | `15.6` | `99.9%` (10/10) | `97.0%` (10/10) | `148` | `98.7%` |

Key points:
- **Why `--lr_max_edit_diff 3` does better than both `--lr_max_de_diff` and raw `AS` when `minimap2 --secondary=yes -p 0.8` is used:** At the subfamily level, MAJEC with `--lr_te_min_frac 0.25` and no secondary filter already detects `100.0%` of `L1HS`, `99.5%` of `LTR5_Hs`, `100.0%` of `HERVK-int`, and `100.0%` of `LTR12C` on PacBio (ONT: `99.9%`, `99.3%`, `100.0%`, `100.0%`). However, `-p 0.8` emits up to 50 secondary paralogs down to 80% chaining score (`1.5–4%` more diverged than a `MAPQ = 60` exact primary match).
  - Rate-based `--lr_max_de_diff 0.005` resolves `1 kb HERVK / LTR5_Hs` (`53.7% → 97.0%`) because `6–18` diagnostic SNPs over `1 kb` give `Δde = 0.006–0.018`, but on `6 kb L1HS_dup904` ~`14` diagnostic SNPs (`ΔAS = +70`) are diluted by `1/6,017` to `Δde = 0.0023 < 0.005`, leaving `L1HS_dup904` split across ~35 paralogs (`11.1/300`).
  - Conversely, filtering directly on raw `minimap2` `AS` fails on spliced host genes because `minimap2 -ax splice` subtracts intron-opening penalties from `AS`, so an intronless processed pseudogene can outscore the spliced host gene a read came from.
  - **`--lr_max_edit_diff`** avoids both problems with the intron-free edit count `E(a)` of Section 1.1. It resolves `L1HS_dup904` from `11.1 → 300.0/300` (PacBio) and `34.1 → 299.0/300` (ONT R10), cuts genome-wide off-target TE counts to **`52`** on PacBio (`36×` lower than the baseline, `6.5×` lower than `de=0.005`) and **`148`** on ONT R10, and sits on a wide flat plateau (`edit = 2, 3, 5` produce essentially identical recall and MAE; Appendix A.8).
- **`--lr_te_min_frac` in the simulation.** Short ~`300 bp` autonomous `AluY` loci keep identical exact-locus recovery in every arm, from the baseline to `te=0.50`: `94.7%` (PacBio) and `75.7%` (unstranded ONT R10), `10/10` loci detected. Without a secondary filter, `te=0.25` raises the share of simulated host-gene reads (`16,000` reads from 40 host transcripts carrying embedded exonic or retained-intron TEs) assigned to their true host transcript from `92.3% → 98.4%` (PacBio) and `92.4% → 98.5%` (ONT) and roughly halves off-target TE counts (`1,897 → 1,049`; `1,957 → 1,052`), but lowers `L1HS` exact-locus recovery from `93.3%` to `90.2%` (PacBio) and `92.2%` to `90.8%` (ONT); the edit filter then brings `L1HS` to `100.0%` and `99.9%`. With the edit filter on in both, `te=0.25` leaves autonomous TE recovery unchanged against `te=0` (`98.0%` PacBio, `93.0%` ONT exact-locus recall), cuts off-target TE counts from `877` to `52` (PacBio) and `997` to `148` (ONT), and raises host-gene reads on their true host from `93.0%` to `98.7%` on both. `te=0.50` gives the same results as `te=0.25` here, with or without a secondary filter, and no arm gives any count to the `85` passenger TEs (Appendix A.8).

---

## 8. Performance, Memory, and Streaming Parity

MAJEC-LR's quantification step takes minutes on one thread: `3.7–4.4 min` per `10M` reads against the 4.95M-feature gene + TE annotation, whose index takes ~`9.8 GB`. A read-name-grouped BAM gives byte-identical output without a read buffer but scans `26–65%` slower than a coordinate-sorted one. Spliced genome alignment, which every genome-BAM tool needs, costs far more than quantification.

### 8.1 Controlled Timing and Streaming Parity

All runs below were made one after another on a single exclusive node (`a04`) with the `--long_read` defaults (`--use_junction_completeness --use_subset_penalty --output_tpm --light`; 4 threads for the SG-NEx BAMs, 1 otherwise). Reads are those MAJEC scanned.

| Dataset (Annotation) | Reads | Backend | Scan Time (Rate) | Total Wall | Peak RSS | `coord` vs `qname` output |
|---|---:|---|---:|---:|---:|---:|
| `HEYA8 directRNA`, `--junc-bed` (SG-NEx, 200k tx) | `1.30M` | `coord` / `qname` | `15.8 s` (`82K/s`) / `20.5 s` (`63K/s`) | `26 s` / `31 s` | `1.46 GB` | **byte-identical** |
| `A549 directcDNA`, `--junc-bed` (SG-NEx, 200k tx) | `1.82M` | `coord` / `qname` | `28.0 s` (`65K/s`) / `35.4 s` (`51K/s`) | `39 s` / `46 s` | `1.47` / `1.46 GB` | **byte-identical** |
| `HEYA8 directRNA`, unguided (SG-NEx, 200k tx): baseline / `--long_read` | `1.30M` | `coord` | `32.3 s` / `15.5 s` | — | `1.61` / `1.46 GB` | — |
| `A549 directcDNA`, SG-NEx BAM: baseline / `--long_read` | `1.81M` | `coord` | `38.2 s` / `25.2 s` (`72K/s`) | `51 s` / `36 s` | `1.74` / `1.48 GB` | — |
| `A549 PCR-cDNA`, SG-NEx BAM: baseline / `--long_read` | `2.60M` | `coord` | `39.2 s` / `21.4 s` (`122K/s`) | `51 s` / `32 s` | `2.04` / `1.63 GB` | — |
| `SHP77 RNA004 dRNA` (GENCODE+RMSK, 4.95M) | `4.22M` | `coord` / `qname` | `43.7 s` (`97K/s`) / `72.2 s` (`58K/s`) | `1m41s` / `2m09s` | `9.81 GB` | **byte-identical** |
| `SHP77 ONT R10.4.1 cDNA` (GENCODE+RMSK, 4.95M) | `4.53M` | `qname` | `50.6 s` (`90K/s`) | `1m47s` | `9.81 GB` | — |
| `SHP77 PacBio Revio` (GENCODE+RMSK, 4.95M) | `63.2M` | `coord` | `442.5 s` (`143K/s`) | `8m28s` | `18.79 GB` | — |

On the 4.95M-feature gene+TE annotation, the annotation itself occupies ~`9.8 GB`. Streaming a read-name-grouped BAM gives byte-identical counts, TPM, and junction counts, needs no `samtools sort`, and holds no read buffer; it scans `26–65%` slower than the coordinate-sorted copy of the same reads, whose genomic order gives the annotation lookups better cache locality. The penalty grows with annotation size: `26–30%` with the 200k-transcript SG-NEx annotation, `65%` with the 4.95M-feature gene+TE annotation. On the full `63.2M`-read SHP77 PacBio library (batch run, not on the exclusive node), streaming gave byte-identical counts, TPM, gene-level and junction outputs at `9.8 GB` peak RSS, the annotation's footprint, instead of `18.8 GB`. At 4–5M reads the buffer of a coordinate-sorted BAM hides inside the annotation's footprint, but on the `63.2M`-read PacBio library it sets the peak (`18.8 GB`). On the full library, streaming took `21 min` against `12.5 min` for the coordinate-sorted BAM (different shared nodes). The baseline scans the same SG-NEx BAMs `1.5–2.1×` slower than `--long_read` at higher peak RSS.

### 8.2 Cost of the Guards

- **Edit filter: no measurable scan slowdown.** In an A-B-B-A sequence on one exclusive node (the full `1.82M`-read `A549 directcDNA` `--junc-bed` BAM, streamed), the scan took `34.6 s` / `34.5 s` with `--lr_max_edit_diff 3` and `34.8 s` / `34.6 s` with it off. On the same BAM the filter cuts multimapper EqCs from `54,336` to `7,365` (multimapper reads `429k → 75k`).
- **TE guard.** On all `63.2M` SHP77 PacBio reads, `--lr_te_min_frac 0.25` cuts EM time from `60 s` to `16 s` against `te=0` (batch runs on shared nodes; table below). It does not reduce peak RSS (`19.3 → 18.6–18.9 GB`): with a coordinate-sorted BAM the scan buffers every alignment of every read until the end of the file, including those the TE guard removes (they still compete in the secondary filters), and that buffer sets the peak. A read-name-grouped BAM avoids the buffer (Section 8.1).

| Arm (`SHP77 PacBio`, Section 7.1) | Wall Time / EM | Peak RSS | Active Features |
|---|---|---:|---:|
| Illumina (MAJEC-SR) | `7.4 min` | — | — |
| `te=0 edit=3` | `14.5 m` / `60 s` | `19.26 GB` | `1,314,350` |
| `te=0.10 edit=3` | `13.8 m` / `34 s` | `18.93 GB` | `889,215` |
| **`te=0.25 edit=3` (default)** | `12.5 m` / `16 s` | `18.80 GB` | `473,837` |
| `te=0.375 edit=3` | `13.4 m` / `14 s` | `18.61 GB` | `326,846` |
| `te=0.50 edit=3` | `13.3 m` / `13 s` | `18.68 GB` | `275,654` |
| `te=0`, no secondary filter | `14.3 m` / `73 s` | `19.26 GB` | `1,379,484` |
| `te=0.25 de=0.02` | `13.0 m` / `22 s` | `18.77 GB` | `496,623` |
| `te=0.25 de=0.005` | `13.9 m` / `18 s` | `18.76 GB` | `481,999` |
| `te=0.50 de=0.02` | `16.4 m` / `21 s` | `18.72 GB` | `293,136` |

### 8.3 Cost Against Other Tools

**Quantification on the `10M`-read panel of Section 5.2.** These are batch runs on mixed shared nodes at the thread counts shown, not a controlled timing benchmark. Values are wall minutes / CPU hours / peak RSS GB on `10M` reads:

| Step (threads) | PacBio HiFi | ONT RNA004 dRNA | ONT R10 cDNA |
|---|---:|---:|---:|
| MAJEC-LR (1) | `3.8` / `0.06` / `9.8` | `4.4` / `0.07` / `9.8` | `3.7` / `0.06` / `9.8` |
| `oarfish`, genome-BAM mode (16) | `6.4` / `0.15` / `3.9` | `4.7` / `0.15` / `3.9` | `4.7` / `0.12` / `3.9` |
| `bambu` (8) | `15.0` / `0.27` / `13.2` | `13.5` / `0.25` / `9.1` | `11.0` / `0.19` / `9.4` |
| `salmon --ont` (16) | `1.0` / `0.16` / `11.4` | `0.8` / `0.13` / `13.2` | `0.6` / `0.11` / `7.0` |
| `IsoQuant` (16) | `946.1` / `14.59` / `3.8` | `364.0` / `8.10` / `4.7` | `510.8` / `9.95` / `3.0` |
| `oarfish`, read mode incl. its alignment (16) | `48.9` / `11.41` / `3.1` | `74.9` / `17.51` / `3.8` | `62.8` / `14.66` / `2.9` |

- **MAJEC's quantification step takes minutes on one thread** (here on read-name-grouped BAMs, the slower but lower-memory input; Section 8.1). Its `~9.8 GB` is mostly the 4.95M-feature gene+TE annotation; the other tools load only ~`250k` transcripts. The full-depth MAJEC runs took `7.6 min` (ONT cDNA, `32.9M` mapped reads) and `12.3 min` (dRNA, `28.1M`) at the same memory.
- **`oarfish`'s genome-BAM mode benefits from threads** even though it averages under two busy cores: it is `1.8×` faster at 16 threads than at its 2-thread minimum (`3.9` vs `6.9 min` on ONT cDNA, in a separate test).
- **The larger cost is alignment, and it differs by route:**
  - spliced genome alignment, which MAJEC, `bambu`, `IsoQuant` and `oarfish`'s genome-BAM mode need, cost `56.5` CPU-hours for the full ONT cDNA library and `160` for dRNA (`minimap2`, `50–63 GB`);
  - transcriptome alignment for `salmon` cost `3–7` CPU-hours per `10M` reads (`minimap2 -p 1.0`), and `oarfish`'s read mode spends `11–18` CPU-hours per `10M` including its own alignment.
- **On the `HEYA8` direct RNA spike-in library** (`1.30M` reads, Section 3.2), `oarfish v0.13` took `6m26s` (coverage model) and `6m38s` (truncation model) in total at `2.09 GB`, against `26 s` total wall for MAJEC-LR at `1.46 GB` (Section 8.1); the `oarfish` runs were on a different node.
- **Telescope** took `94 min 52 s` at `13.4 GB` RSS on the SHP77 Illumina BAM of Section 6 (`63.56M` pairs), more than `10×` the `7 min 23 s` MAJEC-SR took on the same alignments.

Most workflows already produce a genome BAM, and from there MAJEC adds minutes.

---

## 9. Limitations and Tradeoffs

- **Short transcripts.** MAJEC leaves small long-read counts on transcripts under `600 bp` and gives inflated short-read TPM to transcripts under `300 bp`; both lower its gene-level agreement across platforms and with long reads (Section 5.3). For gene-level TPM summaries or comparisons with long-read molecule counts, use counts or exclude transcripts under ~`300 bp`.
- **Transcriptome-space vs genome-space quantifiers.** On isoform-dense panels with strong truncation (`SIRV E2` under cDNA), `oarfish` has a tighter spread and lower isoform error than MAJEC's genome-space EqCs (median `|log2 err|` `0.976` vs `1.172`, median within-gene TVD `0.259` vs `0.385`), and so does `salmon_lr` (`0.988`, `0.214`), although with `7` genes the panel cannot rank these differences (Section 1.3). These cDNA runs used `oarfish --model-coverage`; its per-read truncation model (`--model-truncation`) was run on direct RNA (Section 3.2). MAJEC has no per-read truncation model; in exchange it reads genome-aligned BAMs directly and quantifies genes and TE loci in one EM, with the rest of the MAJEC toolchain downstream.
- **Identical and 1-SNP young TE paralogs.** No aligner or EM can uniquely distinguish two insertions with `100%` sequence identity across their full length; MAJEC distributes their reads across the equivalent copies in the EM rather than picking one arbitrarily and flags them via assignment entropy and distinguishability metrics when `--output_confidence` is enabled. For borderline `1–2`-SNP paralog pairs (such as `LTR5_Hs_dup317` in Section 7.3, which stays an even `50/50` tie under `--lr_max_edit_diff 3`), weighting each alignment continuously inside its equivalence class, not only through a hard edit cutoff, is one possible direction.
- **Defaults chosen on the data reported here.** `--lr_te_min_frac 0.25` and `--lr_max_edit_diff 3` were picked from a few values each, not a sweep: `--lr_te_min_frac` from `0`, `0.25` and `0.50` on SHP77 PacBio and in the simulation, with `0.10` and `0.375` added on SHP77 PacBio afterwards as a check (Section 7.1); `--lr_max_edit_diff` `2`, `3` and `5` in the simulation (Section 7.3) and `3` against `de=0.02` on the SHP77 libraries (Section 7.2). These are also the evidence shown for them. The one held-out test, `H1975` (Section 5.4), checks cross-platform agreement but has no TE truth, so it does not test the TE defaults directly. The simulation has `10` loci per autonomous TE class, so its per-class recoveries move in steps of about `10%`. The flat plateau across `edit = 2–5` suggests the edit default is not finely tuned; the TE-fraction default rests mainly on one deep PacBio library, since the simulation does not separate `0.25` from `0.50`, and on that library `0.375` is within `0.01` of `0.25` on the same loci.
- **Unannotated intergenic spliced transcripts.** Because MAJEC quantifies against a fixed annotation, an unannotated spliced lncRNA containing a short TE can still give that TE reads when `>=25%` of a read's aligned bases fall inside it. Raising `--lr_te_min_frac` to `0.50` removes more such reads, but on SHP77 PacBio it also drops over a third of the scorable strictly intergenic `600–1,500 bp` TE loci (`1,076 → 692` at the default edit filter, Section 7.1).

---

## Appendix A: Other Settings and Full Tables

Every MAJEC setting other than the defaults, and the full tables behind the main-text summaries. Each subsection names the section that discusses it.

### A.1 Spike-In cDNA: All Settings and Metrics (Section 3.1)

The no-priors runs had the edit filter off; for MAJEC-LR and `--lr_fsm_prefer`, turning it off changes no value at the precision shown. `n/a` marks values that do not exist for a panel: Spearman $\rho$, $r_{\log_2}$ and slope need a range of true concentrations, which the equimolar panels (`SIRV E0`, long SIRV) lack, and within-gene TVD and gene-level error need genes with several isoforms, which `ERCC` and long SIRV lack (one transcript per gene). Transcripts every method reports:

| Library & Panel | Method | `n>0 / n` | Median within-gene TVD | Mean within-gene TVD | Median `\|log2 err\|` | `w2x` | Spearman $\rho$ | $r_{\log_2}$ | Slope | Gene `\|log2 err\|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Hct116` `sequinMixAV2`** | Baseline | `104/104` | `0.141` | `0.156` | `0.754` | `65.4%` | `0.952` | `0.951` | `0.99` | `0.672` |
| *(104 tx, 39 multi-isoform genes)* | **MAJEC-LR** | `103/104` | `0.119` | `0.138` | `0.548` | `70.9%` | `0.956` | `0.956` | `0.99` | `0.573` |
|  | MAJEC-LR, no priors | `103/104` | `0.097` | `0.135` | `0.530` | `72.8%` | `0.959` | `0.958` | `1.00` | `0.574` |
|  | MAJEC-LR + `--lr_fsm_prefer` | `103/104` | `0.114` | `0.138` | `0.559` | `70.9%` | `0.957` | `0.956` | `0.99` | `0.573` |
|  | MAJEC-LR + `--lr_fsm_prefer`, no priors | `103/104` | `0.097` | `0.135` | `0.551` | `72.8%` | `0.959` | `0.958` | `1.00` | `0.574` |
|  | `oarfish v0.13` (coverage) | `104/104` | `0.118` | `0.128` | `0.719` | `67.3%` | `0.952` | `0.951` | `1.01` | `0.542` |
|  | `salmon_lr` | `103/104` | `0.124` | `0.138` | `0.590` | `68.9%` | `0.955` | `0.957` | `0.99` | `0.632` |
|  | `bambu` | `104/104` | `0.113` | `0.135` | `0.654` | `68.3%` | `0.958` | `0.958` | `1.00` | `0.559` |
|  | `NanoCount` | `104/104` | `0.163` | `0.164` | `1.030` | `47.1%` | `0.914` | `0.833` | `0.96` | `0.878` |
| **`HEYA8` `sequinMixAV2`** | Baseline | `125/128` | `0.102` | `0.138` | `0.728` | `63.2%` | `0.953` | `0.945` | `1.00` | `0.716` |
| *(128 tx, 48 multi-isoform genes)* | **MAJEC-LR** | `126/128` | `0.077` | `0.123` | `0.669` | `65.9%` | `0.955` | `0.945` | `1.01` | `0.716` |
|  | MAJEC-LR, no priors | `126/128` | `0.077` | `0.118` | `0.660` | `65.9%` | `0.962` | `0.951` | `1.01` | `0.716` |
|  | MAJEC-LR + `--lr_fsm_prefer` | `126/128` | `0.077` | `0.123` | `0.669` | `65.9%` | `0.955` | `0.945` | `1.01` | `0.716` |
|  | MAJEC-LR + `--lr_fsm_prefer`, no priors | `126/128` | `0.077` | `0.118` | `0.660` | `65.9%` | `0.962` | `0.951` | `1.01` | `0.716` |
|  | `oarfish v0.13` (coverage) | `127/128` | `0.057` | `0.102` | `0.763` | `64.6%` | `0.961` | `0.953` | `1.02` | `0.725` |
|  | `salmon_lr` | `126/128` | `0.073` | `0.102` | `0.678` | `69.0%` | `0.962` | `0.954` | `1.00` | `0.693` |
|  | `bambu` | `126/128` | `0.083` | `0.115` | `0.707` | `62.7%` | `0.959` | `0.951` | `1.02` | `0.691` |
|  | `NanoCount` | `128/128` | `0.084` | `0.127` | `0.834` | `60.9%` | `0.951` | `0.942` | `0.96` | `0.906` |
| **`HEYA8` `SIRV E2`** | Baseline | `64/69` | `0.238` | `0.270` | `1.245` | `42.2%` | `0.709` | `0.742` | `0.94` | `0.549` |
| *(69 tx, 7 genes, 128× range)* | **MAJEC-LR** | `69/69` | `0.385` | `0.325` | `1.172` | `42.0%` | `0.693` | `0.670` | `0.89` | `0.552` |
|  | MAJEC-LR, no priors | `69/69` | `0.385` | `0.327` | `1.210` | `37.7%` | `0.685` | `0.642` | `0.87` | `0.552` |
|  | MAJEC-LR + `--lr_fsm_prefer` | `69/69` | `0.386` | `0.327` | `1.097` | `44.9%` | `0.685` | `0.662` | `0.86` | `0.552` |
|  | MAJEC-LR + `--lr_fsm_prefer`, no priors | `69/69` | `0.386` | `0.329` | `1.179` | `40.6%` | `0.676` | `0.634` | `0.84` | `0.552` |
|  | `oarfish v0.13` (coverage) | `63/69` | `0.259` | `0.298` | `0.976` | `52.4%` | `0.712` | `0.830` | `0.99` | `0.559` |
|  | `salmon_lr` | `67/69` | `0.214` | `0.271` | `0.988` | `50.7%` | `0.759` | `0.740` | `0.91` | `0.552` |
|  | `bambu` | `68/69` | `0.470` | `0.352` | `1.424` | `36.8%` | `0.588` | `0.384` | `0.76` | `0.421` |
|  | `NanoCount` | `69/69` | `0.442` | `0.365` | `1.352` | `43.5%` | `0.650` | `0.690` | `0.82` | `0.525` |
| **`Hct116` `SIRV E0`** | Baseline | `66/69` | `0.417` | `0.404` | `1.618` | `33.3%` | n/a | n/a | n/a | `0.565` |
| *(69 tx, 7 genes, equimolar)* | **MAJEC-LR** | `69/69` | `0.403` | `0.416` | `1.434` | `30.4%` | n/a | n/a | n/a | `0.567` |
|  | MAJEC-LR, no priors | `69/69` | `0.403` | `0.419` | `1.431` | `29.0%` | n/a | n/a | n/a | `0.567` |
|  | MAJEC-LR + `--lr_fsm_prefer` | `69/69` | `0.403` | `0.415` | `1.403` | `29.0%` | n/a | n/a | n/a | `0.567` |
|  | MAJEC-LR + `--lr_fsm_prefer`, no priors | `69/69` | `0.403` | `0.419` | `1.429` | `26.1%` | n/a | n/a | n/a | `0.567` |
|  | `oarfish v0.13` (coverage) | `67/69` | `0.413` | `0.399` | `1.449` | `38.8%` | n/a | n/a | n/a | `0.802` |
|  | `salmon_lr` | `68/69` | `0.384` | `0.383` | `1.294` | `38.2%` | n/a | n/a | n/a | `0.647` |
|  | `bambu` | `69/69` | `0.441` | `0.462` | `1.672` | `27.5%` | n/a | n/a | n/a | `0.558` |
|  | `NanoCount` | `69/69` | `0.419` | `0.422` | `1.428` | `36.2%` | n/a | n/a | n/a | `0.811` |
| **`Hct116` `ERCC`** | Baseline, MAJEC-LR and its three variants (identical) | `63/63` | n/a | n/a | `0.861` | `60.3%` | `0.934` | `0.948` | `0.90` | n/a |
| *(63 tx, one per gene)* | `oarfish v0.13` (coverage) | `62/63` | n/a | n/a | `0.822` | `61.3%` | `0.932` | `0.942` | `0.89` | n/a |
|  | `salmon_lr` | `62/63` | n/a | n/a | `0.807` | `56.5%` | `0.935` | `0.949` | `0.91` | n/a |
|  | `bambu` | `63/63` | n/a | n/a | `0.900` | `60.3%` | `0.933` | `0.947` | `0.89` | n/a |
|  | `NanoCount` | `63/63` | n/a | n/a | `0.911` | `55.6%` | `0.896` | `0.917` | `0.85` | n/a |
| **`Hct116` `long SIRV`** | Baseline, MAJEC-LR and its three variants (identical) | `12/12` | n/a | n/a | `0.513` | `66.7%` | n/a | n/a | n/a | n/a |
| *(12 tx, one per gene, equimolar)* | `oarfish v0.13` (coverage) | `12/12` | n/a | n/a | `0.568` | `66.7%` | n/a | n/a | n/a | n/a |
|  | `salmon_lr` | `12/12` | n/a | n/a | `0.402` | `66.7%` | n/a | n/a | n/a | n/a |
|  | `bambu` | `12/12` | n/a | n/a | `0.485` | `66.7%` | n/a | n/a | n/a | n/a |
|  | `NanoCount` | `12/12` | n/a | n/a | `1.542` | `41.7%` | n/a | n/a | n/a | n/a |

On the same reads as `oarfish` (the second table of Section 3.1):

| Library & Panel | Method | `n>0 / n` | Median within-gene TVD | Mean within-gene TVD | Median `\|log2 err\|` | `w2x` | Spearman $\rho$ | $r_{\log_2}$ | Slope | Gene `\|log2 err\|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Hct116` `sequinMixAV2`** | Baseline | `135/162` | `0.164` | `0.194` | `0.862` | `57.8%` | `0.958` | `0.910` | `0.99` | `0.752` |
| *(162 tx, 68 multi-isoform genes)* | **MAJEC-LR** | `134/162` | `0.156` | `0.197` | `0.733` | `59.7%` | `0.953` | `0.888` | `1.02` | `0.752` |
|  | MAJEC-LR, no priors | `134/162` | `0.154` | `0.192` | `0.719` | `61.9%` | `0.955` | `0.934` | `0.99` | `0.752` |
|  | MAJEC-LR + `--lr_fsm_prefer` | `134/162` | `0.156` | `0.197` | `0.733` | `59.7%` | `0.953` | `0.888` | `1.02` | `0.752` |
|  | MAJEC-LR + `--lr_fsm_prefer`, no priors | `134/162` | `0.154` | `0.192` | `0.719` | `61.9%` | `0.955` | `0.934` | `0.99` | `0.752` |
|  | `oarfish v0.13` (coverage) | `125/162` | `0.125` | `0.185` | `0.785` | `62.4%` | `0.947` | `0.950` | `0.95` | `0.752` |
| **`HEYA8` `sequinMixAV2`** | Baseline | `140/162` | `0.126` | `0.167` | `0.771` | `64.3%` | `0.958` | `0.954` | `1.00` | `0.709` |
| *(162 tx, 68 multi-isoform genes)* | **MAJEC-LR** | `140/162` | `0.122` | `0.159` | `0.718` | `65.0%` | `0.960` | `0.952` | `1.00` | `0.709` |
|  | MAJEC-LR, no priors | `140/162` | `0.122` | `0.155` | `0.718` | `65.0%` | `0.964` | `0.957` | `1.01` | `0.708` |
|  | MAJEC-LR + `--lr_fsm_prefer` | `140/162` | `0.122` | `0.159` | `0.718` | `65.0%` | `0.960` | `0.952` | `1.00` | `0.709` |
|  | MAJEC-LR + `--lr_fsm_prefer`, no priors | `140/162` | `0.122` | `0.155` | `0.718` | `65.0%` | `0.964` | `0.957` | `1.01` | `0.708` |
|  | `oarfish v0.13` (coverage) | `141/162` | `0.083` | `0.139` | `0.769` | `66.0%` | `0.965` | `0.954` | `1.03` | `0.683` |
| **`Hct116` `ERCC`** | Baseline, MAJEC-LR and its three variants (identical) | `72/92` | n/a | n/a | `0.928` | `54.2%` | `0.943` | `0.953` | `0.87` | n/a |
| *(92 tx, one per gene)* | `oarfish v0.13` (coverage) | `68/92` | n/a | n/a | `0.863` | `58.8%` | `0.941` | `0.944` | `0.86` | n/a |

**Other settings.** Turning the priors off improves most sequin metrics (`Hct116`: median TVD `0.119 → 0.097`, median `|log2 err|` `0.548 → 0.530`) and worsens `SIRV E2` (median `|log2 err|` `1.172 → 1.210`, `w2x` `42.0% → 37.7%`). `--lr_fsm_prefer` lowers median `|log2 err|` on the SIRV panels (`1.172 → 1.097`, `1.434 → 1.403`) and raises it slightly on `Hct116` sequins (`0.548 → 0.559`).

### A.2 Spike-In Direct RNA: All Settings (Section 3.2)

MAJEC-LR rows use the `--junc-bed` alignment unless marked unguided. TVD is scored on multi-isoform genes with any reads; on direct RNA only `40` of the `162` sequins are detected, so `24` of the `68` multi-isoform sequin genes are scorable and every method scores the same `24`.

| Panel | Method | `n>0 / n` | Median within-gene TVD | Mean within-gene TVD | Genes scored for TVD | Median `\|log2 err\|` | `w2x` | Spearman $\rho$ | $r_{\log_2}$ | Slope | Gene `\|log2 err\|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sequinMixAV2`** | Baseline, unguided | `40/162` | `0.250` | `0.280` | `24/68` | `1.119` | `45.0%` | `0.681` | `0.403` | `0.43` | `0.879` |
| *(162 tx, 76 genes, 68 multi-isoform)* | MAJEC-LR, unguided, edit filter off | `40/162` | `0.250` | `0.281` | `24/68` | `1.119` | `45.0%` | `0.681` | `0.400` | `0.43` | `0.879` |
|  | MAJEC-LR, edit filter off | `40/162` | `0.254` | `0.272` | `24/68` | `0.950` | `55.0%` | `0.682` | `0.445` | `0.48` | `0.881` |
|  | MAJEC-LR, no priors, edit filter off | `40/162` | `0.264` | `0.274` | `24/68` | `0.950` | `55.0%` | `0.682` | `0.462` | `0.48` | `0.877` |
|  | **MAJEC-LR** | `40/162` | `0.253` | `0.272` | `24/68` | `0.945` | `55.0%` | `0.682` | `0.445` | `0.48` | `0.881` |
|  | MAJEC-LR + `--lr_fsm_prefer`, edit filter off | `40/162` | `0.254` | `0.272` | `24/68` | `0.950` | `55.0%` | `0.682` | `0.445` | `0.48` | `0.881` |
|  | MAJEC-LR + `--lr_fsm_prefer` | `40/162` | `0.253` | `0.272` | `24/68` | `0.945` | `55.0%` | `0.682` | `0.445` | `0.48` | `0.881` |
|  | `oarfish v0.13` (coverage model) | `36/162` | `0.270` | `0.296` | `24/68` | `0.993` | `50.0%` | `0.652` | `0.658` | `0.44` | `0.804` |
|  | `oarfish v0.13` (truncation model) | `36/162` | `0.270` | `0.297` | `24/68` | `0.997` | `50.0%` | `0.652` | `0.666` | `0.44` | `0.804` |
| **`SIRV E2`** | Baseline, unguided | `68/69` | `0.169` | `0.148` | `7/7` | `0.345` | `79.4%` | `0.866` | `0.854` | `0.86` | `0.038` |
| *(69 tx, 7 genes, 7 multi-isoform)* | MAJEC-LR, unguided, edit filter off | `68/69` | `0.101` | `0.108` | `7/7` | `0.313` | `82.4%` | `0.894` | `0.892` | `0.91` | `0.038` |
|  | MAJEC-LR, edit filter off | `68/69` | `0.091` | `0.105` | `7/7` | `0.309` | `83.8%` | `0.897` | `0.885` | `0.92` | `0.039` |
|  | MAJEC-LR, no priors, edit filter off | `67/69` | `0.092` | `0.106` | `7/7` | `0.313` | `85.1%` | `0.897` | `0.958` | `0.96` | `0.039` |
|  | **MAJEC-LR** | `67/69` | `0.092` | `0.105` | `7/7` | `0.304` | `85.1%` | `0.897` | `0.958` | `0.96` | `0.038` |
|  | MAJEC-LR + `--lr_fsm_prefer`, edit filter off | `68/69` | `0.091` | `0.102` | `7/7` | `0.315` | `82.4%` | `0.939` | `0.955` | `0.94` | `0.039` |
|  | MAJEC-LR + `--lr_fsm_prefer` | `68/69` | `0.092` | `0.102` | `7/7` | `0.314` | `82.4%` | `0.939` | `0.955` | `0.94` | `0.038` |
|  | `oarfish v0.13` (coverage model) | `62/69` | `0.105` | `0.143` | `7/7` | `0.242` | `85.5%` | `0.770` | `0.928` | `1.00` | `0.031` |
|  | `oarfish v0.13` (truncation model) | `69/69` | `0.058` | `0.088` | `7/7` | `0.257` | `85.5%` | `0.940` | `0.925` | `0.96` | `0.031` |

With `--lr_fsm_prefer`, MAJEC matches the `oarfish` truncation model's rank correlation on `SIRV E2` (`0.939` vs `0.940`); the run without priors has the same $r_{\log_2}$ as MAJEC-LR (`0.958`).

### A.3 A549: All Settings (Section 4.1)

| Dataset & Method | vs MAJEC-SR: `n>0`; $\rho$ / $r_{\log 1p}$ | vs Salmon-SR: `n>0`; $\rho$ / $r_{\log 1p}$ |
|---|---:|---:|
| **`A549 directcDNA`** *(SG-NEx BAM, shared comparator set, `n = 15,081 / 15,881`)* | | |
| Baseline | `13,551`; `0.756` / `0.778` | `13,215`; `0.570` / `0.602` |
| **MAJEC-LR** | `13,811`; `0.786` / `0.809` | `13,657`; `0.602` / `0.637` |
| MAJEC-LR, edit filter off | `13,770`; `0.786` / `0.804` | `13,595`; `0.594` / `0.626` |
| MAJEC-LR, no priors, edit filter off | `13,679`; `0.778` / `0.795` | `13,512`; `0.599` / `0.628` |
| MAJEC-LR, `de=0.03` instead of the edit filter | `13,783`; `0.788` / `0.807` | `13,594`; `0.595` / `0.627` |
| MAJEC-LR + `--lr_fsm_prefer`, edit filter off | `13,971`; `0.788` / `0.802` | `13,789`; `0.589` / `0.615` |
| `bambu` | `12,573`; `0.695` / `0.730` | `12,441`; `0.560` / `0.602` |
| `salmon_lr` | `12,554`; `0.614` / `0.634` | `12,753`; `0.548` / `0.565` |
| `NanoCount` | `15,081`; `0.490` / `0.543` | `15,881`; `0.510` / `0.556` |
| **`A549 directcDNA`** *(all expressed ENSTs vs `oarfish`, `n = 32,544 / 34,773`; detected transcripts in parentheses)* | | |
| MAJEC-LR, SG-NEx BAM | `0.665` / `0.764` (`24,005` det) | `0.530` / `0.631` (`23,342` det) |
| SG-NEx BAM, MAJEC-LR, edit filter off | `0.667` / `0.764` (`23,950` det) | `0.525` / `0.624` (`23,209` det) |
| **MAJEC-LR, `--junc-bed` realignment** | `0.666` / `0.765` (`23,966` det) | `0.532` / `0.634` (`23,346` det) |
| MAJEC-LR, `--junc-bed`, `edit=5` | `0.664` / `0.764` (`23,939` det) | `0.531` / `0.634` (`23,333` det) |
| `--junc-bed`, MAJEC-LR, edit filter off | `0.671` / `0.768` (`23,977` det) | `0.527` / `0.627` (`23,231` det) |
| `--junc-bed`, MAJEC-LR, `de=0.03` instead of the edit filter | `0.671` / `0.769` (`24,031` det) | `0.528` / `0.627` (`23,255` det) |
| `oarfish v0.13` (coverage) | `0.612` / `0.713` (`19,454` det) | `0.536` / `0.638` (`19,364` det) |
| **`A549 PCR-cDNA`** *(SG-NEx BAM, shared comparator set, `n = 18,148 / 19,680`)* | | |
| Baseline | `15,750`; `0.660` / `0.733` | `15,500`; `0.509` / `0.597` |
| **MAJEC-LR** | `16,064`; `0.676` / `0.753` | `15,949`; `0.526` / `0.622` |
| MAJEC-LR, edit filter off | `15,949`; `0.670` / `0.742` | `15,818`; `0.516` / `0.607` |
| MAJEC-LR, no priors, edit filter off | `15,854`; `0.662` / `0.733` | `15,732`; `0.517` / `0.607` |
| MAJEC-LR, `de=0.03` instead of the edit filter | `15,987`; `0.672` / `0.746` | `15,854`; `0.518` / `0.609` |
| MAJEC-LR + `--lr_fsm_prefer`, edit filter off | `16,286`; `0.673` / `0.744` | `16,164`; `0.519` / `0.605` |
| `bambu` | `13,391`; `0.580` / `0.674` | `13,495`; `0.493` / `0.590` |
| `salmon_lr` | `13,596`; `0.592` / `0.681` | `13,690`; `0.494` / `0.588` |
| `NanoCount` | `18,148`; `0.404` / `0.507` | `19,680`; `0.429` / `0.547` |

`FTLP3` bleed for each setting is in Section 7.2. Without the edit filter, the run without priors agrees less with MAJEC-SR on both chemistries and slightly more with Salmon-SR on directcDNA's comparator set.

### A.4 T-Cell PacBio Iso-Seq: All Settings (Section 4.2)

| Method | Peak RSS | `tx > 0` | Isoforms / gene | Top-isoform share | `tx >= 1` (`>= 5`) | Top-1 vs MAJEC-SR | Top-1 vs Salmon-SR | Top-1 vs RSEM-SR | `4h → 48h` LFC $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `1.63 GB` | `46,530` | `2.91` | `0.839` | `32,141` (`16,355`) | `91.2%` | `79.5%` | `78.5%` | `0.829` |
| **MAJEC-LR** | `1.44 GB` | `45,277` | `2.83` | `0.838` | `32,410` (`16,436`) | `91.9%` | `80.3%` | `79.5%` | `0.833` |
| MAJEC-LR, no priors | `1.44 GB` | `45,306` | `2.84` | `0.829` | `32,798` (`16,706`) | `91.1%` | `79.6%` | `78.4%` | `0.834` |
| MAJEC-LR + `--lr_fsm_prefer` | `1.44 GB` | `46,843` | `2.94` | `0.834` | `34,644` (`16,791`) | `91.6%` | `80.3%` | `79.4%` | `0.835` |
| MAJEC-LR + `--lr_fsm_prefer`, no priors | `1.42 GB` | `46,918` | `2.94` | `0.828` | `34,936` (`16,982`) | `91.5%` | `80.1%` | `79.1%` | `0.836` |
| `IsoQuant` | not measured | `19,225` | `1.75` | `0.905` | `19,225` (`10,776`) | `92.0%` | `80.5%` | `79.6%` | `0.820` |

| Method | `>= 5` reads (confirmed) | `>= 1` read (confirmed) | `0 < count < 1`: transcripts, reads (confirmed) | `>= 5` reads, zero in `IsoQuant`: transcripts, share of library (confirmed) |
|---|---:|---:|---:|---:|
| Baseline | `16,355` (`89.8%`) | `32,141` (`67.5%`) | `14,389`, `2,787` (`19.4%`) | `3,367`, `6.8%` (`73.8%`) |
| **MAJEC-LR** | `16,436` (`90.2%`) | `32,410` (`67.6%`) | `12,867`, `2,609` (`19.2%`) | `3,294`, `7.0%` (`75.4%`) |
| MAJEC-LR, no priors | `16,706` (`89.6%`) | `32,798` (`67.1%`) | `12,508`, `2,864` (`18.1%`) | `3,502`, `7.1%` (`74.0%`) |
| MAJEC-LR + `--lr_fsm_prefer` | `16,791` (`89.8%`) | `34,644` (`66.4%`) | `12,199`, `2,414` (`18.3%`) | `3,577`, `7.3%` (`75.1%`) |
| MAJEC-LR + `--lr_fsm_prefer`, no priors | `16,982` (`89.4%`) | `34,936` (`66.0%`) | `11,982`, `2,661` (`17.2%`) | `3,719`, `7.5%` (`74.2%`) |
| `IsoQuant` | `10,776` (`96.1%`) | `19,225` (`81.7%`) | — | — |

Keeping the priors on raised top-1 accuracy on all three judges: by `0.7–1.1` points without `--lr_fsm_prefer` (`91.9%` vs `91.1%`, `80.3%` vs `79.6%`, `79.5%` vs `78.4%`) and by `0.1–0.3` points with it (`91.6%` vs `91.5%`, `80.3%` vs `80.1%`, `79.4%` vs `79.1%`). Turning them off gives slightly higher fold-change concordance (`0.834` vs `0.833`; `0.836` vs `0.835`) and more transcripts at `>= 5` reads, with a smaller confirmed share. The gain without `--lr_fsm_prefer` is beyond the tie threshold on all three judges (paired 95% intervals `0.4–1.1`, `0.3–1.1` and `0.7–1.5` points, on the genes both runs score); the gain with it is a tie.

### A.5 LongBench Long-Read vs Short-Read at Full Depth (Section 5.2)

The same comparison on the full libraries, for MAJEC-LR, both `oarfish` modes and LongBench oarfish (`v0.6.2`):

| Tool (full depth) | PacBio HiFi: vs MAJEC-SR | PacBio HiFi: vs independent | dRNA: vs MAJEC-SR | dRNA: vs independent | ONT cDNA: vs MAJEC-SR | ONT cDNA: vs independent |
|---|---:|---:|---:|---:|---:|---:|
| MAJEC-LR | `0.672` / `0.512` / `0.767` | `0.546` / `0.392` / `0.831` | `0.762` / `0.573` / `0.869` | `0.620` / `0.432` / `0.915` | `0.706` / `0.539` / `0.786` | `0.594` / `0.421` / `0.804` |
| `oarfish` (read mode) | `0.638` / `0.483` / `0.736` | `0.543` / `0.412` / `0.824` | `0.734` / `0.551` / `0.843` | `0.623` / `0.446` / `0.912` | `0.660` / `0.488` / `0.772` | `0.612` / `0.462` / `0.823` |
| `oarfish` (genome-BAM mode) | `0.641` / `0.471` / `0.741` | `0.555` / `0.415` / `0.813` | `0.731` / `0.536` / `0.840` | `0.635` / `0.455` / `0.897` | `0.658` / `0.484` / `0.770` | `0.612` / `0.468` / `0.809` |
| LongBench oarfish | `0.635` / `0.509` / `0.719` | `0.538` / `0.398` / `0.820` | `0.737` / `0.567` / `0.838` | `0.629` / `0.452` / `0.920` | `0.657` / `0.489` / `0.768` | `0.615` / `0.462` / `0.828` |

### A.6 Telescope's Top TE Loci on SHP77 (Section 6.2)

Telescope's `12` highest-count protein-coding sense-exonic loci and `10` highest-count intergenic (`>5 kb`) loci, all of them (PacBio reads: `200` per locus):

| Locus | Context / Host | Length | Telescope SR | MAJEC-SR | MAJEC-LR (PacBio) | PacBio Reads: Spliced / Genic / TE-Confined | Median Read-in-TE Frac |
|---|---|---:|---:|---:|---:|---|---:|
| `MER34B-int_dup351` | Exonic / `YWHAZ` | `318 bp` | `7,040` | `0.0` | `0.0` | `68.0%` / `100.0%` / `0.0%` | `0.109` |
| `MamRTE1_dup6654` | Exonic / `HSPA8` | `123 bp` | `6,301` | `0.0` | `0.0` | `100.0%` / `100.0%` / `0.0%` | `0.050` |
| `L1M4c_dup2917` | Exonic / `HSP90AA1` | `88 bp` | `5,079` | `0.0` | `0.0` | `99.5%` / `100.0%` / `0.0%` | `0.042` |
| `MER102b_dup1188` | Exonic / `PCSK1` | `179 bp` | `4,546` | `0.0` | `0.0` | `54.5%` / `100.0%` / `0.0%` | `0.051` |
| `L1PA6_dup4692` | Exonic / `SLC38A1` | `6,138 bp` | `3,988` | `3,930.9` | `1,428.7` | `22.0%` / `95.0%` / `5.0%` | `0.207` |
| `HUERS-P3-int_dup466` | Exonic / `NCR3LG1` | `6,007 bp` | `3,852` | `501.2` | `0.0` | `100.0%` / `100.0%` / `0.0%` | `0.477` |
| `MIRc_dup86999` | Exonic / `SLC7A5` | `122 bp` | `3,743` | `0.0` | `0.0` | `47.5%` / `100.0%` / `0.0%` | `0.044` |
| `AluSp_dup1142` | Exonic / `EIF3I` | `298 bp` | `3,718` | `0.0` | `0.0` | `100.0%` / `100.0%` / `0.0%` | `0.167` |
| `L2a_dup44536` | Exonic / `PAICS` | `247 bp` | `3,457` | `0.0` | `0.0` | `100.0%` / `100.0%` / `0.0%` | `0.076` |
| `OldhAT1_dup3055` | Exonic / `HYOU1` | `194 bp` | `3,147` | `7.0` | `0.0` | `100.0%` / `100.0%` / `0.0%` | `0.025` |
| `L2_dup20729` | Exonic / `CANX` | `78 bp` | `3,133` | `0.0` | `0.0` | `100.0%` / `100.0%` / `0.0%` | `0.019` |
| `MER57A-int_dup1764` | Exonic / `PYGB` | `360 bp` | `3,028` | `0.0` | `0.0` | `100.0%` / `100.0%` / `0.0%` | `0.087` |
| `L1PA12_dup198` | Intergenic (`>5 kb`) | `3,777 bp` | `1,906` | `963.0` | `324.4` | `47.0%` / `47.0%` / `53.0%` | `1.000` |
| `L1PA5_dup10351` | Intergenic (`>5 kb`) | `723 bp` | `1,608` | `1,667.8` | `623.1` | `100.0%` / `100.0%` / `0.0%` | `0.126` |
| `MLT1C_dup7967` | Intergenic (`>5 kb`) | `441 bp` | `1,241` | `1,398.6` | `167.3` | `59.0%` / `100.0%` / `0.0%` | `0.101` |
| `L1MC5_dup13416` | Intergenic (`>5 kb`) | `656 bp` | `1,200` | `1,229.4` | `885.4` | `100.0%` / `100.0%` / `0.0%` | `0.113` |
| `MLT2B2_dup993` | Intergenic (`>5 kb`) | `541 bp` | `1,113` | `982.5` | `257.2` | `100.0%` / `100.0%` / `0.0%` | `0.059` |
| `L1PA6_dup3351` | Intergenic (`>5 kb`) | `6,022 bp` | `1,098` | `984.8` | `713.7` | `7.0%` / `11.0%` / `84.5%` | `1.000` |
| `THE1B-int_dup1385` | Intergenic (`>5 kb`) | `1,576 bp` | `1,003` | `1,087.9` | `1,145.0` | `63.5%` / `64.5%` / `19.5%` | `0.380` |
| `L1PA4_dup10695` | Intergenic (`>5 kb`) | `6,145 bp` | `901` | `902.5` | `679.7` | `7.0%` / `8.0%` / `92.0%` | `1.000` |
| `HERV16-int_dup1468` | Intergenic (`>5 kb`) | `300 bp` | `860` | `970.7` | `18.2` | `53.5%` / `100.0%` / `0.0%` | `0.121` |
| `HERV9-int_dup73` | Intergenic (`>5 kb`) | `777 bp` | `853` | `865.7` | `27.5` | `100.0%` / `100.0%` / `0.0%` | `0.249` |

### A.7 TE Guard with Other Secondary Filters (Section 7.1)

The arms from which the default was chosen, with MAJEC-LR for reference. Same `10,299` loci as the first table of Section 7.1:

| Arm (same `10,299` loci) | Overall $\rho$ | `intronic_sense` (`5,503`) | `intergenic_gt5kb` (`2,160`) | Intergenic `600–1.5k` (`602`) | Intergenic `1.5–4 kb` (`715`) | Intergenic `>4 kb` (`778`) |
|---|---:|---:|---:|---:|---:|---:|
| **`te=0.25 edit=3` (default)** | `0.365` | `0.288` | `0.449` | `0.377` | `0.353` | `0.667` |
| `te=0`, no secondary filter | `0.331` | `0.251` | `0.409` | `0.290` | `0.313` | `0.647` |
| `te=0.25 de=0.02` | `0.362` | `0.283` | `0.446` | `0.376` | `0.358` | `0.650` |
| `te=0.25 de=0.005` | `0.364` | `0.287` | `0.446` | `0.375` | `0.351` | `0.655` |
| `te=0.50 de=0.02` | `0.348` | `0.273` | `0.422` | `0.274` | `0.338` | `0.651` |

Each arm's own loci (run times in Section 8.2):

| Arm (`SHP77 PacBio`) | Active Features | TE Mass | Shared TE $\rho$ (overall, `n`) | `intronic_sense` $\rho$ | `intergenic_gt5kb` $\rho$ | Intergenic `600–1.5k` $\rho$ (`n`) | Intergenic `1.5–4 kb` $\rho$ (`n`) | Intergenic `>4 kb` $\rho$ (`n`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`te=0.25 edit=3` (default)** | `473,837` | `3.38%` | `0.310` (`21,872`) | `0.235` | `0.409` | `0.416` (`1,076`) | `0.337` (`835`) | `0.663` (`795`) |
| `te=0`, no secondary filter | `1,379,484` | `10.88%` | `0.258` (`45,041`) | `0.186` | `0.370` | `0.337` (`1,034`) | `0.325` (`797`) | `0.640` (`813`) |
| `te=0.25 de=0.02` | `496,623` | `3.37%` | `0.307` (`21,874`) | `0.234` | `0.403` | `0.414` (`1,076`) | `0.342` (`836`) | `0.638` (`805`) |
| `te=0.25 de=0.005` | `481,999` | `3.38%` | `0.311` (`21,949`) | `0.236` | `0.407` | `0.416` (`1,084`) | `0.334` (`835`) | `0.651` (`794`) |
| `te=0.50 de=0.02` | `293,136` | `1.52%` | `0.346` (`11,152`) | `0.271` | `0.419` | `0.300` (`683`) | `0.316` (`774`) | `0.642` (`802`) |

### A.8 Full-Genome Simulation: Every Setting (Section 7.3)

Every arm run, both platforms (`te` = `--lr_te_min_frac`, `de` = `--lr_max_de_diff`, `edit` = `--lr_max_edit_diff`; per-class cells give exact-locus recovery and, in brackets, loci with `>=10` reads at the true locus; passenger FP = passenger TEs with `>=5` counts, total passenger counts in brackets):

| Platform & Arm | Exact-Locus Recall | AutoTE $\rho$ | AutoTE MAE | `AluY` (300 bp) | `L1HS` (6 kb) | `HERVK / LTR5_Hs` | `LTR12C` | Exon / Intr Passenger FP (counts) | Off-Target TE Counts | Host-Gene Reads to True Host |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PacBio** baseline | `87.8%` | `0.838` | `32.0` | `94.7%` (10/10) | `93.3%` (9/10) | `53.7%` (5/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,900` | `92.3%` |
| **PacBio** `te=0`, no secondary filter | `87.8%` | `0.840` | `32.0` | `94.7%` (10/10) | `93.3%` (9/10) | `53.7%` (5/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,897` | `92.3%` |
| **PacBio** `te=0 edit=3` | `98.0%` | `0.992` | `4.4` | `94.7%` (10/10) | `100.0%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `877` | `93.0%` |
| **PacBio** `te=0.25`, no secondary filter | `86.7%` | `0.844` | `29.5` | `94.7%` (10/10) | `90.2%` (10/10) | `53.7%` (5/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,049` | `98.4%` |
| **PacBio** `te=0.25 de=0.02` | `86.7%` | `0.839` | `29.5` | `94.7%` (10/10) | `90.2%` (10/10) | `53.5%` (5/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,052` | `98.7%` |
| **PacBio** `te=0.25 de=0.008` | `91.4%` | `0.837` | `19.2` | `94.7%` (10/10) | `90.2%` (10/10) | `78.7%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `618` | `98.7%` |
| **PacBio** `te=0.25 de=0.005` | `94.8%` | `0.898` | `11.6` | `94.7%` (10/10) | `90.2%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `340` | `98.7%` |
| **PacBio** `te=0.25 de=0.003` | `96.1%` | `0.951` | `8.8` | `94.7%` (10/10) | `94.1%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `227` | `98.7%` |
| **PacBio** `te=0.25 edit=2` | `98.0%` | `0.994` | `4.4` | `94.7%` (10/10) | `100.0%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `52` | `98.7%` |
| **PacBio** **`te=0.25 edit=3` (default)** | `98.0%` | `0.994` | `4.4` | `94.7%` (10/10) | `100.0%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `52` | `98.7%` |
| **PacBio** `te=0.25 edit=5` | `98.0%` | `0.991` | `4.4` | `94.7%` (10/10) | `100.0%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `52` | `98.7%` |
| **PacBio** `te=0.50`, no secondary filter | `86.7%` | `0.844` | `29.5` | `94.7%` (10/10) | `90.2%` (10/10) | `53.7%` (5/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,049` | `98.4%` |
| **PacBio** `te=0.50 de=0.02` | `86.7%` | `0.839` | `29.5` | `94.7%` (10/10) | `90.2%` (10/10) | `53.5%` (5/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,051` | `98.7%` |
| **PacBio** `te=0.50 de=0.03` | `86.7%` | `0.844` | `29.5` | `94.7%` (10/10) | `90.2%` (10/10) | `53.7%` (5/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,049` | `98.4%` |
| **PacBio** `te=0.50 edit=3` | `98.0%` | `0.994` | `4.4` | `94.7%` (10/10) | `100.0%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `52` | `98.7%` |
| **ONT R10** baseline | `83.1%` | `0.743` | `39.7` | `75.7%` (10/10) | `92.1%` (10/10) | `57.7%` (7/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `2,035` | `91.9%` |
| **ONT R10** `te=0`, no secondary filter | `83.2%` | `0.743` | `39.6` | `75.7%` (10/10) | `92.2%` (10/10) | `57.7%` (7/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,957` | `92.4%` |
| **ONT R10** `te=0 edit=3` | `93.0%` | `0.871` | `15.6` | `75.7%` (10/10) | `99.9%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `997` | `93.0%` |
| **ONT R10** `te=0.25`, no secondary filter | `82.7%` | `0.744` | `38.5` | `75.7%` (10/10) | `90.8%` (10/10) | `57.7%` (7/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,052` | `98.5%` |
| **ONT R10** `te=0.25 de=0.02` | `82.7%` | `0.744` | `38.6` | `75.7%` (10/10) | `90.8%` (10/10) | `57.5%` (7/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,056` | `98.6%` |
| **ONT R10** `te=0.25 de=0.01` | `86.1%` | `0.726` | `31.0` | `75.7%` (10/10) | `90.9%` (10/10) | `75.8%` (9/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `734` | `98.6%` |
| **ONT R10** `te=0.25 de=0.005` | `90.0%` | `0.784` | `22.2` | `75.7%` (10/10) | `90.9%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `412` | `98.6%` |
| **ONT R10** `te=0.25 edit=2` | `93.0%` | `0.874` | `15.6` | `75.7%` (10/10) | `99.9%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `148` | `98.7%` |
| **ONT R10** **`te=0.25 edit=3` (default)** | `93.0%` | `0.873` | `15.6` | `75.7%` (10/10) | `99.9%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `148` | `98.7%` |
| **ONT R10** `te=0.25 edit=5` | `93.0%` | `0.872` | `15.6` | `75.7%` (10/10) | `99.9%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `148` | `98.6%` |
| **ONT R10** `te=0.50`, no secondary filter | `82.7%` | `0.744` | `38.5` | `75.7%` (10/10) | `90.8%` (10/10) | `57.7%` (7/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,051` | `98.5%` |
| **ONT R10** `te=0.50 de=0.02` | `82.7%` | `0.744` | `38.6` | `75.7%` (10/10) | `90.8%` (10/10) | `57.5%` (7/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,055` | `98.7%` |
| **ONT R10** `te=0.50 de=0.03` | `82.7%` | `0.744` | `38.5` | `75.7%` (10/10) | `90.8%` (10/10) | `57.7%` (7/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `1,051` | `98.5%` |
| **ONT R10** `te=0.50 edit=3` | `93.0%` | `0.873` | `15.6` | `75.7%` (10/10) | `99.9%` (10/10) | `97.0%` (10/10) | `100.0%` (10/10) | `0/31` / `0/54` (`0`) | `147` | `98.7%` |
