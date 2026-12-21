# BAM Preparation for MAJEC

MAJEC reads genome-aligned BAM files directly. It reads each BAM once and builds equivalence classes (EqCs) from the alignments, so no featureCounts, samtools or bedtools step is needed before `majec_run_pipeline`. How you align affects the result, most of all for transposable elements (TEs) and gene families, which depend on multimapping reads.

In short:

- Use a splice-aware aligner that writes the `NH` tag (STAR or HISAT2), and align to the **genome**. STAR's `Aligned.toTranscriptome.out.bam` is not a valid input.
- **Keep secondary alignments.** They tell MAJEC which other loci a multimapping read could have come from.
- Write `HI` as well for paired-end data.
- Use coordinate-sorted BAMs, and give each BAM a name that resolves to a distinct sample name (see [Sample names](#sample-names)).
- Pass `--paired_end` and `--strandedness` to `majec_run_pipeline` to match the library.

## STAR Alignment

### Recommended Parameters

The following STAR command was used for the benchmarks in the MAJEC paper. It works unchanged with 0.2.0:

```bash
STAR \
    --genomeDir /path/to/STAR_index \
    --readFilesIn sample_R1.fastq.gz sample_R2.fastq.gz \
    --readFilesCommand zcat \
    --outFileNamePrefix sample_ \
    --outSAMtype BAM SortedByCoordinate \
    --outSAMunmapped Within \
    --outSAMattributes NH HI AS NM MD \
    --outFilterType BySJout \
    --outFilterMultimapNmax 100 \
    --outSAMmultNmax 100 \
    --outMultimapperOrder Random \
    --winAnchorMultimapNmax 100 \
    --outFilterMismatchNmax 999 \
    --outFilterMismatchNoverLmax 0.04 \
    --alignIntronMin 20 \
    --alignIntronMax 1000000 \
    --alignMatesGapMax 1000000 \
    --alignSJoverhangMin 8 \
    --alignSJDBoverhangMin 3 \
    --outFilterIntronMotifs RemoveNoncanonical \
    --runThreadN 16 \
    --genomeLoad NoSharedMemory
```

Build the STAR index with the same gene GTF you give to `majec_precompute_annotations` (`--sjdbGTFfile`), so that STAR knows the annotated junctions. MAJEC uses only annotated junctions.

### Critical Parameters for TE Quantification

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `--outSAMattributes NH HI AS NM MD` | Write the NH, HI and AS tags | MAJEC needs `NH` and uses `HI` for paired-end data (see [Alignment tags](#alignment-tags-nh-hi-as)). `NM` and `MD` are not used by MAJEC. STAR's `Standard` set (`NH HI AS nM`) also works. |
| `--outFilterMultimapNmax 100` | Allow up to 100 alignments per read | Essential for TE quantification; many TE reads map to 10–50+ locations. STAR reports reads with more loci than this as unmapped, and its default of 10 discards many TE reads. |
| `--outSAMmultNmax 100` | Write up to 100 alignments per read to the BAM | MAJEC builds a multimapping read's EqC from the alignments present in the BAM. A locus that is not written cannot be a candidate. Keep this equal to `--outFilterMultimapNmax`, or at STAR's default of `-1` (write all of them). |
| `--winAnchorMultimapNmax 100` | Allow alignment seeds (anchors) that map to many loci | Lets STAR find alignments for reads from high-copy repeats and repetitive genes. |
| `--outMultimapperOrder Random` | Randomize alignment order | Avoids systematic bias toward specific TE copies when not every alignment is reported. |
| `--outFilterMismatchNmax 999` | Disable the hard mismatch cap | Used together with the fraction-based filter below. This is not a typo. |
| `--outFilterMismatchNoverLmax 0.04` | Allow mismatches up to 4% of read length | This is the parameter that actually controls mismatch stringency. It scales with read length (about 6 mismatches for 150 bp reads), so it adapts better than a hard cap. |
| `--outFilterIntronMotifs RemoveNoncanonical` | Remove non-canonical splice junctions | Reduces spurious junction calls that can confuse isoform resolution. |

**Note:** STAR parameters are dataset-dependent. The values above are a reasonable starting point, but you may need to adjust for your read length, genome, and library type. For TE work, the multimapping parameters (`100`) matter most.

### Other Aligners

- **HISAT2** writes `NH`. It reports at most `-k` alignments per read (default 5 for a standard index), so raise `-k` for TE work. HISAT2 writes SAM, so sort it into a BAM, for example `hisat2 ... | samtools sort -o sample.bam`. Use the [tag check](#check-the-alignment-tags) to see which tags your BAM carries.
- **Short-read aligners that do not write NH** are not a supported input. Without NH, the pure-Python builder (pysam) counts every read as unique. With the compiled builder (majec-core), read-name multiplicity derivation switches on automatically (for ONT and PacBio BAMs, pass `--long_read`; see [Long Reads](#long-reads-ont--pacbio)).

## What MAJEC Reads From a BAM

### Alignment tags (NH, HI, AS)

| Tag | Used for | If missing |
|-----|----------|------------|
| `NH` | Multiplicity. An alignment with `NH` = 1 and MAPQ ≥ 30 is unique. An alignment with `NH` > 1 belongs to a multimapper, whatever its MAPQ. Unique alignments with MAPQ < 30 are not counted. | With majec-core and `--long_read` (or the default `--derive_multiplicity auto`), MAJEC derives multiplicity from read names if none of the first 10,000 mapped records carries `NH` (see below). With the pure-Python builder, reads without `NH` are counted as unique, their secondary alignments are discarded, and the log warns when more than 1% of primary alignments lack the tag. |
| `HI` | Pairing the two mates of each alignment of a multimapping paired-end fragment, so that mates are matched at the same locus. | All alignments of a fragment share one key, so a mate at one locus can be paired with a mate at another. |
| `AS` | Only in `--long_read` / no-NH mode when `--lr_score_ratio` is above 0. | Not needed for short reads. |

### Which records are used

- **Secondary alignments** (flag 0x100) are used. They carry the other loci of multimapping reads. Do not remove them (for example with `samtools view -F 0x100`), and do not filter the BAM by MAPQ before running MAJEC. Either step removes multimappers or hides their alternative loci.
- **Supplementary alignments** (flag 0x800) are skipped.
- **Unmapped records** are counted in the scan statistics and otherwise ignored.
- **Duplicate and QC-fail flags** (0x400, 0x200) are not checked, so those records are counted. Remove them beforehand if you want them excluded.
- Reads on contigs that are absent from the annotation contribute nothing. Check that [chromosome names match](#verify-chromosome-naming).

### Sorting and indexing

`majec_run_pipeline` streams each BAM from start to end. It does not read the index and does not depend on sort order. A multimapping read's alignments are collected by read name across the whole file, and mates are matched by read name and `HI`.

Coordinate-sorted BAMs, as written by STAR with `--outSAMtype BAM SortedByCoordinate`, are the tested input. MAJEC itself does not need an index, but samtools and genome browsers use one, so indexing is still worthwhile.

### Strandedness

Set `--strandedness` to match the library. The values follow featureCounts `-s`:

| `--strandedness` | Library | HTSeq / TopHat equivalent |
|------------------|---------|---------------------------|
| `0` | Unstranded | `--stranded no` / `fr-unstranded` |
| `1` | Stranded; read 1 is on the transcript strand | `--stranded yes` / `fr-secondstrand` |
| `2` | Reverse-stranded; read 1 is antisense to the transcript (dUTP-based kits such as Illumina TruSeq Stranded) | `--stranded reverse` / `fr-firststrand` |

The `majec_run_pipeline` default is `0`, so set it explicitly for stranded libraries. `majec_calc_thresholds` defaults to `2`. Use the same value for both. If you are unsure, check one BAM with a tool such as RSeQC's `infer_experiment.py`. Single-end reads are treated as read 1.

### Single-end and paired-end data

- **Paired-end:** pass `--paired_end`. Each fragment is counted once.
  - The two mates' candidate transcript sets are intersected (if the intersection is empty, the union is used).
  - A mate whose partner never appears, for example because it is unmapped or lies outside annotated exons, is counted on its own.
  - The fragment-length distribution is measured from uniquely mapped pairs during the same scan and used for TPM effective lengths.
- **Single-end:** omit `--paired_end`. Fragment lengths cannot be measured, so TPM uses annotated transcript lengths unless you pass `--mean_fragment_length`.
- If you omit `--paired_end` on paired-end data, each mate is counted as a separate fragment. Counts roughly double, the mates are not intersected, and no fragment lengths are measured.
- `--paired_end` and `--strandedness` apply to every BAM in a run, so quantify libraries of different layouts or strandedness in separate runs.

The counting unit for paired-end data is the fragment. In 0.1.5, each mate of a uniquely mapped pair was counted separately, so 0.2.0 unique counts are about half of 0.1.5's. Single-end counts are unaffected. See [`CHANGELOG.md`](../CHANGELOG.md).

## Sample Names

MAJEC names each sample after its BAM file. It removes a chain of trailing suffixes separated by `.` or `_`: `Aligned`, `sortedByCoord`, `toTranscriptome`, `out`, `sortedByName`, `sorted`, `dedup`, `mkdup`, `pe`, `se`, `bam`, `sam` and `cram` (case-insensitive). It then removes one leading `sorted_` or `dedup_`. If nothing informative is left (an empty name, `aligned`, `output` or `results`), the name of the BAM's parent directory is used instead.

| BAM path | Sample name |
|----------|-------------|
| `star/S1_Aligned.sortedByCoord.out.bam` | `S1` |
| `star/S1/Aligned.sortedByCoord.out.bam` | `S1` (parent directory) |
| `bams/ctrl_rep1.sorted.dedup.bam` | `ctrl_rep1` |
| `bams/sorted_A.bam` | `A` |
| `bams/sample_se.bam` | `sample` |

- Every BAM in a run must resolve to a different name. When you merge runs with `majec_build_db`, a sample may appear in only one run.
- These names must match the `sample_id` column of the metadata file used by `majec_build_db` (see [post_quantification.md](post_quantification.md)).
- In 0.1.5, STAR's default `Aligned.sortedByCoord.out.bam` was named `Aligned`. Update existing metadata files if your BAMs use that name.

## Long Reads (ONT & PacBio)

MAJEC 0.3.0 includes a dedicated long-read BAM scanner behind `--long_read`, separate from the short-read scanner. **It is implemented only in majec-core**, the compiled Rust builder, so `--long_read` needs `pip install "majec[rust]"` (see [Choosing a builder](installation.md#choosing-a-builder)); there is no pure-Python long-read mode. It supports Oxford Nanopore direct RNA (RNA004 / RNA002), ONT direct cDNA and PCR-cDNA (R10.4.1 / R9.4.1), and PacBio Iso-Seq / Kinnex HiFi aligned to the genome with `minimap2` or `pbmm2`.

### Recommended `minimap2` Commands

1. **Build a junction BED12 file from your gene GTF** so `minimap2` snaps splice junctions to annotated boundaries:

   ```bash
   paftools.js gff2bed genes.gtf > junctions.bed
   ```

   > **Note on GTF ordering:** `paftools.js gff2bed` requires exons of the same transcript to appear contiguously (standard GENCODE/Ensembl GTFs already satisfy this). If your GTF was coordinate-sorted or has interleaved transcripts, group exons by `transcript_id` before converting; otherwise `paftools.js` splits transcripts into single-exon records and drops most introns.

2. **Align to the genome** matching your library chemistry, keeping secondary alignments (`--secondary=yes -N 20 -p 0.8`; raise `-N` to `50` for TE-focused runs):

   ```bash
   # PacBio HiFi / Iso-Seq / Kinnex (oriented sense reads -> --strandedness 1)
   minimap2 -ax splice:hq -uf --junc-bed junctions.bed -G 200k \
       --secondary=yes -N 20 -p 0.8 -t 16 genome.fa reads.fastq.gz \
       | samtools sort -@ 4 -o sample.bam

   # ONT RNA004 direct RNA (Q20+ sense reads -> --strandedness 1)
   minimap2 -ax splice -uf --junc-bed junctions.bed -G 200k \
       --secondary=yes -N 20 -p 0.8 -t 16 genome.fa reads.fastq.gz \
       | samtools sort -@ 4 -o sample.bam

   # Older ONT RNA002 direct RNA (lower accuracy -> add -k14; --strandedness 1)
   minimap2 -ax splice -uf -k14 --junc-bed junctions.bed -G 200k \
       --secondary=yes -N 20 -p 0.8 -t 16 genome.fa reads.fastq.gz \
       | samtools sort -@ 4 -o sample.bam

   # ONT cDNA / direct cDNA (unstranded -> --strandedness 0; MAJEC infers strand from ts:A)
   minimap2 -ax splice --junc-bed junctions.bed -G 200k \
       --secondary=yes -N 20 -p 0.8 -t 16 genome.fa reads.fastq.gz \
       | samtools sort -@ 4 -o sample.bam
   ```

   - **Max intron size (`-G`):** `minimap2`'s default `-G 200k` covers >99% of human introns at ~12–20 GB RAM. Raising `-G` to `1000k` alongside `-N 20 -t 16` can spike DP alignment memory above 64–96 GB; only raise `-G` on high-memory nodes if very long introns matter for your genes of interest.
   - **Keep secondary alignments:** do not pass `--secondary=no`. Secondary alignments carry the alternative loci of multimapping reads (gene families, paralogs, and TEs) into MAJEC's EM.
   - **Prefer a genome without alt-haplotype contigs** (GENCODE's `GRCh38.primary_assembly.genome.fa` or the GRCh38 no-alt analysis set). With UCSC `hg38.fa`, reads in alt-covered regions (MHC, KIR, LILR) also align equally well to the alt copies. MAJEC still counts such a read as unique at its one annotated locus, but it weights the read's junction counts `1/NH`, which weakens the coverage-profile priors in those regions.
   - **Unguided BAMs and `pbmm2`:** existing BAMs aligned without `--junc-bed` or with `pbmm2` work directly — `--long_read` snaps shifted splice junctions within `±5 bp` (`--lr_junc_slop`) and gracefully handles missing `AS`/`de`/`ts` tags (for `pbmm2`, pass `--strandedness 1` for oriented FLNC reads).

### Zero-Sort Streaming Mode (O(1) Scan RAM)

`minimap2` writes all alignments of a read together and marks its output `@HD SO:unsorted GO:query` (checked with minimap2 2.30). Converting that output to BAM without sorting lets `majec_run_pipeline --long_read` stream it in constant scan memory, with counts bit-identical to the same reads coordinate-sorted:

```bash
minimap2 -ax splice -uf --junc-bed junctions.bed -G 200k \
    --secondary=yes -N 20 -p 0.8 -t 16 genome.fa reads.fastq.gz \
  | samtools view -@ 4 -b -o sample.unsorted.bam -
```

A name-sorted BAM (`samtools sort -n`, header `SO:queryname`) streams too. MAJEC streams only when the header promises grouping by read name (`SO:queryname`, or `GO:query` on an unsorted file; it ignores `GO:query` under `SO:coordinate`, which samtools 1.6 leaves behind after a coordinate sort), and it checks the promise as it reads: if a read's alignments are not together, it stops with an error rather than miscounting. Do not edit a header to claim `SO:queryname` for data that is not name-sorted; other tools trust it.

### Strandedness for Long-Read Libraries

| Protocol | `--strandedness` | Notes |
|---|---|---|
| ONT direct RNA (RNA004 / RNA002) | `1` | Native RNA molecules align on the transcript sense strand. |
| PacBio Iso-Seq / Kinnex FLNC (`minimap2 -uf` or `pbmm2`) | `1` | Poly(A)-oriented full-length non-chimeric reads align on the transcript sense strand. |
| ONT cDNA / direct cDNA (unstranded) | `0` | MAJEC automatically uses `minimap2`'s `ts:A` (or `XS:A`) splice-motif strand tag per spliced read, falling back to unstranded matching when no strand-matched candidate exists (disable with `--no_lr_ts_strand`). |

See [Usage Guide](usage_guide.md#parameter-reference) for all `--long_read` pipeline flags, and [Long-Read Validation](long_read_validation.md) for benchmarks across ONT direct RNA, ONT cDNA, PacBio Iso-Seq/HiFi, and joint gene+TE datasets.

## Post-Alignment Checks

### Index and verify the BAM

```bash
samtools index sample_Aligned.sortedByCoord.out.bam

# Quick integrity check
samtools quickcheck sample_Aligned.sortedByCoord.out.bam

# Alignment statistics
samtools flagstat sample_Aligned.sortedByCoord.out.bam

# Sort order (expect SO:coordinate)
samtools view -H sample_Aligned.sortedByCoord.out.bam | grep '^@HD'
```

### Check the alignment tags

Count how many of the first 10,000 mapped records carry each tag:

```bash
samtools view -F 0x4 sample_Aligned.sortedByCoord.out.bam | head -n 10000 | awk '
    { for (i = 12; i <= NF; i++) { t = substr($i, 1, 3); if (t == "NH:" || t == "HI:" || t == "AS:") n[t]++ } }
    END { printf "records: %d  NH: %d  HI: %d  AS: %d\n", NR, n["NH:"], n["HI:"], n["AS:"] }'
```

For a STAR BAM aligned as above, all three counts equal the number of records.

### Check the multimapper rate

STAR reports this in its final log:

```bash
grep -E "Uniquely mapped reads %|mapped to multiple loci|mapped to too many loci" sample_Log.final.out
```

A large "% of reads mapped to too many loci" means `--outFilterMultimapNmax` is discarding reads; raise it. For any aligner, you can count primary alignments by `NH`:

```bash
samtools view -F 0x904 sample_Aligned.sortedByCoord.out.bam | awk '
    { nh = 1; for (i = 12; i <= NF; i++) if ($i ~ /^NH:i:/) { nh = substr($i, 6); break }
      if (nh == 1) unique++; else multi++ }
    END { printf "Unique: %d\nMulti: %d\nMulti fraction: %.3f\n", unique, multi, multi / (unique + multi) }'
```

The multimapper fraction depends on the genome, the library type (total RNA vs polyA) and the aligner settings. Compare it with similar libraries rather than with a fixed threshold.

### Verify chromosome naming

Chromosome names in the BAM must match your GTF annotations (gene and TE):

```bash
# BAM chromosomes (from the header)
samtools view -H sample_Aligned.sortedByCoord.out.bam | awk '$1 == "@SQ" { sub(/^SN:/, "", $2); print $2 }' | head

# GTF chromosomes
grep -v '^#' your_annotation.gtf | cut -f1 | sort -u | head
```

## Expected Files

After alignment, you should have:

```
sample_Aligned.sortedByCoord.out.bam      # Main input for MAJEC
sample_Aligned.sortedByCoord.out.bam.bai  # BAM index (optional for MAJEC)
sample_Log.final.out                      # Alignment statistics
sample_SJ.out.tab                         # Splice junction table (not used by MAJEC)
```

Next: run `majec_run_pipeline` as described in [usage_guide.md](usage_guide.md).
