//! Dedicated long-read BAM scanner for MAJEC (`--long_read`).
//!
//! Kept completely separate from `bam_processing.rs` so the short-read hot loop
//! retains zero extra branches, zero speed regression, and bit-identical output.
//!
//! Key long-read behaviours implemented here:
//!   1. CIGAR block merging across insertions and small deletions (`lr_indel_merge`,
//!      default 20 bp) so noisy ONT/PacBio reads produce ~1 block per exon rather
//!      than 20–100+ indel fragments.
//!   2. Splice-motif strand hint (`ts:A` from minimap2, `XS:A` fallback) when
//!      `strandedness == 0`, with automatic unstranded fallback if the stranded
//!      query returns empty.
//!   3. Fuzzy splice-junction snapping (`±lr_junc_slop`, default 5 bp) via an O(1)
//!      exact fast-path + O(log J) binary-search fallback per (chrom, strand).
//!   4. Asymmetric exon containment (`±lr_junc_slop` at internal splice boundaries,
//!      `±lr_term_slop` default 50 bp ONLY at outer 5'/3' transcript ends).
//!   5. Optional Full-Splice-Match (FSM) refinement (`lr_fsm_prefer`).
//!   6. Optional read-in-TE overlap fraction guard (`lr_te_min_frac`): a TE stays a
//!      candidate only if it covers at least that fraction of the read's merged aligned
//!      blocks, so long intronic/UTR reads grazing an embedded short TE do not siphon mass.
//!   7. Multiplicity derived by read name, from every mapped primary and secondary
//!      alignment (annotated or not), with two memory-efficient backends giving
//!      bit-identical results:
//!        - Streaming for files grouped by read name (`SO:queryname`, or `GO:query` on an
//!          unsorted file such as minimap2's raw output), checked as it goes: O(1) RAM.
//!        - Coordinate-sorted compact buffer: interned EqC and junction IDs, 128-bit
//!          read-name hashes, inline single-alignment slots.
//!
//! The filters are off unless requested (`lr_max_edit_diff=None`, `lr_te_min_frac=0`);
//! `majec_run_pipeline --long_read` passes its defaults (3.0 and 0.25) explicitly.
//!   8. Post-filter classification by annotated survivors (one -> unique, several ->
//!      multimapper, none -> no feature) and 1/NH junction tallying with NH = every
//!      surviving alignment, matching MAJEC 0.3.0's `fragment_1/NH` rule.
//!   9. Optional gap-compressed divergence (`de:f`) relative filter (`lr_max_de_diff`),
//!      intron-free edit-count filter (`lr_max_edit_diff`, scaling `de:f` to the read's
//!      longest alignment with a clip guard so long TEs like 6 kb L1HS resolve paralogs
//!      without raw-AS intron bias against spliced genes), and `lr_score_ratio`, with
//!      explicit missing-tag diagnostics (`pbmm2`).

use std::collections::HashMap;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use noodles::bam;
use noodles::sam;
use noodles::sam::alignment::record::cigar::op::Kind;
use noodles::sam::alignment::record::data::field::Tag;
use noodles::sam::alignment::record::Cigar as CigarTrait;
use noodles::sam::alignment::record_buf::data::field::Value;
use noodles::sam::header::record::value::map::header::tag as header_tag;
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};

use crate::exon_index::ExonIntervalIndex;

const DONOR_OFFSET: i64 = 0;
const ACCEPTOR_OFFSET: i64 = 1;

/// Extract merged aligned blocks, splice junctions, matched base count, and
/// gap-compressed alignment length (`M/=/X` bases + number of `I`/`D` events,
/// matching minimap2's `de:f` denominator while ignoring `N` introns and clips).
///
/// Adjacent `M`/`=`/`X` segments separated only by insertions (`I`) or deletions
/// of length `<= max_indel_merge` are merged into a single block. Intron skips (`N`)
/// always break blocks and emit `(donor, acceptor)` splice junctions; large deletions
/// (`D > max_indel_merge`) break blocks without emitting a splice junction.
fn parse_cigar_merged(
    cigar: &sam::alignment::record_buf::Cigar,
    ref_start_0based: i64,
    max_indel_merge: u32,
) -> (Vec<(u32, u32)>, Vec<(u32, u32)>, u32, u32) {
    let mut blocks: Vec<(u32, u32)> = Vec::with_capacity(8);
    let mut junctions: Vec<(u32, u32)> = Vec::with_capacity(8);
    let mut pos = ref_start_0based;
    let mut aligned_bp: u32 = 0;
    let mut gc_len: u32 = 0;
    let mut pending_break = false;

    for op in cigar.as_ref().iter() {
        let len = op.len();
        match op.kind() {
            Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch => {
                let st = (pos + 1) as u32;
                let en = (pos + len as i64) as u32;
                aligned_bp = aligned_bp.saturating_add(len as u32);
                gc_len = gc_len.saturating_add(len as u32);
                if let Some(last) = blocks.last_mut() {
                    let gap = st.saturating_sub(last.1).saturating_sub(1);
                    if !pending_break && gap <= max_indel_merge {
                        last.1 = en;
                    } else {
                        blocks.push((st, en));
                    }
                } else {
                    blocks.push((st, en));
                }
                pending_break = false;
                pos += len as i64;
            }
            Kind::Insertion => {
                gc_len = gc_len.saturating_add(1);
            }
            Kind::Deletion => {
                gc_len = gc_len.saturating_add(1);
                if (len as u32) > max_indel_merge {
                    pending_break = true;
                }
                pos += len as i64;
            }
            Kind::Skip => {
                let donor = (pos + DONOR_OFFSET) as u32;
                let acceptor = (pos + len as i64 + ACCEPTOR_OFFSET) as u32;
                junctions.push((donor, acceptor));
                pending_break = true;
                pos += len as i64;
            }
            _ => {}
        }
    }

    (blocks, junctions, aligned_bp, gc_len)
}

/// Infer strand from explicit library strandedness (`0`, `1`, `2`), single-end.
#[inline]
fn infer_se_strand(is_reverse: bool, strandedness: u8) -> u8 {
    match strandedness {
        1 => {
            if is_reverse {
                b'-'
            } else {
                b'+'
            }
        }
        2 => {
            if is_reverse {
                b'+'
            } else {
                b'-'
            }
        }
        _ => 0,
    }
}

/// Extract transcript strand from minimap2's `ts:A` tag (or STAR/pbmm2 `XS:A` fallback).
///
/// Minimap2 convention: `ts:A:+` means transcript strand == alignment strand
/// (`!is_reverse -> '+'`, `is_reverse -> '-'`); `ts:A:-` means opposite strand.
/// `XS:A` directly gives genomic transcript strand (`'+'` or `'-'`).
fn extract_splice_strand(
    data: &sam::alignment::record_buf::Data,
    is_reverse: bool,
    ts_tag: &Tag,
    xs_tag: &Tag,
) -> u8 {
    if let Some(val) = data.get(ts_tag) {
        let ch = match val {
            Value::Character(c) => Some(*c),
            Value::String(s) => <_ as AsRef<[u8]>>::as_ref(s).first().copied(),
            _ => None,
        };
        match ch {
            Some(b'+') => return if is_reverse { b'-' } else { b'+' },
            Some(b'-') => return if is_reverse { b'+' } else { b'-' },
            _ => {}
        }
    }
    if let Some(val) = data.get(xs_tag) {
        let ch = match val {
            Value::Character(c) => Some(*c),
            Value::String(s) => <_ as AsRef<[u8]>>::as_ref(s).first().copied(),
            _ => None,
        };
        match ch {
            Some(b'+') => return b'+',
            Some(b'-') => return b'-',
            _ => {}
        }
    }
    0
}

/// 128-bit read-name fingerprint: avoids heap-allocating 60M read-name strings in
/// coordinate-sorted long-read mode. Combines FxHash + FNV-1a over the reversed bytes
/// (with the length mixed in); a collision needs both 64-bit halves to collide.
#[inline]
fn hash_read_name_128(name: &[u8]) -> (u64, u64) {
    let mut h1 = FxHasher::default();
    name.hash(&mut h1);
    let a = h1.finish();

    // Independent 64-bit FNV-1a over reversed bytes + length mixing
    let mut b: u64 = 0xcbf29ce484222325 ^ (name.len() as u64).wrapping_mul(0x9e3779b97f4a7c15);
    for &byte in name.iter().rev() {
        b ^= byte as u64;
        b = b.wrapping_mul(0x100000001b3);
    }
    (a, b)
}

/// `eqc_id` of an alignment that hit no annotated feature (unannotated contig, no exon
/// overlap, or every candidate removed by the TE guard). Such alignments are still
/// buffered so the secondary filters and the read's multiplicity see every locus the
/// aligner reported, then dropped before counting.
const NO_FEATURE: u32 = u32::MAX;
const F_HAS_AS: u8 = 1;
const F_PRIMARY: u8 = 2;
/// Bits 2-4 of `CompactAln::flags`: the alignment's library-context QC code, counted
/// once per read in `flush_read_alignments`. 0 = none (gene bodies not loaded), 1-4 =
/// `ExonIntervalIndex::classify_no_feature` classes of a NO_FEATURE alignment, 5/6 =
/// has a non-TE feature (spliced / unspliced), 7 = TE features only.
const QC_SHIFT: u8 = 2;
const QC_MASK: u8 = 0b111 << QC_SHIFT;
const QC_GENE_SPLICED: u8 = 5;
const QC_GENE_UNSPLICED: u8 = 6;
const QC_TE_ONLY: u8 = 7;

/// Compact per-alignment record (24 bytes, zero padding, zero heap allocation).
#[derive(Clone, Copy)]
struct CompactAln {
    eqc_id: u32, // interned feature set, or NO_FEATURE
    score: i32,
    junc_start: u32,
    gc_len: u32, // gap-compressed alignment length (M/=/X bases + I/D events; ignores N introns)
    de: f32,     // minimap2 gap-compressed divergence (de:f); f32::NAN if absent
    junc_len: u16,
    mapq: u8,
    flags: u8, // F_HAS_AS | F_PRIMARY | QC code << QC_SHIFT
}

impl CompactAln {
    #[inline]
    fn has_as(&self) -> bool {
        self.flags & F_HAS_AS != 0
    }
    #[inline]
    fn is_primary(&self) -> bool {
        self.flags & F_PRIMARY != 0
    }
    #[inline]
    fn qc_code(&self) -> u8 {
        (self.flags & QC_MASK) >> QC_SHIFT
    }
}

/// Inline storage for single-alignment reads (~75–85% of reads allocate no Vec).
enum ReadSlot {
    One(CompactAln),
    Many(Vec<CompactAln>),
}

impl ReadSlot {
    #[inline]
    fn push(&mut self, aln: CompactAln) {
        match self {
            ReadSlot::One(first) => {
                let f = *first;
                *self = ReadSlot::Many(vec![f, aln]);
            }
            ReadSlot::Many(v) => v.push(aln),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[CompactAln] {
        match self {
            ReadSlot::One(a) => std::slice::from_ref(a),
            ReadSlot::Many(v) => v.as_slice(),
        }
    }
}

/// Interns sorted `Vec<u32>` feature sets into compact `u32` IDs.
struct EqcInterner {
    to_id: FxHashMap<Vec<u32>, u32>,
    sets: Vec<Vec<u32>>,
}

impl EqcInterner {
    fn new() -> Self {
        EqcInterner {
            to_id: FxHashMap::default(),
            sets: Vec::new(),
        }
    }

    #[inline]
    fn intern(&mut self, feats: Vec<u32>) -> u32 {
        if let Some(&id) = self.to_id.get(&feats) {
            return id;
        }
        let id = self.sets.len() as u32;
        self.to_id.insert(feats.clone(), id);
        self.sets.push(feats);
        id
    }

    #[inline]
    fn get(&self, id: u32) -> &[u32] {
        &self.sets[id as usize]
    }
}

/// Strand-aware exact + fuzzy (`±slop`) splice-junction index built for LR mode.
struct LrJunctionIndex {
    /// Exact lookup: (chrom_id, strand, donor, acceptor) -> sorted tx list.
    /// Strand `0` holds the unstranded union.
    exact: FxHashMap<(usize, u8, u32, u32), Vec<u32>>,
    /// Sorted list of `(donor, acceptor)` per `(chrom_id, strand)` for O(log J) snapping.
    sorted_keys: FxHashMap<(usize, u8), Vec<(u32, u32)>>,
}

impl LrJunctionIndex {
    fn build(
        junction_unstranded: HashMap<String, Vec<u32>>,
        exon_index: &ExonIntervalIndex,
    ) -> Self {
        let mut exact: FxHashMap<(usize, u8, u32, u32), Vec<u32>> = FxHashMap::default();
        let mut sorted_keys: FxHashMap<(usize, u8), Vec<(u32, u32)>> = FxHashMap::default();

        for (k, mut txs) in junction_unstranded {
            let mut parts = k.split(|c| c == ':' || c == '-');
            let (Some(chrom), Some(d_str), Some(a_str)) =
                (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let Some(chrom_id) = exon_index.get_chrom_id(chrom) else {
                continue;
            };
            let (Ok(donor), Ok(acceptor)) = (d_str.parse::<u32>(), a_str.parse::<u32>()) else {
                continue;
            };
            txs.sort_unstable();
            txs.dedup();

            // Partition transcripts by strand so strand-filtered snapping never crosses strands
            let mut plus_txs: Vec<u32> = Vec::new();
            let mut minus_txs: Vec<u32> = Vec::new();
            for &tx in &txs {
                match exon_index.get_tx_strand(tx) {
                    b'+' => plus_txs.push(tx),
                    b'-' => minus_txs.push(tx),
                    _ => {
                        plus_txs.push(tx);
                        minus_txs.push(tx);
                    }
                }
            }

            if !plus_txs.is_empty() {
                exact.insert((chrom_id, b'+', donor, acceptor), plus_txs);
                sorted_keys
                    .entry((chrom_id, b'+'))
                    .or_default()
                    .push((donor, acceptor));
            }
            if !minus_txs.is_empty() {
                exact.insert((chrom_id, b'-', donor, acceptor), minus_txs);
                sorted_keys
                    .entry((chrom_id, b'-'))
                    .or_default()
                    .push((donor, acceptor));
            }
            exact.insert((chrom_id, 0, donor, acceptor), txs);
            sorted_keys
                .entry((chrom_id, 0))
                .or_default()
                .push((donor, acceptor));
        }

        for list in sorted_keys.values_mut() {
            list.sort_unstable();
            list.dedup();
        }

        LrJunctionIndex { exact, sorted_keys }
    }

    /// Look up `(donor, acceptor)` on `(chrom_id, strand)` (0 = unstranded).
    /// Returns `Some(((matched_donor, matched_acceptor), &[tx_ids], was_snapped))`.
    #[inline]
    fn lookup(
        &self,
        chrom_id: usize,
        strand: u8,
        donor: u32,
        acceptor: u32,
        slop: u32,
    ) -> Option<((u32, u32), &[u32], bool)> {
        if let Some(txs) = self.exact.get(&(chrom_id, strand, donor, acceptor)) {
            return Some(((donor, acceptor), txs.as_slice(), false));
        }
        if slop == 0 {
            return None;
        }
        let keys = self.sorted_keys.get(&(chrom_id, strand))?;
        let lo_d = donor.saturating_sub(slop);
        let hi_d = donor.saturating_add(slop);
        let start_idx = keys.partition_point(|&(jd, _)| jd < lo_d);

        let mut best_dist = u32::MAX;
        let mut best_pair = (0u32, 0u32);
        for &(jd, ja) in &keys[start_idx..] {
            if jd > hi_d {
                break;
            }
            let da = ja.abs_diff(acceptor);
            if da <= slop {
                let dist = jd.abs_diff(donor) + da;
                if dist < best_dist {
                    best_dist = dist;
                    best_pair = (jd, ja);
                }
            }
        }
        if best_dist < u32::MAX {
            let txs = self
                .exact
                .get(&(chrom_id, strand, best_pair.0, best_pair.1))?;
            Some((best_pair, txs.as_slice(), true))
        } else {
            None
        }
    }
}

/// Stats counters for the long-read BAM scan (superset of BamStats keys expected downstream).
struct LrBamStats {
    total_reads: u64,
    unique_mapped: u64,
    multimapped: u64,
    unmapped: u64,
    supplementary_skipped: u64,
    low_mapq_unique: u64,
    no_feature: u64,
    spliced_reads: u64,
    junction_refined: u64,
    junction_novel: u64,
    junction_incompatible: u64,
    exon_refined: u64,
    exon_incompatible: u64,
    unique_eqc_size_1: u64,
    lr_reads_buffered: u64,
    lr_reads_unique: u64,
    lr_reads_multi: u64,
    lr_alignments_dropped: u64,
    lr_multi_rescued_low_mapq: u64,
    lr_secondary_no_feature: u64,
    lr_junc_snapped: u64,
    lr_ts_strand_used: u64,
    lr_ts_strand_fallback: u64,
    lr_fsm_refined: u64,
    lr_te_filtered: u64,
    lr_missing_as_count: u64,
    lr_missing_de_count: u64,
    lr_primary_no_feature: u64,
    lr_unparsed: u64,
    lr_name_collisions: u64,
    lr_unnamed_reads: u64,
    lr_unique_unannotated_loci: u64,
    lr_queryname_streaming: bool,
    read_length_samples: Vec<u32>,
    read_length_sampling_done: bool,
    has_gene_body_qc: bool,
    no_feature_intronic_sense: u64,
    no_feature_intronic_antisense: u64,
    no_feature_exonic_antisense: u64,
    no_feature_intergenic: u64,
    gene_assigned_spliced: u64,
    gene_assigned_unspliced: u64,
}

impl LrBamStats {
    fn new(streaming: bool) -> Self {
        LrBamStats {
            total_reads: 0,
            unique_mapped: 0,
            multimapped: 0,
            unmapped: 0,
            supplementary_skipped: 0,
            low_mapq_unique: 0,
            no_feature: 0,
            spliced_reads: 0,
            junction_refined: 0,
            junction_novel: 0,
            junction_incompatible: 0,
            exon_refined: 0,
            exon_incompatible: 0,
            unique_eqc_size_1: 0,
            lr_reads_buffered: 0,
            lr_reads_unique: 0,
            lr_reads_multi: 0,
            lr_alignments_dropped: 0,
            lr_multi_rescued_low_mapq: 0,
            lr_secondary_no_feature: 0,
            lr_junc_snapped: 0,
            lr_ts_strand_used: 0,
            lr_ts_strand_fallback: 0,
            lr_fsm_refined: 0,
            lr_te_filtered: 0,
            lr_missing_as_count: 0,
            lr_missing_de_count: 0,
            lr_primary_no_feature: 0,
            lr_unparsed: 0,
            lr_name_collisions: 0,
            lr_unnamed_reads: 0,
            lr_unique_unannotated_loci: 0,
            lr_queryname_streaming: streaming,
            read_length_samples: Vec::with_capacity(10_000),
            read_length_sampling_done: false,
            has_gene_body_qc: false,
            no_feature_intronic_sense: 0,
            no_feature_intronic_antisense: 0,
            no_feature_exonic_antisense: 0,
            no_feature_intergenic: 0,
            gene_assigned_spliced: 0,
            gene_assigned_unspliced: 0,
        }
    }

    fn to_pydict<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        let d = PyDict::new(py);
        d.set_item("long_read_mode", true).unwrap();
        d.set_item("multiplicity_derived", true).unwrap();
        d.set_item("lr_queryname_streaming", self.lr_queryname_streaming)
            .unwrap();
        d.set_item("total_reads", self.total_reads).unwrap();
        d.set_item("unique_mapped", self.unique_mapped).unwrap();
        d.set_item("multimapped", self.multimapped).unwrap();
        d.set_item("unmapped", self.unmapped).unwrap();
        d.set_item("supplementary_skipped", self.supplementary_skipped)
            .unwrap();
        d.set_item("low_mapq_unique", self.low_mapq_unique).unwrap();
        d.set_item("no_feature", self.no_feature).unwrap();
        d.set_item("spliced_reads", self.spliced_reads).unwrap();
        d.set_item("junction_refined", self.junction_refined)
            .unwrap();
        d.set_item("junction_novel", self.junction_novel).unwrap();
        d.set_item("junction_incompatible", self.junction_incompatible)
            .unwrap();
        d.set_item("exon_refined", self.exon_refined).unwrap();
        d.set_item("exon_incompatible", self.exon_incompatible)
            .unwrap();
        d.set_item("unique_eqc_size_1", self.unique_eqc_size_1)
            .unwrap();
        d.set_item("paired_reads_processed", 0u64).unwrap();
        d.set_item("paired_intersection_empty", 0u64).unwrap();
        d.set_item("orphaned_mates", 0u64).unwrap();
        d.set_item("lr_reads_buffered", self.lr_reads_buffered)
            .unwrap();
        d.set_item("lr_reads_unique", self.lr_reads_unique).unwrap();
        d.set_item("lr_reads_multi", self.lr_reads_multi).unwrap();
        d.set_item("lr_alignments_dropped", self.lr_alignments_dropped)
            .unwrap();
        d.set_item("lr_multi_rescued_low_mapq", self.lr_multi_rescued_low_mapq)
            .unwrap();
        d.set_item("lr_secondary_no_feature", self.lr_secondary_no_feature)
            .unwrap();
        d.set_item("lr_junc_snapped", self.lr_junc_snapped).unwrap();
        d.set_item("lr_ts_strand_used", self.lr_ts_strand_used)
            .unwrap();
        d.set_item("lr_ts_strand_fallback", self.lr_ts_strand_fallback)
            .unwrap();
        d.set_item("lr_fsm_refined", self.lr_fsm_refined).unwrap();
        d.set_item("lr_te_filtered", self.lr_te_filtered).unwrap();
        d.set_item("lr_missing_as_count", self.lr_missing_as_count)
            .unwrap();
        d.set_item("lr_missing_de_count", self.lr_missing_de_count)
            .unwrap();
        d.set_item("lr_primary_no_feature", self.lr_primary_no_feature)
            .unwrap();
        d.set_item("lr_unparsed", self.lr_unparsed).unwrap();
        d.set_item("lr_name_collisions", self.lr_name_collisions)
            .unwrap();
        d.set_item("lr_unnamed_reads", self.lr_unnamed_reads)
            .unwrap();
        d.set_item(
            "lr_unique_unannotated_loci",
            self.lr_unique_unannotated_loci,
        )
        .unwrap();
        if !self.read_length_samples.is_empty() {
            let mut sorted = self.read_length_samples.clone();
            sorted.sort_unstable();
            let median = sorted[sorted.len() / 2];
            d.set_item("median_read_length", median).unwrap();
        }
        d.set_item("fragment_span_not_in_exons", 0u64).unwrap();
        d.set_item("has_gene_body_qc", self.has_gene_body_qc)
            .unwrap();
        d.set_item("no_feature_intronic_sense", self.no_feature_intronic_sense)
            .unwrap();
        d.set_item(
            "no_feature_intronic_antisense",
            self.no_feature_intronic_antisense,
        )
        .unwrap();
        d.set_item(
            "no_feature_exonic_antisense",
            self.no_feature_exonic_antisense,
        )
        .unwrap();
        d.set_item("no_feature_intergenic", self.no_feature_intergenic)
            .unwrap();
        d.set_item("gene_assigned_spliced", self.gene_assigned_spliced)
            .unwrap();
        d.set_item("gene_assigned_unspliced", self.gene_assigned_unspliced)
            .unwrap();
        d
    }
}

/// Containment / junction refinement counters for one alignment; merged into the
/// run's stats for primary alignments only.
#[derive(Default)]
struct LadderStats {
    junction_refined: u64,
    junction_novel: u64,
    junction_incompatible: u64,
    exon_refined: u64,
    exon_incompatible: u64,
}

impl LadderStats {
    fn add_to(&self, s: &mut LrBamStats) {
        s.junction_refined += self.junction_refined;
        s.junction_novel += self.junction_novel;
        s.junction_incompatible += self.junction_incompatible;
        s.exon_refined += self.exon_refined;
        s.exon_incompatible += self.exon_incompatible;
    }
}

/// Secondary-filter and classification settings for `flush_read_alignments`.
#[derive(Clone, Copy)]
struct FilterParams {
    lr_score_ratio: f64,
    lr_max_de_diff: Option<f64>,
    lr_max_edit_diff: Option<f64>,
    lr_mapq_floor: u8,
    min_mapq_ref: u8,
    use_alignment_scoring: bool,
    as_temperature: f64,
}

/// One read's worth of weight in the fixed-point multimapper accumulator.
const FP_ONE: u64 = 1 << 32;

/// Per-scan accumulators filled by `flush_read_alignments`. Every one is an integer
/// (counts, or weights in units of 1/FP_ONE), so the totals do not depend on the
/// order reads are flushed in: queryname streaming and the coordinate buffer (which
/// flushes in hash order) give bit-identical results. The fractional per-transcript
/// counts and junction weights are derived from them at the end, in sorted order.
#[derive(Default)]
struct Counts {
    unique_eqc: FxHashMap<Vec<u32>, u32>,
    multi_eqc: FxHashMap<Vec<u32>, u64>,
    /// (interned junction id, NH of the read) -> number of alignments.
    junction_tally: FxHashMap<(u32, u32), u64>,
}

/// Interns `(chrom_id, donor, acceptor)` junction keys as u32 ids, so the coordinate
/// buffer's junction arena holds 4-byte ids instead of 16-byte keys.
#[derive(Default)]
struct JunctionInterner {
    to_id: FxHashMap<(usize, u32, u32), u32>,
    keys: Vec<(usize, u32, u32)>,
}

impl JunctionInterner {
    #[inline]
    fn intern(&mut self, key: (usize, u32, u32)) -> u32 {
        if let Some(&id) = self.to_id.get(&key) {
            return id;
        }
        let id = self.keys.len() as u32;
        self.to_id.insert(key, id);
        self.keys.push(key);
        id
    }
}

/// Offset into the junction arena as stored in `CompactAln` (u32). Fails cleanly
/// rather than wrapping on an enormous coordinate-sorted run.
fn arena_offset(len: usize) -> PyResult<u32> {
    u32::try_from(len).map_err(|_| {
        pyo3::exceptions::PyRuntimeError::new_err(
            "Long-read junction buffer exceeded 2^32 entries. Stream the BAM instead: \
             sort it by read name (`samtools sort -n`) or pass minimap2's raw output.",
        )
    })
}

/// Classify one read's alignments into unique / multimapper EqCs and tally `1/NH` junctions.
fn flush_read_alignments(
    alns: &[CompactAln],
    interner: &EqcInterner,
    junc_arena: &[u32],
    junc_keys: &[(usize, u32, u32)],
    fp: &FilterParams,
    acc: &mut Counts,
    stats: &mut LrBamStats,
) {
    let FilterParams {
        lr_score_ratio,
        lr_max_de_diff,
        lr_max_edit_diff,
        lr_mapq_floor,
        min_mapq_ref,
        use_alignment_scoring,
        as_temperature,
    } = *fp;
    let Counts {
        unique_eqc,
        multi_eqc,
        junction_tally,
    } = acc;
    if alns.is_empty() {
        return;
    }
    stats.lr_reads_buffered += 1;
    if alns.iter().filter(|a| a.is_primary()).count() > 1 {
        // Two reads with the same name (e.g. merged runs that reuse names): they can
        // only be counted together. Reported at the end of the scan.
        stats.lr_name_collisions += 1;
    }

    // 1. Optional divergence (`de:f`), intron-free edit-count, and/or AS score-ratio filtering
    let mut keep_buf: Vec<&CompactAln> = Vec::with_capacity(alns.len());
    if alns.len() == 1 {
        keep_buf.push(&alns[0]);
    } else {
        // Compute AS cutoff only if at least one alignment actually carried an AS tag
        let any_as = alns.iter().any(|a| a.has_as());
        let best_as = alns
            .iter()
            .filter(|a| a.has_as())
            .map(|a| a.score as i64)
            .max()
            .unwrap_or(0);
        let as_cutoff: Option<i64> = if lr_score_ratio > 0.0 && any_as {
            if best_as > 0 {
                Some(best_as - ((1.0 - lr_score_ratio) * best_as as f64).round() as i64)
            } else {
                Some(best_as)
            }
        } else {
            None
        };

        // Compute additive per-base divergence (`de:f`) cutoff if requested
        let de_cutoff: Option<f64> = if let Some(max_diff) = lr_max_de_diff {
            alns.iter()
                .filter(|a| !a.de.is_nan())
                .map(|a| a.de as f64)
                .reduce(f64::min)
                .map(|b| b + max_diff + 1e-9)
        } else {
            None
        };

        // Compute intron-free edit-count cutoff if requested:
        //   E(a) = de_a * L_max + 0.2 * max(0, 0.90 * L_max - gc_len_a)
        // Scaling `de:f` to the read's longest alignment (`L_max`) avoids both:
        //   - raw-AS intron penalties that favor intronless processed pseudogenes,
        //   - tiny <10% end/poly(A) length bonuses on unspliced pseudogenes, and
        //   - 1/L dilution of diagnostic SNPs on long TEs (e.g. 6 kb L1HS).
        // The 90% clip guard penalizes severely truncated partial hits.
        let edit_ctx: Option<(f64, f64)> = if let Some(max_edit_diff) = lr_max_edit_diff {
            let l_max = alns
                .iter()
                .filter(|a| !a.de.is_nan())
                .map(|a| a.gc_len)
                .max();
            if let Some(lm) = l_max {
                let l_max_f = (lm.max(1)) as f64;
                let best_e = alns
                    .iter()
                    .filter(|a| !a.de.is_nan())
                    .map(|a| {
                        let clip_excess = (0.90 * l_max_f - a.gc_len as f64).max(0.0);
                        (a.de as f64) * l_max_f + 0.2 * clip_excess
                    })
                    .reduce(f64::min)
                    .unwrap_or(0.0);
                Some((l_max_f, best_e + max_edit_diff + 1e-9))
            } else {
                None
            }
        } else {
            None
        };

        for a in alns {
            // Alignments without AS cannot be judged by the AS filter: keep them, as
            // the de-based filters keep alignments without de.
            if let Some(cut) = as_cutoff {
                if a.has_as() && (a.score as i64) < cut {
                    continue;
                }
            }
            if let Some(dcut) = de_cutoff {
                if !a.de.is_nan() && (a.de as f64) > dcut {
                    continue;
                }
            }
            if let Some((l_max_f, ecut)) = edit_ctx {
                if !a.de.is_nan() {
                    let clip_excess = (0.90 * l_max_f - a.gc_len as f64).max(0.0);
                    let e = (a.de as f64) * l_max_f + 0.2 * clip_excess;
                    if e > ecut {
                        continue;
                    }
                }
            }
            keep_buf.push(a);
        }
        // Safety: if combined filters dropped every alignment (e.g. the best-AS
        // alignment is not the best-de one), keep one, chosen independently of the
        // order the alignments arrived in: lowest E, then lowest de, then highest AS,
        // then by feature set and junction coordinates (not interned ids, whose values
        // depend on encounter order).
        if keep_buf.is_empty() {
            let e_of = |a: &CompactAln| -> f64 {
                match edit_ctx {
                    Some((l_max_f, _)) if !a.de.is_nan() => {
                        (a.de as f64) * l_max_f + 0.2 * (0.90 * l_max_f - a.gc_len as f64).max(0.0)
                    }
                    _ => f64::INFINITY,
                }
            };
            let de_of = |a: &CompactAln| -> f64 {
                if a.de.is_nan() {
                    f64::INFINITY
                } else {
                    a.de as f64
                }
            };
            let feats_of = |a: &CompactAln| -> &[u32] {
                if a.eqc_id == NO_FEATURE {
                    &[]
                } else {
                    interner.get(a.eqc_id)
                }
            };
            let juncs_of = |a: &CompactAln| -> Vec<(usize, u32, u32)> {
                let js = a.junc_start as usize;
                junc_arena[js..js + a.junc_len as usize]
                    .iter()
                    .map(|&id| junc_keys[id as usize])
                    .collect()
            };
            if let Some(best_aln) = alns.iter().min_by(|a, b| {
                e_of(a)
                    .total_cmp(&e_of(b))
                    .then_with(|| de_of(a).total_cmp(&de_of(b)))
                    .then_with(|| b.score.cmp(&a.score))
                    .then_with(|| feats_of(a).cmp(feats_of(b)))
                    .then_with(|| juncs_of(a).cmp(&juncs_of(b)))
            }) {
                keep_buf.push(best_aln);
            }
        }
        stats.lr_alignments_dropped += (alns.len() - keep_buf.len()) as u64;
    }

    // Every reported alignment took part in the filters above, so "best" means best
    // over all loci, annotated or not. Now set aside the ones without features: they
    // still count toward the read's multiplicity, but carry no candidates or mass.
    let n_surv = keep_buf.len();
    let annotated: Vec<&CompactAln> = keep_buf
        .iter()
        .copied()
        .filter(|a| a.eqc_id != NO_FEATURE)
        .collect();

    // Library-context QC, one code per READ, the unit of `stats.no_feature`. The read
    // is represented by its primary alignment if that survived the filters, else by its
    // best-scoring survivor, drawn from the annotated survivors whenever there are any.
    // So a read whose primary hit nothing but whose annotated secondary survived is a
    // gene read here, as it is in the counts, and the no-feature classes sum to
    // `stats.no_feature` exactly. Counted before the low-MAPQ drop below: that read
    // still landed on a gene.
    let qc_pool: &[&CompactAln] = if annotated.is_empty() {
        &keep_buf
    } else {
        &annotated
    };
    let qc_rep = qc_pool
        .iter()
        .copied()
        .find(|a| a.is_primary())
        .or_else(|| {
            qc_pool.iter().copied().max_by(|a, b| {
                a.score
                    .cmp(&b.score)
                    .then_with(|| b.qc_code().cmp(&a.qc_code()))
            })
        });
    if let Some(a) = qc_rep {
        match a.qc_code() {
            1 => stats.no_feature_intronic_sense += 1,
            2 => stats.no_feature_intronic_antisense += 1,
            3 => stats.no_feature_intergenic += 1,
            4 => stats.no_feature_exonic_antisense += 1,
            QC_GENE_SPLICED => stats.gene_assigned_spliced += 1,
            QC_GENE_UNSPLICED => stats.gene_assigned_unspliced += 1,
            _ => {}
        }
    }

    if annotated.is_empty() {
        stats.no_feature += 1;
        return;
    }

    // NH counts every surviving locus, annotated or not (as STAR's NH does for short
    // reads): it weights the read's junction counts.
    let nh = n_surv as u32;

    // 2. One annotated survivor -> unique. Other survivors are unannotated (an
    //    unannotated paralog, or an alt-haplotype copy of the same locus): they competed
    //    in the filters above and divide the junction counts, but carry no candidates or
    //    mass, so the read's mass and its isoform ambiguity stay with this one locus,
    //    where the unique-read EM and its coverage priors resolve them. (The multimapper
    //    EM shares an EqC out by unique-read evidence alone, which for such reads is
    //    none.) MAPQ only tests uniqueness when nothing else survived: an equally good
    //    alt copy drives the aligner's MAPQ to 0 by construction.
    if annotated.len() == 1 {
        let a = annotated[0];
        if n_surv == 1 && a.mapq < lr_mapq_floor {
            stats.low_mapq_unique += 1;
            return;
        }
        if n_surv > 1 {
            stats.lr_unique_unannotated_loci += 1;
        }
        stats.lr_reads_unique += 1;
        let js = a.junc_start as usize;
        for &jid in &junc_arena[js..js + a.junc_len as usize] {
            *junction_tally.entry((jid, nh)).or_insert(0) += 1;
        }
        let feats = interner.get(a.eqc_id);
        if feats.len() == 1 {
            stats.unique_eqc_size_1 += 1;
        }
        *unique_eqc.entry(feats.to_vec()).or_insert(0) += 1;
        stats.unique_mapped += 1;
        return;
    }

    // 3. Several annotated survivors -> multimapper: the EqC and the read's mass go to
    //    the annotated loci.
    stats.lr_reads_multi += 1;
    stats.multimapped += 1;
    if keep_buf.iter().all(|a| a.mapq < min_mapq_ref) {
        stats.lr_multi_rescued_low_mapq += 1;
    }

    for a in &annotated {
        let js = a.junc_start as usize;
        for &jid in &junc_arena[js..js + a.junc_len as usize] {
            *junction_tally.entry((jid, nh)).or_insert(0) += 1;
        }
    }

    if use_alignment_scoring && annotated.iter().any(|a| a.has_as()) {
        let best = annotated.iter().map(|a| a.score as i64).max().unwrap_or(1);
        let tau = (as_temperature * best.max(1) as f64 / 100.0).max(1e-9);
        let weights: Vec<f64> = annotated
            .iter()
            .map(|a| ((a.score as i64 - best) as f64 / tau).exp())
            .collect();
        let total_w: f64 = weights.iter().sum();
        for (i, a) in annotated.iter().enumerate() {
            let w = ((weights[i] / total_w) * FP_ONE as f64).round() as u64;
            *multi_eqc
                .entry(interner.get(a.eqc_id).to_vec())
                .or_insert(0) += w;
        }
    } else {
        let mut key: Vec<u32> = Vec::new();
        for a in &annotated {
            key.extend_from_slice(interner.get(a.eqc_id));
        }
        key.sort_unstable();
        key.dedup();
        *multi_eqc.entry(key).or_insert(0) += FP_ONE;
    }
}

/// Detect whether the BAM header promises that alignments of the same read are
/// adjacent, enabling O(1)-memory streaming: `SO:queryname`, or `GO:query` on a file
/// that is not sorted (minimap2's raw output carries `SO:unsorted GO:query`).
/// `GO:query` is ignored under `SO:coordinate`: older samtools (1.6) keeps the tag
/// after a coordinate sort, which would otherwise stream a coordinate-sorted file.
/// Streaming also checks the promise as it goes (see `check_group`).
fn is_queryname_grouped(header: &sam::Header) -> bool {
    let Some(hd) = header.header() else {
        return false;
    };
    let so = hd
        .other_fields()
        .get(&header_tag::SORT_ORDER)
        .map(|v| <_ as AsRef<[u8]>>::as_ref(v).to_vec());
    if so.as_deref() == Some(b"queryname".as_slice()) {
        return true;
    }
    let go_query = hd
        .other_fields()
        .get(&header_tag::GROUP_ORDER)
        .map(|v| <_ as AsRef<[u8]>>::as_ref(v) == b"query")
        .unwrap_or(false);
    go_query && matches!(so.as_deref(), None | Some(b"unknown") | Some(b"unsorted"))
}

/// A mapped record that could not be parsed (no reference or position, empty CIGAR, no
/// aligned bases). A skipped primary is remembered so streaming does not mistake its
/// read's remaining secondaries for broken grouping.
fn note_unparsed(
    stats: &mut LrBamStats,
    unparsed_primaries: &mut FxHashSet<(u64, u64)>,
    name: Option<&[u8]>,
    is_secondary: bool,
) {
    stats.lr_unparsed += 1;
    if !is_secondary {
        if let Some(n) = name {
            unparsed_primaries.insert(hash_read_name_128(n));
        }
    }
}

/// In streaming mode, one group of consecutive same-name records must be one read:
/// exactly one primary alignment (a primary skipped as unparseable excepted). Any
/// other count means the file is not grouped by name despite its header, and
/// counting it would silently turn secondaries into extra unique reads.
fn check_group(
    alns: &[CompactAln],
    name: &[u8],
    unparsed_primaries: &FxHashSet<(u64, u64)>,
) -> PyResult<()> {
    let n_primary = alns.iter().filter(|a| a.is_primary()).count();
    if n_primary == 1 || (n_primary == 0 && unparsed_primaries.contains(&hash_read_name_128(name)))
    {
        return Ok(());
    }
    Err(pyo3::exceptions::PyValueError::new_err(format!(
        "The BAM header says alignments are grouped by read name (SO:queryname, or \
         GO:query on an unsorted file), but read '{}' is not: {} primary alignment(s) \
         in one group. Re-sort with `samtools sort -n`, or use a coordinate-sorted BAM \
         (its header must not say SO:queryname).",
        String::from_utf8_lossy(name),
        n_primary
    )))
}

/// Single-pass long-read BAM processor (`--long_read`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    bam_path,
    exon_index,
    junction_unstranded,
    strandedness=0,
    min_mapq=30,
    max_reads=None,
    use_alignment_scoring=false,
    as_temperature=10.0,
    lr_score_ratio=0.0,
    lr_min_mapq=None,
    lr_junc_slop=5,
    lr_term_slop=50,
    lr_indel_merge=20,
    lr_use_ts_strand=true,
    lr_fsm_prefer=false,
    lr_max_de_diff=None,
    lr_max_edit_diff=None,
    lr_te_min_frac=0.0,
    te_feature_mask=None,
))]
pub fn process_bam_long_read(
    py: Python<'_>,
    bam_path: &str,
    exon_index: &ExonIntervalIndex,
    junction_unstranded: HashMap<String, Vec<u32>>,
    strandedness: u8,
    min_mapq: u8,
    max_reads: Option<u64>,
    use_alignment_scoring: bool,
    as_temperature: f64,
    lr_score_ratio: f64,
    lr_min_mapq: Option<u8>,
    lr_junc_slop: u32,
    lr_term_slop: u32,
    lr_indel_merge: u32,
    lr_use_ts_strand: bool,
    lr_fsm_prefer: bool,
    lr_max_de_diff: Option<f64>,
    lr_max_edit_diff: Option<f64>,
    lr_te_min_frac: f64,
    te_feature_mask: Option<PyBuffer<u8>>,
) -> PyResult<Py<PyAny>> {
    // Borrow optional TE mask zero-copy (1 = TE feature, 0 = gene transcript)
    let te_mask_slice: Option<&[u8]> = if let Some(ref buf) = te_feature_mask {
        if buf.dimensions() != 1 || !buf.is_c_contiguous() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "te_feature_mask must be a 1-D C-contiguous uint8 array",
            ));
        }
        let len = buf.item_count();
        if len == 0 {
            None
        } else {
            // SAFETY: 1-D contiguous u8 buffer, GIL held during scan.
            Some(unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, len) })
        }
    } else {
        None
    };

    let file = File::open(bam_path)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("Failed to open BAM: {}", e)))?;
    let mut reader = bam::io::Reader::new(file);
    let header = reader.read_header().map_err(|e| {
        pyo3::exceptions::PyIOError::new_err(format!("Failed to read BAM header: {}", e))
    })?;

    let streaming = is_queryname_grouped(&header);

    // Reference chromosome mapping
    let ref_seqs = header.reference_sequences();
    let chrom_names: Vec<String> = ref_seqs.keys().map(|name| name.to_string()).collect();
    let ref_to_chrom_id: Vec<Option<usize>> = chrom_names
        .iter()
        .map(|name| exon_index.get_chrom_id(name))
        .collect();
    let mut chrom_id_to_name: FxHashMap<usize, &str> = FxHashMap::default();
    for (ref_id, name) in chrom_names.iter().enumerate() {
        if let Some(chrom_id) = ref_to_chrom_id[ref_id] {
            chrom_id_to_name.entry(chrom_id).or_insert(name.as_str());
        }
    }

    // Build strand-aware fuzzy junction index
    let junc_index = LrJunctionIndex::build(junction_unstranded, exon_index);

    let mut acc = Counts::default();

    let mut interner = EqcInterner::new();
    let mut junc_arena: Vec<u32> = Vec::new();
    let mut junc_ids = JunctionInterner::default();
    let mut coord_buffer: FxHashMap<(u64, u64), ReadSlot> = FxHashMap::default();
    let mut cur_name: Vec<u8> = Vec::new();
    let mut cur_alns: Vec<CompactAln> = Vec::new();

    let mut stats = LrBamStats::new(streaming);
    stats.has_gene_body_qc = exon_index.has_gene_bodies();
    let lr_mapq_floor: u8 = lr_min_mapq.unwrap_or(0);
    let lr_max_de_diff_clean: Option<f64> = lr_max_de_diff.filter(|d| *d >= 0.0 && d.is_finite());
    let lr_max_edit_diff_clean: Option<f64> =
        lr_max_edit_diff.filter(|d| *d >= 0.0 && d.is_finite());
    let fp = FilterParams {
        lr_score_ratio,
        lr_max_de_diff: lr_max_de_diff_clean,
        lr_max_edit_diff: lr_max_edit_diff_clean,
        lr_mapq_floor,
        min_mapq_ref: min_mapq,
        use_alignment_scoring,
        as_temperature,
    };
    let mut unparsed_primaries: FxHashSet<(u64, u64)> = FxHashSet::default();

    let logging = py.import("logging")?;
    logging.call_method1(
        "info",
        (format!(
            "Long-read BAM scan ({}): junc_slop=±{}bp, term_slop=±{}bp, indel_merge<={}bp, \
             ts_strand={}, fsm_prefer={}, te_min_frac={:.2}, score_ratio={:.2}, \
             max_de_diff={}, max_edit_diff={}",
            if streaming {
                "queryname-streaming O(1) RAM"
            } else {
                "coordinate-sorted compact buffer"
            },
            lr_junc_slop,
            lr_term_slop,
            lr_indel_merge,
            lr_use_ts_strand && strandedness == 0,
            lr_fsm_prefer,
            lr_te_min_frac,
            lr_score_ratio,
            lr_max_de_diff_clean
                .map(|v| format!("{:.4}", v))
                .unwrap_or_else(|| "off".to_string()),
            lr_max_edit_diff_clean
                .map(|v| format!("{:.1}", v))
                .unwrap_or_else(|| "off".to_string()),
        ),),
    )?;

    let as_tag = Tag::new(b'A', b'S');
    let de_tag = Tag::new(b'd', b'e');
    let ts_tag = Tag::new(b't', b's');
    let xs_tag = Tag::new(b'X', b'S');

    let mut reads_since_check: u64 = 0;
    let mut total_records: u64 = 0;
    let mut next_progress: u64 = 5_000_000;
    let scan_start = Instant::now();

    for result in reader.record_bufs(&header) {
        let record = result
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("BAM read error: {}", e)))?;

        let flags = record.flags();
        if flags.is_unmapped() {
            stats.unmapped += 1;
            continue;
        }
        if flags.is_supplementary() {
            stats.supplementary_skipped += 1;
            continue;
        }

        let is_secondary = flags.is_secondary();
        if !is_secondary {
            stats.total_reads += 1;
            if !stats.read_length_sampling_done {
                let seq_len = record.sequence().len() as u32;
                if seq_len > 0 {
                    stats.read_length_samples.push(seq_len);
                }
                if stats.read_length_samples.len() >= 10_000 {
                    stats.read_length_sampling_done = true;
                }
            }
            if let Some(max) = max_reads {
                if stats.total_reads > max {
                    break;
                }
            }
        }

        total_records += 1;
        reads_since_check += 1;
        if reads_since_check >= 250_000 {
            reads_since_check = 0;
            py.check_signals()?;
            if total_records >= next_progress {
                next_progress += 5_000_000;
                let elapsed = scan_start.elapsed().as_secs_f64();
                let rate = total_records as f64 / elapsed / 1000.0;
                logging.call_method1(
                    "info",
                    (format!(
                        "  LR {:.1}M records ({:.1}M primary), {:.1}s ({:.0}K/s), unique EqC: {}, buffered: {}",
                        total_records as f64 / 1e6,
                        stats.total_reads as f64 / 1e6,
                        elapsed,
                        rate,
                        acc.unique_eqc.len(),
                        if streaming { cur_alns.len() } else { coord_buffer.len() },
                    ),),
                )?;
            }
        }

        let ref_seq_id = match record.reference_sequence_id() {
            Some(id) => id,
            None => {
                note_unparsed(
                    &mut stats,
                    &mut unparsed_primaries,
                    record.name().map(|n| <_ as AsRef<[u8]>>::as_ref(n)),
                    is_secondary,
                );
                continue;
            }
        };
        let ref_start = match record.alignment_start() {
            Some(pos) => pos.get() as i64 - 1,
            None => {
                note_unparsed(
                    &mut stats,
                    &mut unparsed_primaries,
                    record.name().map(|n| <_ as AsRef<[u8]>>::as_ref(n)),
                    is_secondary,
                );
                continue;
            }
        };
        let cigar = record.cigar();
        if CigarTrait::is_empty(&cigar) {
            note_unparsed(
                &mut stats,
                &mut unparsed_primaries,
                record.name().map(|n| <_ as AsRef<[u8]>>::as_ref(n)),
                is_secondary,
            );
            continue;
        }

        let (aligned_blocks, splice_junctions, _read_aligned_bp, read_gc_len) =
            parse_cigar_merged(&cigar, ref_start, lr_indel_merge);
        if aligned_blocks.is_empty() {
            note_unparsed(
                &mut stats,
                &mut unparsed_primaries,
                record.name().map(|n| <_ as AsRef<[u8]>>::as_ref(n)),
                is_secondary,
            );
            continue;
        }
        if !is_secondary && !splice_junctions.is_empty() {
            stats.spliced_reads += 1;
        }

        let data = record.data();
        // Alignment tags, read for every alignment, annotated or not: the secondary
        // filters compare each alignment with the read's best over all loci.
        let mapq = record.mapping_quality().map(|q| q.get()).unwrap_or(255);
        let as_opt: Option<i32> = data.get(&as_tag).and_then(|v| match v {
            Value::Int8(n) => Some(*n as i32),
            Value::Int16(n) => Some(*n as i32),
            Value::Int32(n) => Some(*n),
            Value::UInt8(n) => Some(*n as i32),
            Value::UInt16(n) => Some(*n as i32),
            Value::UInt32(n) => Some((*n).min(i32::MAX as u32) as i32),
            _ => None,
        });
        let (has_as, score) = match as_opt {
            Some(s) => (true, s),
            None => {
                stats.lr_missing_as_count += 1;
                (false, 0)
            }
        };

        let de: f32 = match data.get(&de_tag) {
            Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 => *f,
            _ => {
                stats.lr_missing_de_count += 1;
                f32::NAN
            }
        };

        // Candidate features, or NO_FEATURE when the alignment hits no annotation. Such
        // alignments are still buffered (see NO_FEATURE). Containment statistics are
        // per primary alignment, so they share units with the per-read counts.
        let mut ladder = LadderStats::default();
        // QC code for every record, secondaries included: which alignment represents
        // the read is only known once its alignments are filtered (see QC_SHIFT).
        let mut qc_code: u8 = 0;
        let (eqc_id, rec_juncs): (u32, Vec<(usize, u32, u32)>) = 'feat: {
            let Some(chrom_id) = ref_to_chrom_id.get(ref_seq_id).and_then(|id| *id) else {
                if stats.has_gene_body_qc {
                    qc_code = 3;
                }
                break 'feat (NO_FEATURE, Vec::new());
            };

            // Determine transcript strand: explicit strandedness, or ts:A / XS:A when unstranded
            let is_reverse = flags.is_reverse_complemented();
            let mut tx_strand = infer_se_strand(is_reverse, strandedness);
            let mut used_ts_hint = false;
            if tx_strand == 0 && lr_use_ts_strand {
                let hint = extract_splice_strand(data, is_reverse, &ts_tag, &xs_tag);
                if hint != 0 {
                    tx_strand = hint;
                    used_ts_hint = true;
                    stats.lr_ts_strand_used += 1;
                }
            }

            // 1. Exon overlap (with unstranded fallback if ts hint yielded nothing)
            let mut exon_overlap_txs =
                exon_index.query_blocks(chrom_id, &aligned_blocks, tx_strand);
            if exon_overlap_txs.is_empty() && used_ts_hint {
                exon_overlap_txs = exon_index.query_blocks(chrom_id, &aligned_blocks, 0);
                if !exon_overlap_txs.is_empty() {
                    tx_strand = 0;
                    stats.lr_ts_strand_fallback += 1;
                }
            }
            // Strand for the QC classes: an unstranded run has no read strand, so a ts:A
            // hint must not split its intronic reads into sense and antisense (the QC
            // reports antisense meters only for stranded runs).
            let qc_strand = if strandedness == 0 { 0 } else { tx_strand };
            if exon_overlap_txs.is_empty() {
                if stats.has_gene_body_qc {
                    qc_code = exon_index.classify_no_feature(chrom_id, &aligned_blocks, qc_strand);
                }
                break 'feat (NO_FEATURE, Vec::new());
            }

            // 2. Asymmetric exon containment over overlapping candidates
            let mut contained_txs: FxHashSet<u32> = FxHashSet::default();
            for &tx in &exon_overlap_txs {
                if exon_index.is_contained_lr(tx, &aligned_blocks, lr_junc_slop, lr_term_slop) {
                    contained_txs.insert(tx);
                }
            }
            let has_containment = !contained_txs.is_empty();

            // 3. Fuzzy splice-junction compatibility
            let mut junction_compatible_txs: Option<FxHashSet<u32>> = None;
            let mut snapped_juncs: Vec<(u32, u32)> = Vec::new();
            let mut rec_juncs: Vec<(usize, u32, u32)> = Vec::new();
            let mut n_unmatched_juncs: usize = 0;

            if !splice_junctions.is_empty() {
                let mut junc_sets: Vec<&[u32]> = Vec::with_capacity(splice_junctions.len());
                for &(donor, acceptor) in &splice_junctions {
                    if let Some((matched_pair, tx_slice, was_snapped)) =
                        junc_index.lookup(chrom_id, tx_strand, donor, acceptor, lr_junc_slop)
                    {
                        junc_sets.push(tx_slice);
                        snapped_juncs.push(matched_pair);
                        let jkey = (chrom_id, matched_pair.0, matched_pair.1);
                        if !rec_juncs.contains(&jkey) {
                            rec_juncs.push(jkey);
                        }
                        if was_snapped {
                            stats.lr_junc_snapped += 1;
                        }
                    } else {
                        n_unmatched_juncs += 1;
                    }
                }
                if !junc_sets.is_empty() {
                    // Start with smallest slice for fast sorted-slice intersection
                    let min_i = junc_sets
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.len())
                        .map(|(i, _)| i)
                        .unwrap();
                    let mut inter: FxHashSet<u32> = junc_sets[min_i].iter().copied().collect();
                    for (i, s) in junc_sets.iter().enumerate() {
                        if i == min_i {
                            continue;
                        }
                        inter.retain(|tx| s.binary_search(tx).is_ok());
                        if inter.is_empty() {
                            break;
                        }
                    }
                    junction_compatible_txs = Some(inter);
                } else {
                    ladder.junction_novel += 1;
                }
            }

            // 4. Triple intersection + fallback ladder
            let mut features: FxHashSet<u32>;
            if let Some(ref junc_txs) = junction_compatible_txs {
                if has_containment {
                    let triple: FxHashSet<u32> = contained_txs
                        .iter()
                        .filter(|tx| junc_txs.contains(tx) && exon_overlap_txs.contains(tx))
                        .copied()
                        .collect();
                    if !triple.is_empty() {
                        if triple.len() < exon_overlap_txs.len() {
                            let junc_only_len = exon_overlap_txs
                                .iter()
                                .filter(|tx| junc_txs.contains(tx))
                                .count();
                            if junc_only_len < exon_overlap_txs.len() {
                                ladder.junction_refined += 1;
                            }
                            if triple.len() < junc_only_len {
                                ladder.exon_refined += 1;
                            }
                        }
                        features = triple;
                    } else {
                        let junc_refined: FxHashSet<u32> =
                            exon_overlap_txs.intersection(junc_txs).copied().collect();
                        if !junc_refined.is_empty() {
                            if junc_refined.len() < exon_overlap_txs.len() {
                                ladder.junction_refined += 1;
                            }
                            ladder.exon_incompatible += 1;
                            features = junc_refined;
                        } else {
                            let cont_refined: FxHashSet<u32> = exon_overlap_txs
                                .intersection(&contained_txs)
                                .copied()
                                .collect();
                            if !cont_refined.is_empty() {
                                ladder.junction_incompatible += 1;
                                if cont_refined.len() < exon_overlap_txs.len() {
                                    ladder.exon_refined += 1;
                                }
                                features = cont_refined;
                            } else {
                                ladder.junction_incompatible += 1;
                                ladder.exon_incompatible += 1;
                                features = exon_overlap_txs;
                            }
                        }
                    }
                } else {
                    let junc_refined: FxHashSet<u32> =
                        exon_overlap_txs.intersection(junc_txs).copied().collect();
                    if !junc_refined.is_empty() {
                        if junc_refined.len() < exon_overlap_txs.len() {
                            ladder.junction_refined += 1;
                        }
                        features = junc_refined;
                    } else {
                        ladder.junction_incompatible += 1;
                        features = exon_overlap_txs;
                    }
                }
            } else if has_containment {
                let cont_refined: FxHashSet<u32> = exon_overlap_txs
                    .intersection(&contained_txs)
                    .copied()
                    .collect();
                if !cont_refined.is_empty() {
                    if cont_refined.len() < exon_overlap_txs.len() {
                        ladder.exon_refined += 1;
                    }
                    features = cont_refined;
                } else {
                    ladder.exon_incompatible += 1;
                    features = exon_overlap_txs;
                }
            } else {
                features = exon_overlap_txs;
            }

            // 5. Optional Full-Splice-Match (FSM) preference when all junctions matched
            if lr_fsm_prefer
                && features.len() > 1
                && n_unmatched_juncs == 0
                && !snapped_juncs.is_empty()
            {
                let fsm: FxHashSet<u32> = features
                    .iter()
                    .copied()
                    .filter(|&tx| exon_index.matches_intron_chain(tx, &snapped_juncs))
                    .collect();
                if !fsm.is_empty() && fsm.len() < features.len() {
                    features = fsm;
                    stats.lr_fsm_refined += 1;
                }
            }

            // 6. Optional read-in-TE overlap fraction guard (stops long intronic/UTR reads
            //    from spraying mass across passenger short TEs covering <lr_te_min_frac of the read)
            if lr_te_min_frac > 0.0 {
                if let Some(te_mask) = te_mask_slice {
                    // Same units as overlap_bp_tx: bases of the merged blocks (which
                    // include merged small deletions), not M/=/X bases only.
                    let block_bp: u32 = aligned_blocks.iter().map(|&(s, e)| e - s + 1).sum();
                    let min_bp = (lr_te_min_frac * block_bp.max(1) as f64).ceil() as u32;
                    let before_len = features.len();
                    features.retain(|&tx| {
                        let is_te = te_mask.get(tx as usize).copied().unwrap_or(0) != 0;
                        if !is_te {
                            return true;
                        }
                        exon_index.overlap_bp_tx(tx, &aligned_blocks) >= min_bp
                    });
                    if features.len() < before_len {
                        stats.lr_te_filtered += 1;
                    }
                    if features.is_empty() {
                        if stats.has_gene_body_qc {
                            qc_code = exon_index.classify_no_feature(
                                chrom_id,
                                &aligned_blocks,
                                qc_strand,
                            );
                        }
                        break 'feat (NO_FEATURE, Vec::new());
                    }
                }
            }

            let has_gene = match te_mask_slice {
                Some(mask) => features
                    .iter()
                    .any(|&tx| mask.get(tx as usize).copied().unwrap_or(0) == 0),
                None => true,
            };
            qc_code = if !has_gene {
                QC_TE_ONLY
            } else if !splice_junctions.is_empty() {
                QC_GENE_SPLICED
            } else {
                QC_GENE_UNSPLICED
            };

            let mut feats_vec: Vec<u32> = features.into_iter().collect();
            feats_vec.sort_unstable();
            (interner.intern(feats_vec), rec_juncs)
        };
        if !is_secondary {
            ladder.add_to(&mut stats);
        }
        if eqc_id == NO_FEATURE {
            if is_secondary {
                stats.lr_secondary_no_feature += 1;
            } else {
                stats.lr_primary_no_feature += 1;
            }
        }
        let aln_flags = (if has_as { F_HAS_AS } else { 0 })
            | (if is_secondary { 0 } else { F_PRIMARY })
            | (qc_code << QC_SHIFT);

        let name_opt = record.name();
        let name_bytes: &[u8] = match &name_opt {
            Some(n) => <_ as AsRef<[u8]>>::as_ref(n),
            None => b"",
        };

        if name_bytes.is_empty() {
            // Unnamed record (QNAME '*'): nothing ties it to other records, so it is
            // counted as a read on its own instead of merging with other unnamed ones.
            stats.lr_unnamed_reads += 1;
            let mark = junc_arena.len();
            let junc_start = arena_offset(mark)?;
            let junc_len = rec_juncs.len().min(u16::MAX as usize) as u16;
            junc_arena.extend(
                rec_juncs[..junc_len as usize]
                    .iter()
                    .map(|&k| junc_ids.intern(k)),
            );
            let aln = CompactAln {
                eqc_id,
                score,
                junc_start,
                gc_len: read_gc_len,
                de,
                junc_len,
                mapq,
                flags: aln_flags | F_PRIMARY,
            };
            flush_read_alignments(
                std::slice::from_ref(&aln),
                &interner,
                &junc_arena,
                &junc_ids.keys,
                &fp,
                &mut acc,
                &mut stats,
            );
            junc_arena.truncate(mark);
            continue;
        }

        if streaming {
            if !cur_alns.is_empty() && name_bytes != cur_name.as_slice() {
                check_group(&cur_alns, &cur_name, &unparsed_primaries)?;
                flush_read_alignments(
                    &cur_alns,
                    &interner,
                    &junc_arena,
                    &junc_ids.keys,
                    &fp,
                    &mut acc,
                    &mut stats,
                );
                cur_alns.clear();
                junc_arena.clear();
            }
            if cur_alns.is_empty() {
                cur_name.clear();
                cur_name.extend_from_slice(name_bytes);
            }
            let junc_start = arena_offset(junc_arena.len())?;
            let junc_len = rec_juncs.len().min(u16::MAX as usize) as u16;
            junc_arena.extend(
                rec_juncs[..junc_len as usize]
                    .iter()
                    .map(|&k| junc_ids.intern(k)),
            );
            cur_alns.push(CompactAln {
                eqc_id,
                score,
                junc_start,
                gc_len: read_gc_len,
                de,
                junc_len,
                mapq,
                flags: aln_flags,
            });
        } else {
            let junc_start = arena_offset(junc_arena.len())?;
            let junc_len = rec_juncs.len().min(u16::MAX as usize) as u16;
            junc_arena.extend(
                rec_juncs[..junc_len as usize]
                    .iter()
                    .map(|&k| junc_ids.intern(k)),
            );
            let aln = CompactAln {
                eqc_id,
                score,
                junc_start,
                gc_len: read_gc_len,
                de,
                junc_len,
                mapq,
                flags: aln_flags,
            };
            let key = hash_read_name_128(name_bytes);
            coord_buffer
                .entry(key)
                .and_modify(|slot| slot.push(aln))
                .or_insert(ReadSlot::One(aln));
        }
    }

    // Flush remaining buffered alignments
    if streaming {
        if !cur_alns.is_empty() {
            check_group(&cur_alns, &cur_name, &unparsed_primaries)?;
            flush_read_alignments(
                &cur_alns,
                &interner,
                &junc_arena,
                &junc_ids.keys,
                &fp,
                &mut acc,
                &mut stats,
            );
        }
    } else {
        for (_key, slot) in &coord_buffer {
            flush_read_alignments(
                slot.as_slice(),
                &interner,
                &junc_arena,
                &junc_ids.keys,
                &fp,
                &mut acc,
                &mut stats,
            );
        }
        drop(coord_buffer);
    }
    drop(junc_arena);
    drop(interner);

    if stats.lr_name_collisions > 0 {
        logging.call_method1(
            "warning",
            (format!(
                "{} read names carried more than one primary alignment (e.g. merged runs \
                 that reuse read names); each such name was counted as one read.",
                stats.lr_name_collisions
            ),),
        )?;
    }

    // Emit explicit warnings if requested score/divergence filters had no tags to read (e.g. pbmm2)
    if lr_score_ratio > 0.0 && stats.lr_missing_as_count > 0 && stats.lr_reads_buffered > 0 {
        logging.call_method1(
            "warning",
            (format!(
                "--lr_score_ratio {} requested, but {} alignments lacked an AS tag \
                 (common with pbmm2); those alignments could not be score-filtered.",
                lr_score_ratio, stats.lr_missing_as_count
            ),),
        )?;
    }
    if (lr_max_de_diff_clean.is_some() || lr_max_edit_diff_clean.is_some())
        && stats.lr_missing_de_count > 0
        && stats.lr_reads_buffered > 0
    {
        logging.call_method1(
            "info",
            (format!(
                "Divergence/edit secondary filtering (--lr_max_edit_diff/--lr_max_de_diff) \
                 skipped for {} alignments lacking a minimap2 de:f tag (common with pbmm2).",
                stats.lr_missing_de_count
            ),),
        )?;
    }

    // ---- Derive fractional outputs from the integer accumulators, in sorted order ----
    // Sorting fixes the floating-point summation order, so the result does not depend
    // on the order reads were flushed in (see `Counts`).
    let mut unique_sorted: Vec<(&Vec<u32>, u32)> =
        acc.unique_eqc.iter().map(|(k, &v)| (k, v)).collect();
    unique_sorted.sort_unstable();
    let mut unique_counts: FxHashMap<u32, f64> = FxHashMap::default();
    for &(feats, n) in &unique_sorted {
        let frac = n as f64 / feats.len() as f64;
        for &f in feats {
            *unique_counts.entry(f).or_insert(0.0) += frac;
        }
    }
    let mut multi_sorted: Vec<(&Vec<u32>, f64)> = acc
        .multi_eqc
        .iter()
        .map(|(k, &w)| (k, w as f64 / FP_ONE as f64))
        .collect();
    multi_sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut multi_counts: FxHashMap<u32, f64> = FxHashMap::default();
    for &(feats, w) in &multi_sorted {
        let frac = w / feats.len() as f64;
        for &f in feats {
            *multi_counts.entry(f).or_insert(0.0) += frac;
        }
    }
    let mut junc_sorted: Vec<((usize, u32, u32), u32, u64)> = acc
        .junction_tally
        .iter()
        .map(|(&(jid, nh), &n)| (junc_ids.keys[jid as usize], nh, n))
        .collect();
    junc_sorted.sort_unstable();
    let mut junction_counts: Vec<((usize, u32, u32), f64)> = Vec::new();
    for &(key, nh, n) in &junc_sorted {
        let w = n as f64 / nh as f64;
        match junction_counts.last_mut() {
            Some((k, total)) if *k == key => *total += w,
            _ => junction_counts.push((key, w)),
        }
    }

    // ---- Convert to Python (exact same payload schema as process_bam) ----
    let result = PyDict::new(py);

    let py_unique_eqc = PyDict::new(py);
    for &(key, count) in &unique_sorted {
        let py_key = PyTuple::new(py, key.iter().copied())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))?;
        py_unique_eqc.set_item(py_key, count)?;
    }
    result.set_item("unique_eqc", py_unique_eqc)?;

    let py_unique_counts = PyDict::new(py);
    for (&feat, &count) in &unique_counts {
        py_unique_counts.set_item(feat, count)?;
    }
    result.set_item("unique_counts", py_unique_counts)?;

    let py_multi_eqc = PyDict::new(py);
    for &(key, w) in &multi_sorted {
        let py_key = PyTuple::new(py, key.iter().copied())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))?;
        py_multi_eqc.set_item(py_key, w)?;
    }
    result.set_item("multi_eqc", py_multi_eqc)?;

    let py_multi_counts = PyDict::new(py);
    for (&feat, &count) in &multi_counts {
        py_multi_counts.set_item(feat, count)?;
    }
    result.set_item("multi_counts", py_multi_counts)?;

    let py_junc_counts = PyDict::new(py);
    for &((chrom_id, donor, acceptor), count) in &junction_counts {
        if let Some(chrom) = chrom_id_to_name.get(&chrom_id) {
            py_junc_counts.set_item(format!("{}:{}-{}", chrom, donor, acceptor), count)?;
        }
    }
    result.set_item("junction_counts", py_junc_counts)?;

    let stats_dict = stats.to_pydict(py);
    stats_dict.set_item("unique_eqc_count", acc.unique_eqc.len())?;
    stats_dict.set_item("multi_eqc_count", acc.multi_eqc.len())?;
    stats_dict.set_item(
        "total_unique_reads_in_eqc",
        acc.unique_eqc.values().sum::<u32>(),
    )?;
    stats_dict.set_item(
        "total_multi_reads_in_eqc",
        (acc.multi_eqc.values().map(|&w| w as u128).sum::<u128>() as f64 / FP_ONE as f64).round()
            as u64,
    )?;
    result.set_item("stats", stats_dict)?;

    Ok(result.into())
}
