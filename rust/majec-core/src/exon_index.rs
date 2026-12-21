//! Binned exon interval index for fast genomic overlap queries.
//!
//! Mirrors the Python ExonIntervalIndex but uses Rust HashMaps for speed.
//! Constructed from Python annotation data via `from_annotation()`.

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

const BIN_SIZE: u32 = 1000;

/// An exon interval: (start, end, transcript_int).
/// Coordinates are 1-based inclusive (GTF convention).
type ExonInterval = (u32, u32, u32);

/// Key for chromosome + strand lookup.
/// Strand is encoded as: b'+' = 43, b'-' = 45, 0 = unstranded.
/// chrom_id is an internal numeric ID assigned during index construction.
type ChromStrandKey = (usize, u8);

/// Fast genomic interval lookup using a binned index.
///
/// For each chromosome+strand, genomic space is divided into 1kb bins.
/// Each bin stores the exon intervals that overlap it.
/// Chromosomes are mapped to internal numeric IDs to avoid string allocations
/// during per-read queries.
#[pyclass]
pub struct ExonIntervalIndex {
    /// (chrom_id, strand_byte) -> bin_idx -> Vec<(start, end, tx_int)>
    bins: FxHashMap<ChromStrandKey, FxHashMap<u32, Vec<ExonInterval>>>,
    /// chromosome name -> internal numeric ID
    chrom_to_id: FxHashMap<String, usize>,
    n_exons: usize,
    /// tx_int -> exons in genomic order as (start, end, cum_offset), where
    /// cum_offset is the spliced (cDNA) coordinate of the exon's first base.
    ///
    /// The binned index above answers *membership* ("which transcripts touch
    /// this span"). It cannot answer *distance* ("how far apart are two
    /// genomic points once introns are removed"), which is what a fragment
    /// length is. Offsets accumulate in genomic order regardless of strand:
    /// a distance is symmetric, so 5'->3' direction is irrelevant here.
    tx_exons: FxHashMap<u32, Vec<ExonInterval>>,
    /// tx_int -> strand byte (b'+', b'-', or 0). Used by long-read fuzzy
    /// junction snapping so strand-specific snapping never crosses sense/antisense.
    tx_strand: FxHashMap<u32, u8>,
    /// Merged, disjoint, sorted gene-body spans per `(chrom_id, strand_byte)`.
    /// Queried ONLY on `no_feature` alignments to classify non-TE intronic
    /// (sense vs antisense) vs intergenic reads for sample-level pre-mRNA / gDNA QC.
    gene_bodies: FxHashMap<ChromStrandKey, Vec<(u32, u32)>>,
    /// Merged, disjoint, sorted GENE exon spans per `(chrom_id, strand_byte)` (TE
    /// features excluded via the TE mask). Lets `classify_no_feature` separate reads
    /// antisense to an exon (strand leak / antisense transcription) from reads
    /// antisense inside an intron, which is the part gDNA can explain.
    gene_exons: FxHashMap<ChromStrandKey, Vec<(u32, u32)>>,
}

/// Sort and merge 1-based inclusive intervals in place (abutting spans merge).
fn merge_spans_in_place(intervals: &mut Vec<(u32, u32)>) {
    intervals.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(intervals.len());
    for &(s, e) in intervals.iter() {
        if let Some(last) = merged.last_mut() {
            if s <= last.1.saturating_add(1) {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        merged.push((s, e));
    }
    *intervals = merged;
}

#[pymethods]
impl ExonIntervalIndex {
    /// Build from annotation data passed in from Python.
    ///
    /// Args:
    ///     transcript_exons: list of (transcript_int, [(chrom, start, end, strand), ...])
    ///         where strand is "+" or "-"
    #[new]
    fn new() -> Self {
        ExonIntervalIndex {
            bins: FxHashMap::default(),
            chrom_to_id: FxHashMap::default(),
            n_exons: 0,
            tx_exons: FxHashMap::default(),
            tx_strand: FxHashMap::default(),
            gene_bodies: FxHashMap::default(),
            gene_exons: FxHashMap::default(),
        }
    }

    /// Add exons from Python annotation data.
    ///
    /// transcript_exons: list of (tx_int, chrom, start, end, strand_str) tuples
    fn add_exons(&mut self, exon_records: Vec<(u32, String, u32, u32, String)>) {
        for (tx_int, chrom, start, end, strand_str) in exon_records {
            let strand_byte = strand_str.as_bytes().first().copied().unwrap_or(0);
            self.add_exon(&chrom, start, end, strand_byte, tx_int);
        }
    }

    /// Finalize the index by sorting intervals within each bin, and build the
    /// per-transcript cumulative-offset exon vectors used for spliced distance.
    fn finalize(&mut self) {
        for bin_map in self.bins.values_mut() {
            for intervals in bin_map.values_mut() {
                intervals.sort_unstable();
            }
        }
        // Exons arrive in arbitrary order and an annotation may repeat one, so
        // sort and dedup before accumulating offsets — a duplicated exon would
        // otherwise inflate every downstream cDNA coordinate in that transcript.
        for exons in self.tx_exons.values_mut() {
            exons.sort_unstable_by_key(|&(start, end, _)| (start, end));
            exons.dedup_by_key(|&mut (start, end, _)| (start, end));
            let mut cum: u32 = 0;
            for e in exons.iter_mut() {
                e.2 = cum;
                cum += e.1 - e.0 + 1;
            }
        }
    }

    /// Number of exon intervals in the index.
    #[getter]
    fn n_exons(&self) -> usize {
        self.n_exons
    }

    /// Populate merged gene-body intervals `(chrom, start, end, strand)` used to
    /// classify `no_feature` alignments into intronic sense / exonic antisense /
    /// intronic antisense / intergenic (TE-free pre-mRNA & gDNA QC).
    ///
    /// Gene exon spans are taken from this index's own bins; features flagged 1 in
    /// `te_feature_mask` (indexed by transcript int) are left out, so a read antisense
    /// to an intronic TE still counts as intronic antisense. Without a mask every
    /// indexed feature counts as a gene exon.
    #[pyo3(signature = (gene_records, te_feature_mask=None))]
    fn set_gene_bodies(
        &mut self,
        gene_records: Vec<(String, u32, u32, String)>,
        te_feature_mask: Option<PyBuffer<u8>>,
    ) -> PyResult<()> {
        let mask_slice: Option<&[u8]> = match te_feature_mask {
            Some(ref buf) => {
                if buf.dimensions() != 1 || !buf.is_c_contiguous() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "te_feature_mask must be a 1-D C-contiguous uint8 array",
                    ));
                }
                let len = buf.item_count();
                if len == 0 {
                    None
                } else {
                    // SAFETY: 1-D C-contiguous u8 buffer, held alive by `buf` for this call.
                    Some(unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, len) })
                }
            }
            None => None,
        };

        self.gene_bodies.clear();
        for (chrom, start, end, strand_str) in gene_records {
            if end < start {
                continue;
            }
            let chrom_id = self.get_or_assign_chrom_id(&chrom);
            let strand_byte = strand_str.as_bytes().first().copied().unwrap_or(0);
            self.gene_bodies
                .entry((chrom_id, strand_byte))
                .or_default()
                .push((start, end));
        }
        for intervals in self.gene_bodies.values_mut() {
            merge_spans_in_place(intervals);
        }

        // An exon spanning several 1 kb bins appears once per bin; merging dedups it.
        self.gene_exons.clear();
        for (key, bin_map) in self.bins.iter() {
            let dst = self.gene_exons.entry(*key).or_default();
            for intervals in bin_map.values() {
                for &(s, e, tx) in intervals.iter() {
                    let is_te = mask_slice
                        .map(|m| m.get(tx as usize).copied().unwrap_or(0) != 0)
                        .unwrap_or(false);
                    if !is_te {
                        dst.push((s, e));
                    }
                }
            }
        }
        for intervals in self.gene_exons.values_mut() {
            merge_spans_in_place(intervals);
        }
        Ok(())
    }

    /// True if gene-body spans have been loaded for `no_feature` QC classification.
    #[getter]
    pub fn has_gene_bodies(&self) -> bool {
        !self.gene_bodies.is_empty()
    }

    /// Build the index from Python annotation data in one call.
    ///
    /// Args:
    ///     exon_records: list of (tx_int, chrom, start, end, strand) tuples
    ///
    /// Returns:
    ///     A finalized ExonIntervalIndex ready for querying.
    #[staticmethod]
    fn from_annotation(exon_records: Vec<(u32, String, u32, u32, String)>) -> Self {
        let mut index = ExonIntervalIndex::new();
        index.add_exons(exon_records);
        index.finalize();
        index
    }
}

impl ExonIntervalIndex {
    /// Get or assign a numeric ID for a chromosome name.
    fn get_or_assign_chrom_id(&mut self, chrom: &str) -> usize {
        let next_id = self.chrom_to_id.len();
        *self.chrom_to_id.entry(chrom.to_string()).or_insert(next_id)
    }

    /// Look up the internal chrom_id for a chromosome name.
    /// Returns None if the chromosome was never added to the index.
    pub fn get_chrom_id(&self, chrom: &str) -> Option<usize> {
        self.chrom_to_id.get(chrom).copied()
    }

    fn add_exon(&mut self, chrom: &str, start: u32, end: u32, strand: u8, tx_int: u32) {
        let chrom_id = self.get_or_assign_chrom_id(chrom);
        let key = (chrom_id, strand);
        let start_bin = start / BIN_SIZE;
        let end_bin = end / BIN_SIZE;
        let bin_map = self.bins.entry(key).or_default();
        for b in start_bin..=end_bin {
            bin_map.entry(b).or_default().push((start, end, tx_int));
        }
        // Once per exon (not once per bin) — offsets are filled in finalize().
        self.tx_exons
            .entry(tx_int)
            .or_default()
            .push((start, end, 0));
        self.tx_strand.entry(tx_int).or_insert(strand);
        self.n_exons += 1;
    }

    /// Spliced (cDNA) distance between two genomic points on one transcript.
    ///
    /// Returns the inclusive base count from `g_start` to `g_end` with introns
    /// removed, or `None` if either endpoint falls outside this transcript's
    /// exons — which is the correct answer for a pair whose implied fragment
    /// is not producible from this transcript, and the reason the estimate is
    /// immune to the intron contamination that inflates TLEN on a genome BAM.
    ///
    /// Requires `finalize()` to have run.
    pub fn spliced_distance(&self, tx_int: u32, g_start: u32, g_end: u32) -> Option<u32> {
        if g_end < g_start {
            return None;
        }
        let exons = self.tx_exons.get(&tx_int)?;
        let cdna_of = |pos: u32| -> Option<u32> {
            // Rightmost exon whose start is <= pos; exons are disjoint and sorted.
            let i = exons.partition_point(|&(start, _, _)| start <= pos);
            if i == 0 {
                return None;
            }
            let (start, end, cum) = exons[i - 1];
            if pos <= end {
                Some(cum + (pos - start))
            } else {
                None // falls in an intron (or past the last exon)
            }
        };
        Some(cdna_of(g_end)? - cdna_of(g_start)? + 1)
    }

    /// Find all transcript_ints with exons overlapping [start, end] on the given strand.
    /// If strand == 0, queries both '+' and '-'.
    pub fn query_interval(
        &self,
        chrom_id: usize,
        start: u32,
        end: u32,
        strand: u8,
    ) -> FxHashSet<u32> {
        let mut result = FxHashSet::default();
        let strands: &[u8] = if strand == 0 {
            &[b'+', b'-']
        } else {
            &[strand]
        };

        for &s in strands {
            let key = (chrom_id, s);
            if let Some(bin_map) = self.bins.get(&key) {
                let start_bin = start / BIN_SIZE;
                let end_bin = end / BIN_SIZE;
                for b in start_bin..=end_bin {
                    if let Some(intervals) = bin_map.get(&b) {
                        for &(ex_start, ex_end, tx_int) in intervals {
                            if start <= ex_end && end >= ex_start {
                                result.insert(tx_int);
                            }
                        }
                    }
                }
            }
        }
        result
    }

    /// Query multiple aligned blocks, returning transcripts overlapping ANY block.
    pub fn query_blocks(
        &self,
        chrom_id: usize,
        blocks: &[(u32, u32)],
        strand: u8,
    ) -> FxHashSet<u32> {
        let mut result = FxHashSet::default();
        let strands: &[u8] = if strand == 0 {
            &[b'+', b'-']
        } else {
            &[strand]
        };
        for &(start, end) in blocks {
            for &s in strands {
                let key = (chrom_id, s);
                if let Some(bin_map) = self.bins.get(&key) {
                    let start_bin = start / BIN_SIZE;
                    let end_bin = end / BIN_SIZE;
                    for b in start_bin..=end_bin {
                        if let Some(intervals) = bin_map.get(&b) {
                            for &(ex_start, ex_end, tx_int) in intervals {
                                if start <= ex_end && end >= ex_start {
                                    result.insert(tx_int);
                                }
                            }
                        }
                    }
                }
            }
        }
        result
    }

    /// Exon containment query: returns transcripts where EVERY aligned block
    /// is fully contained by at least one exon of that transcript.
    ///
    /// "Contained" means `ex_start <= block_start && block_end <= ex_end`.
    ///
    /// For multi-block (spliced) reads, a transcript must pass containment
    /// for each block independently (different exons can contain different blocks).
    pub fn query_blocks_contained(
        &self,
        chrom_id: usize,
        blocks: &[(u32, u32)],
        strand: u8,
    ) -> FxHashSet<u32> {
        let strands: &[u8] = if strand == 0 {
            &[b'+', b'-']
        } else {
            &[strand]
        };

        // For each block, find transcripts with a containing exon
        let mut per_block_sets: Vec<FxHashSet<u32>> = Vec::with_capacity(blocks.len());

        for &(start, end) in blocks {
            let mut contained_txs = FxHashSet::default();
            for &s in strands {
                let key = (chrom_id, s);
                if let Some(bin_map) = self.bins.get(&key) {
                    let start_bin = start / BIN_SIZE;
                    let end_bin = end / BIN_SIZE;
                    for b in start_bin..=end_bin {
                        if let Some(intervals) = bin_map.get(&b) {
                            for &(ex_start, ex_end, tx_int) in intervals {
                                if ex_start <= start && end <= ex_end {
                                    contained_txs.insert(tx_int);
                                }
                            }
                        }
                    }
                }
            }
            per_block_sets.push(contained_txs);
        }

        // Intersect across all blocks: transcript must pass containment for every block
        if per_block_sets.is_empty() {
            return FxHashSet::default();
        }

        // Start with smallest set for efficiency
        let min_idx = per_block_sets
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.len())
            .map(|(i, _)| i)
            .unwrap();
        let mut result = per_block_sets.swap_remove(min_idx);
        for other in &per_block_sets {
            result.retain(|tx| other.contains(tx));
        }
        result
    }

    // -----------------------------------------------------------------------
    // Long-read helper queries (never called on the short-read hot path)
    // -----------------------------------------------------------------------

    /// Strand byte of a transcript (b'+', b'-', or 0 if unknown).
    #[inline]
    pub fn get_tx_strand(&self, tx_int: u32) -> u8 {
        self.tx_strand.get(&tx_int).copied().unwrap_or(0)
    }

    /// Asymmetric exon containment check for a single candidate transcript on long reads.
    ///
    /// Every merged aligned block in `blocks` (sorted ascending) must fall inside an
    /// exon of `tx_int`, allowing `internal_slop` bp at internal splice boundaries
    /// (to tolerate ONT/PacBio alignment jitter near splice sites) and `terminal_slop` bp
    /// ONLY at the transcript's outer 5'/3' ends (first block against first exon's left
    /// boundary, last block against last exon's right boundary). Each block must still
    /// actually overlap its containing exon so a separate upstream/downstream exon
    /// cannot be falsely absorbed by `terminal_slop`.
    ///
    /// Two-pointer scan over `tx_exons[tx_int]`: O(n_blocks + n_exons), zero allocations.
    pub fn is_contained_lr(
        &self,
        tx_int: u32,
        blocks: &[(u32, u32)],
        internal_slop: u32,
        terminal_slop: u32,
    ) -> bool {
        let exons = match self.tx_exons.get(&tx_int) {
            Some(v) if !v.is_empty() => v,
            _ => return false,
        };
        let n_b = blocks.len();
        let n_e = exons.len();
        if n_b == 0 {
            return false;
        }
        let max_slop = internal_slop.max(terminal_slop);
        let mut ei = 0usize;

        for (bi, &(bs, be)) in blocks.iter().enumerate() {
            let is_first = bi == 0;
            let is_last = bi + 1 == n_b;
            while ei < n_e && exons[ei].1.saturating_add(max_slop) < bs {
                ei += 1;
            }
            let mut ok = false;
            let mut j = ei;
            while j < n_e && exons[j].0 <= be.saturating_add(max_slop) {
                let (es, ee, _) = exons[j];
                // Must genuinely overlap the exon (or sit within internal_slop for tiny edge blocks)
                if be.saturating_add(internal_slop) >= es && bs <= ee.saturating_add(internal_slop)
                {
                    let left_slop = if is_first && j == 0 {
                        terminal_slop
                    } else {
                        internal_slop
                    };
                    let right_slop = if is_last && j + 1 == n_e {
                        terminal_slop
                    } else {
                        internal_slop
                    };
                    if es.saturating_sub(left_slop) <= bs && be <= ee.saturating_add(right_slop) {
                        ok = true;
                        ei = j;
                        break;
                    }
                }
                j += 1;
            }
            if !ok {
                return false;
            }
        }
        true
    }

    /// Exact aligned-base overlap between sorted disjoint read blocks and a
    /// transcript's sorted exons. Two-pointer O(n_blocks + n_exons), zero allocations.
    pub fn overlap_bp_tx(&self, tx_int: u32, blocks: &[(u32, u32)]) -> u32 {
        let exons = match self.tx_exons.get(&tx_int) {
            Some(v) if !v.is_empty() => v,
            _ => return 0,
        };
        let mut bi = 0usize;
        let mut ei = 0usize;
        let mut total: u32 = 0;
        while bi < blocks.len() && ei < exons.len() {
            let (bs, be) = blocks[bi];
            let (es, ee, _) = exons[ei];
            let lo = bs.max(es);
            let hi = be.min(ee);
            if hi >= lo {
                total = total.saturating_add(hi - lo + 1);
            }
            if be < ee {
                bi += 1;
            } else {
                ei += 1;
            }
        }
        total
    }

    /// True iff `tx_int`'s exact intron chain matches `junctions` (Full Splice Match).
    pub fn matches_intron_chain(&self, tx_int: u32, junctions: &[(u32, u32)]) -> bool {
        let exons = match self.tx_exons.get(&tx_int) {
            Some(v) => v,
            None => return false,
        };
        if exons.len() != junctions.len() + 1 {
            return false;
        }
        for (i, &(d, a)) in junctions.iter().enumerate() {
            if exons[i].1 != d || exons[i + 1].0 != a {
                return false;
            }
        }
        true
    }

    /// Classify a `no_feature` alignment by its aligned blocks against merged gene bodies.
    ///
    /// Blocks, not the outer span: a spliced read's N gap can step over an exon or a
    /// whole gene it never touches, and the outer span would count that as overlap.
    ///
    /// Returns:
    ///   0 = gene bodies not loaded (skip)
    ///   1 = intronic sense (or intronic unstranded when `tx_strand == 0`)
    ///   2 = intronic antisense (stranded, opposite-strand gene body, no opposite-strand exon)
    ///   3 = intergenic (no gene body overlap on either strand; also a record with no
    ///       reference-consuming blocks, so the classes still partition no_feature)
    ///   4 = exonic antisense (stranded, overlaps an opposite-strand gene exon)
    ///
    /// Same-strand gene body wins over opposite-strand overlap (a sense intronic read
    /// that also touches an antisense exon is counted as intronic sense).
    #[inline]
    pub fn classify_no_feature(&self, chrom_id: usize, blocks: &[(u32, u32)], tx_strand: u8) -> u8 {
        if self.gene_bodies.is_empty() {
            return 0;
        }
        #[inline]
        fn overlaps_merged(intervals: &[(u32, u32)], start: u32, end: u32) -> bool {
            let i = intervals.partition_point(|&(s, _)| s <= end);
            i > 0 && intervals[i - 1].1 >= start
        }
        let any_block = |intervals: Option<&Vec<(u32, u32)>>| -> bool {
            match intervals {
                Some(iv) => blocks
                    .iter()
                    .any(|&(s, e)| e >= s && overlaps_merged(iv, s, e)),
                None => false,
            }
        };
        if tx_strand == 0 {
            if any_block(self.gene_bodies.get(&(chrom_id, b'+')))
                || any_block(self.gene_bodies.get(&(chrom_id, b'-')))
            {
                return 1;
            }
            return 3;
        }
        if any_block(self.gene_bodies.get(&(chrom_id, tx_strand))) {
            return 1;
        }
        let opp = if tx_strand == b'+' { b'-' } else { b'+' };
        if any_block(self.gene_bodies.get(&(chrom_id, opp))) {
            if any_block(self.gene_exons.get(&(chrom_id, opp))) {
                return 4;
            }
            return 2;
        }
        3
    }
}
