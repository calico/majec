"""Empirical per-sample coverage-profile junction completeness and subset penalties (MAJEC v0.3).

Data model
----------
Static annotation junction structures (transcript_junction_order, transcript_info,
junction_map, junction_competitors, subset_relationships) are packed once in main()
into contiguous CSR arrays (build_junction_csr) so forked workers share them zero-copy
via CoW, and every sample's junction counts are represented as a single flat 1-D array
j_counts: float64[n_junc].

Execution backends
------------------
When the compiled majec_core extension exposes JUNCTION_PRIORS_RULE == "profile_sep_v3",
the three kernels (fit_coverage_profile, calculate_completeness_profile,
calculate_subset_penalties_profile) run zero-copy in Rust. Otherwise they run in the
NumPy implementation below, which is the reference: the Rust kernels perform the same
floating-point operations in the same order and give bit-identical results. Keep it
that way when changing either side. In particular this module sums with np.sum
(pairwise), interpolates with _interp_fu (np.interp's formula, written out), and
raises to non-integer powers with scalar Python floats (C pow, as Rust's powf; NumPy's
vectorized power may use a different implementation on some CPUs).
"""

from collections import defaultdict
import logging
import numpy as np

try:
    import majec_core as _majec_core
except ImportError:
    _majec_core = None

JUNCTION_PRIORS_RULE = "profile_sep_v3"

U_EDGES = np.linspace(0.0, 1.0, 11, dtype=np.float64)
U_CENTERS = 0.5 * (U_EDGES[:-1] + U_EDGES[1:])
D_EDGES = np.array([0.0, 150.0, 300.0, 500.0, 1e12], dtype=np.float64)

DEFAULT_PROFILE_G_MIN = 0.01
DEFAULT_PROFILE_G_SUB_MIN = 0.15
DEFAULT_PROFILE_MIN_NJ = 2
DEFAULT_PROFILE_N_CAL_MIN = 20
DEFAULT_PROFILE_N_ITER = 15


def rust_junction_priors_available() -> bool:
    """Return True if the installed majec_core exposes the v0.3 CSR prior kernels."""
    return (
        _majec_core is not None
        and getattr(_majec_core, "JUNCTION_PRIORS_RULE", None) == JUNCTION_PRIORS_RULE
    )


def build_junction_csr(
    transcript_junction_order,
    transcript_info,
    junction_map,
    junction_int_to_string,
    splice_competitor_map=None,
    subset_relationships=None,
    n_total=None,
):
    """Pack static annotation junction structures into compact CoW-friendly CSR arrays.

    Compatible with all existing preprocessed annotation pickles (no annotation rebuild).
    """
    if not transcript_junction_order or not junction_int_to_string:
        return None

    jmap = (
        junction_map["junction_map"]
        if isinstance(junction_map, dict) and "junction_map" in junction_map
        else (junction_map or {})
    )
    scomp = splice_competitor_map or {}
    sub_rels = subset_relationships or {}
    tinfo = transcript_info or {}

    if isinstance(junction_int_to_string, dict):
        n_junc = (
            (max(junction_int_to_string.keys()) + 1) if junction_int_to_string else 0
        )
        j_str_seq = [junction_int_to_string.get(i, "") for i in range(n_junc)]
    else:
        n_junc = len(junction_int_to_string)
        j_str_seq = junction_int_to_string

    if n_total is None:
        max_tid = max(
            (max(transcript_junction_order.keys(), default=-1)),
            (max(tinfo.keys(), default=-1) if tinfo else -1),
        )
        n_total = max_tid + 1

    # Parse genomic (donor, acceptor) coordinates for every junction once.
    j_donor = [0] * n_junc
    j_acceptor = [0] * n_junc
    for jid, s in enumerate(j_str_seq):
        if not s:
            continue
        sep = s.find(":")
        if sep >= 0:
            dash = s.find("-", sep + 1)
            if dash > sep + 1:
                end = s.find(":", dash + 1)
                j_donor[jid] = int(s[sep + 1 : dash])
                j_acceptor[jid] = int(s[dash + 1 : end] if end >= 0 else s[dash + 1 :])

    # Count isoforms per gene for single-isoform calibration eligibility.
    gene_counts = defaultdict(int)
    for info in tinfo.values():
        gene_counts[info.get("gene_id", "")] += 1

    # 1. Transcript -> Junctions CSR + exact 5'->3' mature-mRNA geometry.
    spliced_tids = sorted(
        tid
        for tid, jlist in transcript_junction_order.items()
        if jlist and 0 <= tid < n_total
    )
    n_spliced = len(spliced_tids)
    tx_ids = np.array(spliced_tids, dtype=np.int32)
    tid_to_spliced = np.full(n_total, -1, dtype=np.int32)
    if n_spliced > 0:
        tid_to_spliced[tx_ids] = np.arange(n_spliced, dtype=np.int32)

    tx_j_ptr = np.zeros(n_spliced + 1, dtype=np.int32)
    tx_j_idx_list = []
    tx_j_u_list = []
    tx_j_d5_list = []
    tx_j_d3_list = []
    tx_has_geom = np.zeros(n_spliced, dtype=np.uint8)
    cal_positions = []

    nnz_tj = 0
    for pos, tid in enumerate(spliced_tids):
        jlist = transcript_junction_order[tid]
        n_j = len(jlist)
        nnz_tj += n_j
        tx_j_ptr[pos + 1] = nnz_tj
        tx_j_idx_list.extend(jlist)

        info = tinfo.get(tid)
        if not info:
            tx_j_u_list.extend((0.0,) * n_j)
            tx_j_d5_list.extend((1e9,) * n_j)
            tx_j_d3_list.extend((1e9,) * n_j)
            continue
        tx_start = info.get("start")
        tx_end = info.get("end")
        if tx_start is None or tx_end is None or tx_end <= tx_start:
            tx_j_u_list.extend((0.0,) * n_j)
            tx_j_d5_list.extend((1e9,) * n_j)
            tx_j_d3_list.extend((1e9,) * n_j)
            continue

        strand = info.get("strand", "+")
        if strand not in ("+", "-"):
            # Unstranded ('.'): 5'/3' is unknown, so no profile geometry (flat g) and no
            # calibration use. Explicit here; it used to happen only because '.' fell into
            # the '-' branch and produced negative exon lengths.
            tx_j_u_list.extend((0.0,) * n_j)
            tx_j_d5_list.extend((1e9,) * n_j)
            tx_j_d3_list.extend((1e9,) * n_j)
            continue
        if strand == "+":
            ex_lens = [j_donor[jlist[0]] - tx_start + 1]
            for k in range(1, n_j):
                ex_lens.append(j_donor[jlist[k]] - j_acceptor[jlist[k - 1]] + 1)
            ex_lens.append(tx_end - j_acceptor[jlist[-1]] + 1)
        else:
            ex_lens = [tx_end - j_acceptor[jlist[0]] + 1]
            for k in range(1, n_j):
                ex_lens.append(j_donor[jlist[k - 1]] - j_acceptor[jlist[k]] + 1)
            ex_lens.append(j_donor[jlist[-1]] - tx_start + 1)

        bad_ex = False
        L_int = 0
        for x in ex_lens:
            if x <= 0:
                bad_ex = True
                break
            L_int += x
        if bad_ex:
            tx_j_u_list.extend((0.0,) * n_j)
            tx_j_d5_list.extend((1e9,) * n_j)
            tx_j_d3_list.extend((1e9,) * n_j)
            continue

        L = float(L_int)
        cum = 0.0
        for k in range(n_j):
            cum += ex_lens[k]
            tx_j_d5_list.append(cum)
            tx_j_d3_list.append(L - cum)
            tx_j_u_list.append(cum / L)
        tx_has_geom[pos] = 1

        if n_j >= 3:
            n_iso = gene_counts[info.get("gene_id", "")]
            if n_iso == 1 or all(
                jmap.get(j, {}).get("n_transcripts", 2) == 1 for j in jlist
            ):
                cal_positions.append(pos)

    tx_j_idx = np.array(tx_j_idx_list, dtype=np.int32)
    tx_j_u = np.array(tx_j_u_list, dtype=np.float64)
    tx_j_d5 = np.array(tx_j_d5_list, dtype=np.float64)
    tx_j_d3 = np.array(tx_j_d3_list, dtype=np.float64)
    tx_j_u_bin = np.clip(
        np.searchsorted(U_EDGES, tx_j_u, side="right") - 1, 0, 9
    ).astype(np.uint8)
    tx_j_d5_bin = np.clip(
        np.searchsorted(D_EDGES, tx_j_d5, side="right") - 1, 0, 3
    ).astype(np.uint8)
    tx_j_d3_bin = np.clip(
        np.searchsorted(D_EDGES, tx_j_d3, side="right") - 1, 0, 3
    ).astype(np.uint8)
    cal_tx_pos = np.array(cal_positions, dtype=np.int32)

    # 2. Junction -> Transcripts CSR.
    j_tx_ptr = np.zeros(n_junc + 1, dtype=np.int32)
    j_n_tx = np.zeros(n_junc, dtype=np.int32)
    j_tx_idx_list = []
    nnz_jt = 0
    for jid in range(n_junc):
        ji = jmap.get(jid)
        if ji:
            tlist = ji.get("transcripts", ())
            j_n_tx[jid] = int(ji.get("n_transcripts", len(tlist)))
            if tlist:
                nnz_jt += len(tlist)
                j_tx_idx_list.extend(tlist)
        j_tx_ptr[jid + 1] = nnz_jt
    j_tx_idx = np.array(j_tx_idx_list, dtype=np.int32)

    # 3. Junction -> Competitors CSR.
    j_comp_ptr = np.zeros(n_junc + 1, dtype=np.int32)
    j_has_comp = np.zeros(n_junc, dtype=np.uint8)
    j_comp_idx_list = []
    nnz_jc = 0
    for jid in range(n_junc):
        comps = scomp.get(jid)
        if comps is not None:
            j_has_comp[jid] = 1
            if comps:
                nnz_jc += len(comps)
                j_comp_idx_list.extend(comps)
        j_comp_ptr[jid + 1] = nnz_jc
    j_comp_idx = np.array(j_comp_idx_list, dtype=np.int32)

    # 4. Subset relationships CSR.
    sub_tx_id_list = []
    sub_j_ptr_list = [0]
    sub_j_idx_list = []
    nnz_sj = 0
    for sid, det in sub_rels.items():
        sid_int = int(sid)
        if 0 <= sid_int < n_total:
            sh_j = det.get("shared_junctions", ())
            sub_tx_id_list.append(sid_int)
            if sh_j:
                nnz_sj += len(sh_j)
                sub_j_idx_list.extend(sh_j)
            sub_j_ptr_list.append(nnz_sj)
    sub_tx_id = np.array(sub_tx_id_list, dtype=np.int32)
    sub_j_ptr = np.array(sub_j_ptr_list, dtype=np.int32)
    sub_j_idx = np.array(sub_j_idx_list, dtype=np.int32)

    return {
        "n_total": int(n_total),
        "n_junc": int(n_junc),
        "n_spliced": int(n_spliced),
        "tx_ids": np.ascontiguousarray(tx_ids, dtype=np.int32),
        "tid_to_spliced": np.ascontiguousarray(tid_to_spliced, dtype=np.int32),
        "tx_j_ptr": np.ascontiguousarray(tx_j_ptr, dtype=np.int32),
        "tx_j_idx": np.ascontiguousarray(tx_j_idx, dtype=np.int32),
        "tx_has_geom": np.ascontiguousarray(tx_has_geom, dtype=np.uint8),
        "tx_j_u": np.ascontiguousarray(tx_j_u, dtype=np.float64),
        "tx_j_u_bin": np.ascontiguousarray(tx_j_u_bin, dtype=np.uint8),
        "tx_j_d5_bin": np.ascontiguousarray(tx_j_d5_bin, dtype=np.uint8),
        "tx_j_d3_bin": np.ascontiguousarray(tx_j_d3_bin, dtype=np.uint8),
        "cal_tx_pos": np.ascontiguousarray(cal_tx_pos, dtype=np.int32),
        "j_tx_ptr": np.ascontiguousarray(j_tx_ptr, dtype=np.int32),
        "j_tx_idx": np.ascontiguousarray(j_tx_idx, dtype=np.int32),
        "j_n_tx": np.ascontiguousarray(j_n_tx, dtype=np.int32),
        "j_comp_ptr": np.ascontiguousarray(j_comp_ptr, dtype=np.int32),
        "j_comp_idx": np.ascontiguousarray(j_comp_idx, dtype=np.int32),
        "j_has_comp": np.ascontiguousarray(j_has_comp, dtype=np.uint8),
        "sub_tx_id": np.ascontiguousarray(sub_tx_id, dtype=np.int32),
        "sub_j_ptr": np.ascontiguousarray(sub_j_ptr, dtype=np.int32),
        "sub_j_idx": np.ascontiguousarray(sub_j_idx, dtype=np.int32),
    }


def extract_junction_counts_array(junction_metrics, n_junc: int) -> np.ndarray:
    """Extract a flat 1-D float64[n_junc] array of observed junction counts."""
    j_counts = np.zeros(n_junc, dtype=np.float64)
    if not junction_metrics or n_junc <= 0:
        return j_counts
    for m in junction_metrics.values():
        if not m:
            continue
        obs = m.get("observed_junctions")
        if not obs:
            continue
        for jid, cnt in obs.items():
            if 0 <= jid < n_junc and cnt > j_counts[jid]:
                j_counts[jid] = float(cnt)
    return j_counts


# ---------------------------------------------------------------------------
# Pure-Python / NumPy CSR reference implementation (fallback + parity oracle)
# ---------------------------------------------------------------------------


def _fit_coverage_profile_py(
    j_counts: np.ndarray,
    jcsr: dict,
    n_iter: int = DEFAULT_PROFILE_N_ITER,
    n_cal_min: int = DEFAULT_PROFILE_N_CAL_MIN,
):
    tx_j_ptr = jcsr["tx_j_ptr"]
    tx_j_idx = jcsr["tx_j_idx"]
    tx_j_u_bin = jcsr["tx_j_u_bin"]
    tx_j_d5_bin = jcsr["tx_j_d5_bin"]
    tx_j_d3_bin = jcsr["tx_j_d3_bin"]
    cal_tx_pos = jcsr["cal_tx_pos"]

    tx_c, tx_ub, tx_d5b, tx_d3b = [], [], [], []
    for pos in cal_tx_pos:
        s0 = int(tx_j_ptr[pos])
        s1 = int(tx_j_ptr[pos + 1])
        c = j_counts[tx_j_idx[s0:s1]]
        if not np.any(c > 0):
            continue
        if float(np.percentile(c, 75)) < 10.0:
            continue
        tx_c.append(c)
        tx_ub.append(tx_j_u_bin[s0:s1])
        tx_d5b.append(tx_j_d5_bin[s0:s1])
        tx_d3b.append(tx_j_d3_bin[s0:s1])

    n_cal = len(tx_c)
    f_u = np.ones(10, dtype=np.float64)
    h5 = np.ones(4, dtype=np.float64)
    h3 = np.ones(4, dtype=np.float64)
    if n_cal < n_cal_min:
        return {"f_u": f_u, "h5": h5, "h3": h3, "n_cal": n_cal, "used_fallback": True}

    for _ in range(n_iter):
        alphas = np.empty(n_cal, dtype=np.float64)
        for i in range(n_cal):
            g = f_u[tx_ub[i]] * h5[tx_d5b[i]] * h3[tx_d3b[i]]
            den = float(g.sum())
            alphas[i] = (float(tx_c[i].sum()) / den) if den > 0.0 else 0.0

        by_u = [[] for _ in range(10)]
        for i in range(n_cal):
            a = alphas[i]
            if a <= 0.0:
                continue
            ratios = tx_c[i] / (a * h5[tx_d5b[i]] * h3[tx_d3b[i]])
            for r, bi in zip(ratios.tolist(), tx_ub[i].tolist()):
                by_u[bi].append(r)
        new_fu = np.ones(10, dtype=np.float64)
        for bi in range(10):
            if len(by_u[bi]) >= 5:
                new_fu[bi] = float(np.median(by_u[bi]))
        scale = float(np.mean(new_fu[3:7]))
        if scale > 0.0:
            new_fu /= scale
        f_u = np.clip(new_fu, 0.01, 5.0)

        by_d5 = [[] for _ in range(4)]
        for i in range(n_cal):
            a = alphas[i]
            if a <= 0.0:
                continue
            ratios = tx_c[i] / (a * f_u[tx_ub[i]] * h3[tx_d3b[i]])
            for r, bi in zip(ratios.tolist(), tx_d5b[i].tolist()):
                by_d5[bi].append(r)
        ref5 = float(np.median(by_d5[3])) if len(by_d5[3]) >= 10 else 1.0
        if ref5 <= 0.0:
            ref5 = 1.0
        for bi in range(3):
            if len(by_d5[bi]) >= 10:
                h5[bi] = float(np.clip(np.median(by_d5[bi]) / ref5, 0.05, 1.5))
        h5[3] = 1.0

        by_d3 = [[] for _ in range(4)]
        for i in range(n_cal):
            a = alphas[i]
            if a <= 0.0:
                continue
            ratios = tx_c[i] / (a * f_u[tx_ub[i]] * h5[tx_d5b[i]])
            for r, bi in zip(ratios.tolist(), tx_d3b[i].tolist()):
                by_d3[bi].append(r)
        ref3 = float(np.median(by_d3[3])) if len(by_d3[3]) >= 10 else 1.0
        if ref3 <= 0.0:
            ref3 = 1.0
        for bi in range(3):
            if len(by_d3[bi]) >= 10:
                h3[bi] = float(np.clip(np.median(by_d3[bi]) / ref3, 0.05, 1.5))
        h3[3] = 1.0

    return {"f_u": f_u, "h5": h5, "h3": h3, "n_cal": n_cal, "used_fallback": False}


def _interp_fu(u: np.ndarray, f_u) -> np.ndarray:
    """np.interp(u, U_CENTERS, f_u), written out so every operation is a separate,
    correctly rounded ufunc (a compiled np.interp may fuse the multiply-add) and the
    Rust kernels can repeat it exactly."""
    xp = U_CENTERS
    fp = np.asarray(f_u, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    j = np.clip(np.searchsorted(xp, u, side="right") - 1, 0, len(xp) - 2)
    x0 = xp[j]
    f0 = fp[j]
    slope = (fp[j + 1] - f0) / (xp[j + 1] - x0)
    out = slope * (u - x0) + f0
    out = np.where(u == x0, f0, out)
    out = np.where(u <= xp[0], fp[0], out)
    out = np.where(u >= xp[-1], fp[-1], out)
    return out


def eval_profile_weights_csr(
    jcsr: dict,
    prof: dict,
    g_min: float = DEFAULT_PROFILE_G_MIN,
    cap_upper: bool = False,
    cap_d: bool = True,
    min_nj_profile: int = DEFAULT_PROFILE_MIN_NJ,
) -> np.ndarray:
    """Vectorized evaluation of expected relative junction coverage g on all CSR edges."""
    nnz = len(jcsr["tx_j_idx"])
    if nnz == 0:
        return np.empty(0, dtype=np.float64)

    fu = _interp_fu(jcsr["tx_j_u"], prof["f_u"])
    h5 = np.minimum(prof["h5"], 1.0) if cap_d else prof["h5"]
    h3 = np.minimum(prof["h3"], 1.0) if cap_d else prof["h3"]
    g = fu * h5[jcsr["tx_j_d5_bin"]] * h3[jcsr["tx_j_d3_bin"]]
    if cap_upper:
        np.minimum(g, 1.0, out=g)
    np.maximum(g, g_min, out=g)

    # Reset transcripts with missing geometry or n_exp < min_nj_profile to flat 1.0
    lens = np.diff(jcsr["tx_j_ptr"])
    flat_tx = (jcsr["tx_has_geom"] == 0) | (lens < min_nj_profile)
    if np.any(flat_tx):
        flat_edge = np.repeat(flat_tx, lens)
        g[flat_edge] = 1.0
    return g


def _precompute_comp_median_py(j_counts: np.ndarray, jcsr: dict) -> np.ndarray:
    n_junc = jcsr["n_junc"]
    j_comp_ptr = jcsr["j_comp_ptr"]
    j_comp_idx = jcsr["j_comp_idx"]
    j_has_comp = jcsr["j_has_comp"]
    comp_med = np.full(n_junc, -1.0, dtype=np.float64)
    for jid in np.flatnonzero(j_has_comp):
        c0 = int(j_comp_ptr[jid])
        c1 = int(j_comp_ptr[jid + 1])
        if c0 == c1:
            continue
        vals = j_counts[j_comp_idx[c0:c1]]
        nz = vals[vals > 0.0]
        if len(nz) > 0:
            comp_med[jid] = float(np.median(nz))
    return comp_med


def _z_to_exp_scalar(z: float) -> float:
    if z >= -1.5:
        return 0.2
    if z <= -6.0:
        return 1.0
    t = (-z - 1.5) / 4.5
    return min(1.0, 0.2 + 0.8 * (t**1.5))


def _combine_z(zs) -> float:
    weights_default = (0.6, 0.3, 0.1)
    wn = min(3, len(zs))
    wzs = zs[:wn]
    # Plain left-to-right accumulation, as in the Rust kernel. Not builtin sum(): since
    # Python 3.12 it sums floats with compensation (0.6 + 0.3 + 0.1 gives 1.0 instead of
    # 0.9999999999999999), so the result would depend on the Python version.
    wsum = 0.0
    dot = 0.0
    for i in range(wn):
        wsum += weights_default[i]
        dot += weights_default[i] * wzs[i]
    wz = dot / wsum
    bad = sum(1 for z in wzs if z < -2.0)
    if bad <= 1:
        return min(wzs[0], wz)
    return min(wzs[0], wz * (1.0 + (bad - 1) * 0.15))


def _calc_completeness_profile_py(
    j_counts: np.ndarray,
    jcsr: dict,
    prof: dict,
    min_penalty: float = 0.0001,
    overdispersion: float = 0.05,
    pseudocount: float = 0.1,
    g_min: float = DEFAULT_PROFILE_G_MIN,
    cap_upper: bool = False,
    cap_d: bool = True,
    min_nj_profile: int = DEFAULT_PROFILE_MIN_NJ,
    track_details: bool = False,
):
    n_spliced = jcsr["n_spliced"]
    tx_ids = jcsr["tx_ids"]
    tx_j_ptr = jcsr["tx_j_ptr"]
    tx_j_idx = jcsr["tx_j_idx"]
    j_has_comp = jcsr["j_has_comp"]

    g_all = eval_profile_weights_csr(
        jcsr,
        prof,
        g_min=g_min,
        cap_upper=cap_upper,
        cap_d=cap_d,
        min_nj_profile=min_nj_profile,
    )
    comp_med = _precompute_comp_median_py(j_counts, jcsr)

    penalties = np.ones(n_spliced, dtype=np.float64)
    z_scores_out = np.zeros(n_spliced, dtype=np.float64)
    stats = {
        "simple_complete": 0,
        "none": 0,
        "single_exon": 0,
        "complex_analyzed": n_spliced,
        "terminal_recovery_used": 0,
        "splice_competition_used": 0,
        "rms_used": 0,
        "pure_median_1pct": 0,
        "complete": 0,
        "partial": 0,
        "mild_penalty": 0,
        "moderate_penalty": 0,
        "severe_penalty": 0,
        "profile_n_cal": int(prof["n_cal"]),
        "profile_used_fallback": bool(prof.get("used_fallback", False)),
    }
    details = {} if track_details else None

    for pos in range(n_spliced):
        s0 = int(tx_j_ptr[pos])
        s1 = int(tx_j_ptr[pos + 1])
        n_exp = s1 - s0
        if n_exp == 0:
            # No annotated junctions: nothing to test. build_junction_csr never emits
            # these; the Rust kernel skips them the same way.
            continue
        jids = tx_j_idx[s0:s1]
        counts = j_counts[jids]
        nz_mask = counts > 0.0
        if not nz_mask.any():
            penalties[pos] = min_penalty
            z_scores_out[pos] = -10.0
            stats["none"] += 1
            stats["severe_penalty"] += 1
            if track_details:
                k_w = min(3, n_exp)
                details[int(tx_ids[pos])] = {
                    "n_expected": n_exp,
                    "n_observed": 0,
                    "worst_positions": list(range(k_w)),
                    "worst_counts": [0.0] * k_w,
                    "n_worst_considered": k_w,
                    "model": "no_junctions",
                    "penalty": min_penalty,
                    "z_score": -10.0,
                }
            continue

        g = g_all[s0:s1]
        good_nz = nz_mask & (g >= 0.25)
        rates = (
            (counts[good_nz] / g[good_nz])
            if good_nz.any()
            else (counts[nz_mask] / g[nz_mask])
        )
        base_cov = float(np.median(rates))
        used_rms = False
        if float(rates.max()) > 50.0 * base_cov:
            base_cov = float(np.sqrt(np.mean(rates**2)))
            used_rms = True
            stats["rms_used"] += 1

        expected = base_cov * g
        has_c = j_has_comp[jids]
        used_comp = False
        n_comp_j = 0
        if has_c.any():
            cm_vec = comp_med[jids]
            is_single = n_exp == 1
            for i in range(n_exp):
                if has_c[i]:
                    n_comp_j += 1
                    cm = float(cm_vec[i])
                    if cm > 0.0:
                        if is_single:
                            expected[i] = cm
                            used_comp = True
                        elif cm > expected[i]:
                            expected[i] = cm
                            used_comp = True
        if used_comp:
            stats["splice_competition_used"] += 1

        eff_od = np.where(has_c > 0, overdispersion * 0.5, overdispersion)
        exp_sd = np.sqrt(expected + eff_od * (expected**2)) + 1e-6
        all_z = (counts - expected) / exp_sd

        # Scalar pow (C pow, as Rust's powf) rather than np.power: see the module docstring.
        ratios = (counts + pseudocount) / (expected + pseudocount)
        per_j_score = np.ones(n_exp, dtype=np.float64)
        for i in np.flatnonzero(counts < expected).tolist():
            per_j_score[i] = float(ratios[i]) ** _z_to_exp_scalar(float(all_z[i]))
        order = np.lexsort((all_z, per_j_score))

        k_w = min(3, n_exp)
        w_idx = order[:k_w]
        w_zs = [float(all_z[idx]) for idx in w_idx]
        comb_z = _combine_z(w_zs)

        i0 = int(w_idx[0])
        wc = float(counts[i0])
        we = float(expected[i0])
        if wc < we:
            ratio = (wc + pseudocount) / (we + pseudocount)
            score = ratio ** _z_to_exp_scalar(comb_z)
        else:
            score = 1.0
        final_p = max(score, min_penalty)
        penalties[pos] = final_p
        z_scores_out[pos] = comb_z

        n_obs = int(nz_mask.sum())
        if n_obs == n_exp and comb_z > -2.0:
            stats["complete"] += 1
        else:
            stats["partial"] += 1

        if comb_z > -2.0:
            stats["mild_penalty"] += 1
        elif comb_z > -4.0:
            stats["moderate_penalty"] += 1
        else:
            stats["severe_penalty"] += 1

        if track_details:
            details[int(tx_ids[pos])] = {
                "n_expected": n_exp,
                "n_observed": n_obs,
                "worst_positions": [int(x) for x in w_idx],
                "worst_counts": [float(counts[x]) for x in w_idx],
                "worst_z_scores": w_zs,
                "worst_expected_values": [float(expected[x]) for x in w_idx],
                "worst_actual_counts": [float(counts[x]) for x in w_idx],
                "n_worst_considered": k_w,
                "median_coverage": base_cov,
                "model": "RMS" if used_rms else "profile_median",
                "terminal_recovery_used": False,
                "used_splice_competition": used_comp,
                "n_junctions_with_competitors": n_comp_j,
                "penalty": final_p,
                "z_score": comb_z,
            }

    return penalties, z_scores_out, stats, details


def _calc_subset_penalties_py(
    modified_counts_arr: np.ndarray,
    j_counts: np.ndarray,
    jcsr: dict,
    prof: dict,
    min_penalty: float = 0.001,
    subset_evidence_threshold: float = 1.25,
    overdispersion: float = 0.1,
    confidence_threshold: float = 2.0,
    expression_scale_factor: float = 20.0,
    g_sub_min: float = DEFAULT_PROFILE_G_SUB_MIN,
    cap_upper: bool = False,
    cap_d: bool = True,
):
    n_total = len(modified_counts_arr)
    n_junc = jcsr["n_junc"]
    sub_tx_id = jcsr["sub_tx_id"]
    sub_j_ptr = jcsr["sub_j_ptr"]
    sub_j_idx = jcsr["sub_j_idx"]
    tid_to_spliced = jcsr["tid_to_spliced"]
    tx_j_ptr = jcsr["tx_j_ptr"]
    tx_j_idx = jcsr["tx_j_idx"]
    j_tx_ptr = jcsr["j_tx_ptr"]
    j_tx_idx = jcsr["j_tx_idx"]

    n_sub = len(sub_tx_id)
    out_pen = np.ones(n_sub, dtype=np.float64)
    out_z = np.full(n_sub, np.nan, dtype=np.float64)
    out_eval = np.zeros(n_sub, dtype=np.uint8)
    if n_sub == 0:
        return out_pen, out_z, out_eval

    # Precompute g_sub on every tx->junction edge (min_nj_profile=2, floor g_sub_min).
    g_sub_edges = eval_profile_weights_csr(
        jcsr, prof, g_min=g_sub_min, cap_upper=cap_upper, cap_d=cap_d, min_nj_profile=2
    )

    # Precompute j_count_over_tot[j] = j_counts[j] / sum_{t in T(j)} mod[t] once, for
    # junctions with counts. Each sum is np.sum of that junction's slice (pairwise),
    # not np.add.reduceat, whose summation order is a NumPy internal.
    j_cot = np.zeros(n_junc, dtype=np.float64)
    if len(j_tx_idx) > 0 and n_total > 0:
        valid_jt = (j_tx_idx >= 0) & (j_tx_idx < n_total)
        edge_expr = np.where(
            valid_jt, modified_counts_arr[np.clip(j_tx_idx, 0, n_total - 1)], 0.0
        )
        for j in np.flatnonzero((j_counts > 0.0) & (np.diff(j_tx_ptr) > 0)).tolist():
            tot = float(np.sum(edge_expr[j_tx_ptr[j] : j_tx_ptr[j + 1]]))
            if tot > 0.0:
                j_cot[j] = float(j_counts[j]) / tot

    j_mark = np.zeros(n_junc, dtype=np.int32)
    tx_mark = np.zeros(n_total, dtype=np.int32)
    stamp = 0

    for si in range(n_sub):
        sub_id = int(sub_tx_id[si])
        if sub_id < 0 or sub_id >= n_total or modified_counts_arr[sub_id] == 0.0:
            continue
        sj0 = int(sub_j_ptr[si])
        sj1 = int(sub_j_ptr[si + 1])
        n_sh = sj1 - sj0
        if n_sh == 0:
            continue

        stamp += 1
        contribs = []
        tx_mark[sub_id] = stamp
        for k in range(sj0, sj1):
            j = int(sub_j_idx[k])
            j_mark[j] = stamp
            jt0 = int(j_tx_ptr[j])
            jt1 = int(j_tx_ptr[j + 1])
            for m in range(jt0, jt1):
                tid = int(j_tx_idx[m])
                if 0 <= tid < n_total and tx_mark[tid] != stamp:
                    tx_mark[tid] = stamp
                    contribs.append(tid)

        if not contribs:
            out_eval[si] = 1
            out_pen[si] = 1.0
            continue

        rates = {}
        shared_g_by_contrib = {}
        for tid in contribs:
            sp = int(tid_to_spliced[tid])
            if sp < 0:
                continue
            tj0 = int(tx_j_ptr[sp])
            tj1 = int(tx_j_ptr[sp + 1])
            target_expr = float(modified_counts_arr[tid])
            num = 0.0
            den = 0.0
            has_indep = False
            sh_g = {}
            for e in range(tj0, tj1):
                j = int(tx_j_idx[e])
                ge = float(g_sub_edges[e])
                if j_mark[j] == stamp:
                    sh_g[j] = ge
                else:
                    has_indep = True
                    den += ge
                    cot = float(j_cot[j])
                    if cot > 0.0:
                        num += cot * target_expr
            if has_indep and den > 0.0:
                rates[tid] = num / den
                shared_g_by_contrib[tid] = sh_g

        if not rates:
            out_eval[si] = 1
            out_pen[si] = 1.0
            continue

        tot_exp = 0.0
        act_tot = 0.0
        for k in range(sj0, sj1):
            j = int(sub_j_idx[k])
            act_tot += float(j_counts[j])
            jt0 = int(j_tx_ptr[j])
            jt1 = int(j_tx_ptr[j + 1])
            for m in range(jt0, jt1):
                tid = int(j_tx_idx[m])
                r = rates.get(tid)
                if r is not None:
                    tot_exp += r * shared_g_by_contrib[tid].get(j, 1.0)

        tot_exp *= subset_evidence_threshold
        excess = act_tot - tot_exp
        if tot_exp <= 0.0:
            z = np.inf if excess > 0.0 else -np.inf
        else:
            mb = tot_exp / float(n_sh)
            eff_od = overdispersion * (1.0 + expression_scale_factor / (mb + 1e-6))
            sd = float(np.sqrt(tot_exp + eff_od * (tot_exp * tot_exp)))
            z = excess / (sd + 1e-6)

        if z < 0.0:
            pf = min_penalty
        elif z < confidence_threshold:
            pf = min_penalty + (1.0 - min_penalty) * (z / confidence_threshold)
        else:
            pf = 1.0

        out_eval[si] = 1
        out_pen[si] = pf
        out_z[si] = z

    return out_pen, out_z, out_eval


# ---------------------------------------------------------------------------
# Public entry points (Rust zero-copy fast path with automatic Python fallback)
# ---------------------------------------------------------------------------


def _arr(a, dtype):
    """Native-endian, C-contiguous copy-if-needed of a 1-D kernel argument."""
    out = np.ascontiguousarray(a, dtype=dtype)
    if out.ndim != 1:
        raise ValueError(f"kernel arguments must be 1-D, got shape {out.shape}")
    return out


def _check_finite(name, a):
    """NaN or infinity would make the two backends disagree (and break the sorts)."""
    if not np.all(np.isfinite(a)):
        raise ValueError(
            f"'{name}' contains NaN or infinite values; values must be finite"
        )


def _check_param(name, x, strict=False):
    x = float(x)
    if not (np.isfinite(x) and (x > 0.0 if strict else x >= 0.0)):
        raise ValueError(
            f"'{name}' is {x}; it must be finite and {'> 0' if strict else '>= 0'}"
        )


def _check_profile(prof):
    for key in ("f_u", "h5", "h3"):
        _check_finite(key, prof[key])


def fit_coverage_profile(
    j_counts: np.ndarray,
    jcsr: dict,
    n_iter: int = DEFAULT_PROFILE_N_ITER,
    n_cal_min: int = DEFAULT_PROFILE_N_CAL_MIN,
    use_rust: bool = True,
) -> dict:
    """Estimate sample's empirical separable junction coverage profile (f_u, h5, h3)."""
    j_counts = _arr(j_counts, np.float64)
    _check_finite("j_counts", j_counts)
    if use_rust and rust_junction_priors_available():
        f_u_b, h5_b, h3_b, n_cal = _majec_core.fit_coverage_profile_rs(
            _arr(jcsr["tx_j_ptr"], np.int32),
            _arr(jcsr["tx_j_idx"], np.int32),
            _arr(jcsr["tx_j_u_bin"], np.uint8),
            _arr(jcsr["tx_j_d5_bin"], np.uint8),
            _arr(jcsr["tx_j_d3_bin"], np.uint8),
            _arr(jcsr["cal_tx_pos"], np.int32),
            j_counts,
            int(n_iter),
            int(n_cal_min),
        )
        return {
            "f_u": np.frombuffer(f_u_b, dtype=np.float64).copy(),
            "h5": np.frombuffer(h5_b, dtype=np.float64).copy(),
            "h3": np.frombuffer(h3_b, dtype=np.float64).copy(),
            "n_cal": int(n_cal),
            "used_fallback": int(n_cal) < int(n_cal_min),
        }
    return _fit_coverage_profile_py(j_counts, jcsr, n_iter=n_iter, n_cal_min=n_cal_min)


def _details_from_kernel(
    jcsr, j_counts, penalties, z_scores, det, min_penalty, positions
):
    """Per-transcript completeness details from the Rust kernel's detail arrays, in the
    exact form _calc_completeness_profile_py builds them (the parity tests compare)."""
    worst_idx = np.frombuffer(det[0], dtype=np.int32)
    worst_z = np.frombuffer(det[1], dtype=np.float64)
    worst_exp = np.frombuffer(det[2], dtype=np.float64)
    base_cov = np.frombuffer(det[3], dtype=np.float64)
    n_obs = np.frombuffer(det[4], dtype=np.int32)
    n_comp_j = np.frombuffer(det[5], dtype=np.int32)
    flags = np.frombuffer(det[6], dtype=np.uint8)
    tx_ids, tx_j_ptr, tx_j_idx = jcsr["tx_ids"], jcsr["tx_j_ptr"], jcsr["tx_j_idx"]
    details = {}
    for pos in positions:
        s0 = int(tx_j_ptr[pos])
        n_exp = int(tx_j_ptr[pos + 1]) - s0
        if n_exp == 0:
            continue
        k_w = min(3, n_exp)
        tid = int(tx_ids[pos])
        if flags[pos] & 4:
            details[tid] = {
                "n_expected": n_exp,
                "n_observed": 0,
                "worst_positions": list(range(k_w)),
                "worst_counts": [0.0] * k_w,
                "n_worst_considered": k_w,
                "model": "no_junctions",
                "penalty": min_penalty,
                "z_score": -10.0,
            }
            continue
        w = worst_idx[3 * pos : 3 * pos + k_w].tolist()
        w_counts = [float(j_counts[tx_j_idx[s0 + x]]) for x in w]
        details[tid] = {
            "n_expected": n_exp,
            "n_observed": int(n_obs[pos]),
            "worst_positions": w,
            "worst_counts": w_counts,
            "worst_z_scores": worst_z[3 * pos : 3 * pos + k_w].tolist(),
            "worst_expected_values": worst_exp[3 * pos : 3 * pos + k_w].tolist(),
            "worst_actual_counts": list(w_counts),
            "n_worst_considered": k_w,
            "median_coverage": float(base_cov[pos]),
            "model": "RMS" if flags[pos] & 1 else "profile_median",
            "terminal_recovery_used": False,
            "used_splice_competition": bool(flags[pos] & 2),
            "n_junctions_with_competitors": int(n_comp_j[pos]),
            "penalty": float(penalties[pos]),
            "z_score": float(z_scores[pos]),
        }
    return details


def _detail_positions(jcsr, detail_tids):
    """CSR positions to build details for: all spliced transcripts, or those in
    detail_tids (transcript ids), in CSR order."""
    if detail_tids is None:
        return range(int(jcsr["n_spliced"]))
    tids = np.asarray(detail_tids, dtype=np.int64)
    t2s = jcsr["tid_to_spliced"]
    tids = tids[(tids >= 0) & (tids < len(t2s))]
    pos = t2s[tids]
    return np.sort(pos[pos >= 0]).tolist()


def calculate_completeness_profile(
    j_counts: np.ndarray,
    jcsr: dict,
    prof: dict,
    min_penalty: float = 0.0001,
    overdispersion: float = 0.05,
    pseudocount: float = 0.1,
    g_min: float = DEFAULT_PROFILE_G_MIN,
    cap_upper: bool = False,
    cap_d: bool = True,
    min_nj_profile: int = DEFAULT_PROFILE_MIN_NJ,
    track_details: bool = False,
    use_rust: bool = True,
    detail_tids=None,
):
    """Compute empirical coverage-profile junction completeness penalties (score-sorted).

    With track_details, also return per-transcript details for the prior-tracking
    reports, for every spliced transcript or only those in detail_tids."""
    j_counts = _arr(j_counts, np.float64)
    _check_finite("j_counts", j_counts)
    _check_profile(prof)
    _check_param("min_penalty", min_penalty)
    _check_param("overdispersion", overdispersion)
    _check_param("pseudocount", pseudocount)
    _check_param("g_min", g_min, strict=True)
    if use_rust and rust_junction_priors_available():
        pen_b, z_b, stats_tuple, det = _majec_core.calc_junction_completeness_rs(
            _arr(jcsr["tx_j_ptr"], np.int32),
            _arr(jcsr["tx_j_idx"], np.int32),
            _arr(jcsr["tx_has_geom"], np.uint8),
            _arr(jcsr["tx_j_u"], np.float64),
            _arr(jcsr["tx_j_d5_bin"], np.uint8),
            _arr(jcsr["tx_j_d3_bin"], np.uint8),
            j_counts,
            _arr(jcsr["j_comp_ptr"], np.int32),
            _arr(jcsr["j_comp_idx"], np.int32),
            _arr(jcsr["j_has_comp"], np.uint8),
            _arr(U_CENTERS, np.float64),
            _arr(prof["f_u"], np.float64),
            _arr(prof["h5"], np.float64),
            _arr(prof["h3"], np.float64),
            float(min_penalty),
            float(overdispersion),
            float(pseudocount),
            float(g_min),
            bool(cap_upper),
            bool(cap_d),
            int(min_nj_profile),
            bool(track_details),
        )
        penalties = np.frombuffer(pen_b, dtype=np.float64).copy()
        z_scores = np.frombuffer(z_b, dtype=np.float64).copy()
        (
            n_none,
            n_rms,
            n_comp,
            n_complete,
            n_partial,
            n_mild,
            n_mod,
            n_sev,
        ) = stats_tuple
        stats = {
            "simple_complete": 0,
            "none": int(n_none),
            "single_exon": 0,
            "complex_analyzed": int(jcsr["n_spliced"]),
            "terminal_recovery_used": 0,
            "splice_competition_used": int(n_comp),
            "rms_used": int(n_rms),
            "pure_median_1pct": 0,
            "complete": int(n_complete),
            "partial": int(n_partial),
            "mild_penalty": int(n_mild),
            "moderate_penalty": int(n_mod),
            "severe_penalty": int(n_sev),
            "profile_n_cal": int(prof["n_cal"]),
            "profile_used_fallback": bool(prof.get("used_fallback", False)),
        }
        details = None
        if track_details:
            details = _details_from_kernel(
                jcsr,
                j_counts,
                penalties,
                z_scores,
                det,
                min_penalty,
                _detail_positions(jcsr, detail_tids),
            )
        return penalties, z_scores, stats, details

    penalties, z_scores, stats, details = _calc_completeness_profile_py(
        j_counts,
        jcsr,
        prof,
        min_penalty=min_penalty,
        overdispersion=overdispersion,
        pseudocount=pseudocount,
        g_min=g_min,
        cap_upper=cap_upper,
        cap_d=cap_d,
        min_nj_profile=min_nj_profile,
        track_details=track_details,
    )
    if details is not None and detail_tids is not None:
        keep = {int(jcsr["tx_ids"][p]) for p in _detail_positions(jcsr, detail_tids)}
        details = {t: d for t, d in details.items() if t in keep}
    return penalties, z_scores, stats, details


def calculate_subset_penalties_profile(
    modified_counts_arr: np.ndarray,
    j_counts: np.ndarray,
    jcsr: dict,
    prof: dict,
    min_penalty: float = 0.001,
    subset_evidence_threshold: float = 1.25,
    overdispersion: float = 0.1,
    confidence_threshold: float = 2.0,
    expression_scale_factor: float = 20.0,
    g_sub_min: float = DEFAULT_PROFILE_G_SUB_MIN,
    cap_upper: bool = False,
    cap_d: bool = True,
    use_rust: bool = True,
):
    """Compute profile-aware holistic subset penalties for all subset transcripts in CSR."""
    mod_arr = _arr(modified_counts_arr, np.float64)
    j_counts = _arr(j_counts, np.float64)
    _check_finite("mod_counts", mod_arr)
    _check_finite("j_counts", j_counts)
    _check_profile(prof)
    _check_param("min_penalty", min_penalty)
    _check_param("subset_evidence_threshold", subset_evidence_threshold)
    _check_param("overdispersion", overdispersion)
    _check_param("confidence_threshold", confidence_threshold, strict=True)
    _check_param("expression_scale_factor", expression_scale_factor)
    _check_param("g_sub_min", g_sub_min, strict=True)
    if use_rust and rust_junction_priors_available():
        pen_b, z_b, eval_b = _majec_core.calc_subset_penalties_rs(
            mod_arr,
            j_counts,
            _arr(jcsr["sub_tx_id"], np.int32),
            _arr(jcsr["sub_j_ptr"], np.int32),
            _arr(jcsr["sub_j_idx"], np.int32),
            _arr(jcsr["tid_to_spliced"], np.int32),
            _arr(jcsr["tx_j_ptr"], np.int32),
            _arr(jcsr["tx_j_idx"], np.int32),
            _arr(jcsr["tx_has_geom"], np.uint8),
            _arr(jcsr["tx_j_u"], np.float64),
            _arr(jcsr["tx_j_d5_bin"], np.uint8),
            _arr(jcsr["tx_j_d3_bin"], np.uint8),
            _arr(jcsr["j_tx_ptr"], np.int32),
            _arr(jcsr["j_tx_idx"], np.int32),
            _arr(U_CENTERS, np.float64),
            _arr(prof["f_u"], np.float64),
            _arr(prof["h5"], np.float64),
            _arr(prof["h3"], np.float64),
            float(min_penalty),
            float(subset_evidence_threshold),
            float(overdispersion),
            float(confidence_threshold),
            float(expression_scale_factor),
            float(g_sub_min),
            bool(cap_upper),
            bool(cap_d),
        )
        return (
            np.frombuffer(pen_b, dtype=np.float64).copy(),
            np.frombuffer(z_b, dtype=np.float64).copy(),
            np.frombuffer(eval_b, dtype=np.uint8).copy(),
        )

    return _calc_subset_penalties_py(
        mod_arr,
        j_counts,
        jcsr,
        prof,
        min_penalty=min_penalty,
        subset_evidence_threshold=subset_evidence_threshold,
        overdispersion=overdispersion,
        confidence_threshold=confidence_threshold,
        expression_scale_factor=expression_scale_factor,
        g_sub_min=g_sub_min,
        cap_upper=cap_upper,
        cap_d=cap_d,
    )
