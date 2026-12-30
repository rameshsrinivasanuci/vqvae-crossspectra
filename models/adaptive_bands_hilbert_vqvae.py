"""
adaptive_bands_hilbert_vqvae.py — "learn the band boundaries AND the count"
extension of HilbertVQVAE.

Motivation
----------
The earlier filters model (filters_hilbert_vqvae.py) over-provisioned a free
filterbank and PRUNED whole filters by ablation. That deletes filters, so the
survivors are an arbitrary subset of the initial placements and the spectrum
ends up with GAPS — not a filterbank, a sieve.

What we actually want is an ADAPTIVE PARTITION of the frequency axis: a bank
that always covers [freq_low, freq_high] with no holes, but whose band
boundaries move — WIDE where the spectrum is featureless, NARROW where there is
structure — and whose effective COUNT is learned by adjacent redundant bands
MERGING into one wide band (not by deletion).

Design (all during training)
----------------------------
1. ORDERED, IN-RANGE CENTERS. The bank is parametrized by N_filt band centers
   kept strictly ordered and inside [freq_low, freq_high] by construction
   (cumulative softplus gaps, rescaled to the range) — ordering is structural,
   never penalized — plus a positive half-width per band (softplus, floored at
   min_band/2). Band i = [c_i - w_i, c_i + w_i]. Adjacent bands OVERLAP exactly
   when c_i + w_i > c_{i+1} - w_{i+1}: overlap is permitted and learned, not
   forced to zero and not forced open.

2. GAP penalty (no holes): mean relu(left_{i+1} - right_i)^2 over neighbors.

3. OVERLAP CAP (no collapse): mean relu(overlap_frac - max_overlap)^2 over
   neighbors. FLAT below the cap, so it never REWARDS overlap — without the cap
   a reward term would drive every band onto every other (one giant band).

4. CONTRIBUTION-GATED MERGE (B1 — learns the count): pull adjacent centers
   together ONLY in proportion to how REDUNDANT the pair is through the
   quantizer. A pair that both earn their keep feel no pull and stay apart, held
   by the gap/overlap basin; a redundant neighbor is absorbed into the one
   beside it, yielding one WIDER band. A blanket "pull centers together" term
   would just be an overlap reward in disguise and would collapse the bank, so
   the gating is essential. The redundancy weight is detached (it steers where
   the pull acts, it is not itself optimized).

The count is READ OFF post-hoc: merge centers closer than a tolerance; the
number of distinct surviving centers is the learned count, and those merged
bands are what the finaliser (fit_vqvae_filters.py) retrains at, FROZEN.

The fixed-D bottleneck (codebook_dim < d_desc) is what makes redundancy real
and merging meaningful; it is the existing CODEBOOK_DIM guard, no new term.

The frozen HilbertVQVAE, descriptors.py and the frozen SincConvolution are
untouched; this file subclasses them.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.hilbert_vqvae import HilbertVQVAE, relative_recon_error
from models.sinc_convolution import SincConvolution, sinc


# ======================================================================
# adaptive-partition Sinc convolution
# ======================================================================

class AdaptiveBandsSincConvolution(SincConvolution):
    """
    SincConvolution whose band edges are an ORDERED, IN-RANGE, overlap-capable
    partition of [freq_low, freq_high]. Only the derivation of
    (filt_beg_freq, filt_end_freq) from the raw parameters changes; the sinc
    building, windowing, F.conv2d and the return signature are inherited
    unchanged, so the encoder/descriptor path is identical.

    Parameters (all normalised by fs internally, exposed in Hz through freqs):
      raw_gap   : (N_filt,) -> softplus -> positive inter-center gaps, cumsum
                  then rescaled to span [freq_low, freq_high]; centers c_i.
      raw_hw    : (N_filt,) -> softplus + min_half -> positive half-widths w_i.
    """

    def __init__(self, N_filt, Filt_dim, fs, cutoff=50, device=None,
                 freq_low=1.0, freq_high=None, min_band=2.0, fixed_bands=None):
        # build the frozen parent (gives us N_filt, fs, freq bounds, clamps,
        # the frozen-band path, device handling). We then REPLACE the trainable
        # parametrization with our own ordered-partition parameters.
        super().__init__(N_filt=N_filt, Filt_dim=Filt_dim, fs=fs, cutoff=cutoff,
                         device=device, freq_low=freq_low, freq_high=freq_high,
                         min_band=min_band, fixed_bands=fixed_bands)

        self.adaptive = fixed_bands is None
        if not self.adaptive:
            # frozen bands: behave exactly like the parent (no adaptive params)
            return

        # remove the parent's free parameters; we use our own.
        del self._parameters["filt_b1"]
        del self._parameters["filt_band"]

        N = self.N_filt
        # work entirely in NORMALISED units (/freq_scale), the convention
        # band_edges() and the parent forward() use.
        lo_n = self.freq_low / self.freq_scale
        hi_n = self.freq_high / self.freq_scale
        min_half_n = (self.min_band / 2.0) / self.freq_scale

        # init: centers linearly spaced in-range; half-widths so adjacent bands
        # just touch (half-width = half the center spacing), a clean starting
        # partition with ~no gap and ~no overlap.
        spacing_n = (hi_n - lo_n) / max(N - 1, 1)
        hw0_n = np.full(N, max(spacing_n / 2.0, min_half_n + 1e-6))

        # invert the forward maps so forward() reproduces equal gaps / hw0 at
        # init. centers: softplus(raw_gap) gaps, cumsum, rescaled -> equal gaps
        # need softplus(raw_gap)=const. half-widths: softplus(raw_hw)+min_half.
        inv_softplus = lambda y: np.log(np.expm1(np.clip(y, 1e-9, None)))
        self.raw_gap = nn.Parameter(torch.from_numpy(
            inv_softplus(np.full(N, 1.0)).astype(np.float64)))          # equal gaps
        self.raw_hw = nn.Parameter(torch.from_numpy(
            inv_softplus(hw0_n - min_half_n).astype(np.float64)))       # -> hw0_n
        self._min_half = float(self.min_band / 2.0)                     # Hz (for reference)
        self._min_half_n = float(min_half_n)                           # normalised (used in band_edges)

    # ------------------------------------------------------------------
    def band_edges(self):
        """
        Return (filt_beg_freq, filt_end_freq) in NORMALISED units (/fs), the
        same convention the parent's forward() uses. Centers are ordered and
        in-range; edges may overlap. For a frozen bank this delegates to the
        stored parameters.
        """
        if not self.adaptive:
            beg = self.filt_b1
            end = self.filt_b1 + self.filt_band
            return beg, end

        lo = self.freq_low / self.freq_scale
        hi = self.freq_high / self.freq_scale
        min_half = self._min_half_n                          # normalised half-width floor

        # ordered centers in [lo, hi]: cumulative positive gaps, rescaled.
        gaps = F.softplus(self.raw_gap)                      # (N,) > 0
        cum = torch.cumsum(gaps, dim=0)                      # strictly increasing
        cum = cum - cum[0]                                   # start at 0
        span = cum[-1].clamp(min=1e-8)
        centers = lo + (hi - lo) * (cum / span)              # c_0=lo ... c_{N-1}=hi

        # positive half-widths, floored (all normalised)
        half = F.softplus(self.raw_hw) + min_half            # (N,) >= min_half

        beg = centers - half
        end = centers + half
        # keep edges inside [freq_low, freq_high] so the sinc stays valid; clamp
        # passes gradient through for in-range values, so centers/widths still
        # learn freely away from the boundary.
        beg = beg.clamp(min=lo, max=hi - 2.0 * min_half)
        end = torch.maximum(end, beg + 2.0 * min_half).clamp(max=hi)
        return beg, end

    # ------------------------------------------------------------------
    def forward(self, x, test_plot=False):
        """Identical to the parent forward, but edges come from band_edges();
        we rebuild the sinc kernels here to keep the file self-contained and
        avoid depending on the parent's exact clamp branch."""
        dev = (self.raw_gap.device if self.adaptive else self.filt_b1.device)
        self.device = dev
        x = x.to(dev) if isinstance(x, torch.Tensor) else torch.from_numpy(x).float().to(dev)

        filt_beg_freq, filt_end_freq = self.band_edges()

        N = self.Filt_dim
        t_right = torch.linspace(1, (N - 1) / 2, steps=int((N - 1) / 2), device=dev) / self.fs
        n = torch.arange(N, device=dev)
        window = 0.54 - 0.46 * torch.cos(2 * torch.pi * n / N)

        filters = torch.zeros((self.N_filt, self.Filt_dim), device=dev)
        for i in range(self.N_filt):
            low_pass1 = 2 * filt_beg_freq[i] * sinc(filt_beg_freq[i] * self.freq_scale, t_right, device=dev)
            low_pass2 = 2 * filt_end_freq[i] * sinc(filt_end_freq[i] * self.freq_scale, t_right, device=dev)
            band_pass = low_pass2 - low_pass1
            band_pass = band_pass / torch.max(band_pass)
            filters[i, :] = band_pass * window

        x = x.unsqueeze(dim=1)
        kernel = filters.unsqueeze(1).unsqueeze(1)
        out = F.conv2d(x, kernel)
        return out, filters, (filt_beg_freq, filt_end_freq)


# ======================================================================
# soft geometry terms
# ======================================================================

def _ordered_edges_hz(beg, end, fs):
    """Edges (normalised) -> Hz, sorted by center (should already be ordered)."""
    beg_hz = beg.reshape(-1) * fs
    end_hz = end.reshape(-1) * fs
    centers = 0.5 * (beg_hz + end_hz)
    idx = torch.argsort(centers)
    return beg_hz[idx], end_hz[idx], idx


def gap_penalty(beg, end, fs, eps=1e-8):
    """Penalise any UNCOVERED sliver between adjacent (center-ordered) bands:
    mean relu(left_{i+1} - right_i)^2. Zero when neighbors touch or overlap."""
    b, e, _ = _ordered_edges_hz(beg, end, fs)
    if b.shape[0] < 2:
        return b.new_zeros(())
    hole = (b[1:] - e[:-1]).clamp(min=0.0)      # positive = gap
    return (hole ** 2).mean()


def overlap_cap_penalty(beg, end, fs, max_overlap=0.5, eps=1e-8):
    """Penalise ADJACENT overlap beyond max_overlap of the narrower band:
    mean relu(overlap_frac - max_overlap)^2. Flat below the cap (never rewards
    overlap)."""
    b, e, _ = _ordered_edges_hz(beg, end, fs)
    if b.shape[0] < 2:
        return b.new_zeros(())
    width = (e - b).clamp(min=eps)
    inter = (torch.minimum(e[:-1], e[1:]) - torch.maximum(b[:-1], b[1:])).clamp(min=0.0)
    narrower = torch.minimum(width[:-1], width[1:]).clamp(min=eps)
    frac = inter / narrower
    exceed = (frac - max_overlap).clamp(min=0.0)
    return (exceed ** 2).mean()


def filter_block_mask(filter_idx, descriptor, n_filt, C, d_desc, device):
    """
    Boolean mask over the flattened descriptor (length d_desc) selecting the
    entries that belong to filter `filter_idx`. Zeroing these entries ablates
    that filter's contribution to the descriptor. Used (detached) to gate the
    merge pull.

    Descriptor layouts (band-major within each sub-block; sub-blocks are
    concatenated in this order), matching descriptors.py:
        amplitude            : [ (N_filt, C) ]
        cross_spectral       : [ (N_filt, C) diag | (N_filt, M) re | (N_filt, M) im ]
        complex_correlation  : [ (N_filt, M) re | (N_filt, M) im ]
        coherence            : [ (N_filt, M) ]
    with M = C*(C-1)/2.
    """
    M = C * (C - 1) // 2
    mask = torch.zeros(d_desc, dtype=torch.bool, device=device)

    def mark(offset, block_width):
        # sub-block is (N_filt, block_width) flattened band-major; filter i owns
        # rows [i*block_width : (i+1)*block_width] within it.
        start = offset + filter_idx * block_width
        mask[start:start + block_width] = True
        return offset + n_filt * block_width

    if descriptor == "amplitude":
        mark(0, C)
    elif descriptor == "cross_spectral":
        off = mark(0, C)      # diag
        off = mark(off, M)    # real
        off = mark(off, M)    # imag
    elif descriptor == "complex_correlation":
        off = mark(0, M)      # real
        off = mark(off, M)    # imag
    elif descriptor == "coherence":
        mark(0, M)
    else:
        raise ValueError(f"unknown descriptor {descriptor}")
    return mask


# ======================================================================
# model
# ======================================================================

class AdaptiveBandsHilbertVQVAE(HilbertVQVAE):
    """
    HilbertVQVAE whose filterbank is an adaptive partition of the frequency
    axis (AdaptiveBandsSincConvolution). forward() adds three soft terms:
    gap (no holes), overlap cap (no collapse), and a contribution-gated merge
    pull (learns the count by fusing redundant adjacent bands).

    New kwargs:
      gap_weight       : weight on the no-hole penalty (0 disables).
      overlap_weight   : weight on the overlap-cap penalty (0 disables).
      max_overlap      : allowed overlap fraction of the narrower band.
      merge_weight     : weight on the contribution-gated adjacent-merge pull.
      merge_floor      : redundancy below this contributes no merge pull (so a
                         pair that clearly earns its keep is never pulled).
    """

    def __init__(self, *args,
                 gap_weight=1.0, overlap_weight=1.0, max_overlap=0.5,
                 merge_weight=0.1, merge_floor=0.0, **kwargs):
        super().__init__(*args, **kwargs)

        # swap the encoder's frozen SincConv for the adaptive-partition one,
        # reusing the already-built conv's resolved config.
        old = self.encoder.Sinc_Conv
        self.encoder.Sinc_Conv = AdaptiveBandsSincConvolution(
            N_filt=old.N_filt, Filt_dim=old.Filt_dim, fs=old.fs, cutoff=old.cutoff,
            device=old.device, freq_low=old.freq_low, freq_high=old.freq_high,
            min_band=old.min_band, fixed_bands=old.fixed_bands,
        )
        # move the new conv to the same device as the rest of the model
        self.encoder.Sinc_Conv.to(next(self.parameters()).device)

        self.gap_weight     = float(gap_weight)
        self.overlap_weight = float(overlap_weight)
        self.max_overlap    = float(max_overlap)
        self.merge_weight   = float(merge_weight)
        self.merge_floor    = float(merge_floor)
        self._fs            = float(old.fs)
        self._adaptive      = (old.fixed_bands is None)

    # ------------------------------------------------------------------
    def forward(self, x):
        z_e, desc_target, _, freqs = self.encode(x)
        z_q_st, tokens, commitment_loss = self.quantizer(z_e)
        desc_hat = self.decoder(z_q_st)

        recon_loss = F.mse_loss(desc_hat, desc_target)
        total_loss = recon_loss + self.quantizer.beta * commitment_loss

        beg, end = freqs
        gap = gap_penalty(beg, end, self._fs)
        ovl = overlap_cap_penalty(beg, end, self._fs, max_overlap=self.max_overlap)
        mrg = self._merge_pull(beg, end, desc_target)

        if self._adaptive:
            if self.gap_weight > 0:
                total_loss = total_loss + self.gap_weight * gap
            if self.overlap_weight > 0:
                total_loss = total_loss + self.overlap_weight * ovl
            if self.merge_weight > 0:
                total_loss = total_loss + self.merge_weight * mrg

        return desc_hat, desc_target, tokens, {
            "total":      total_loss,
            "recon":      recon_loss,
            "commitment": commitment_loss,
            "gap":        gap,
            "overlap":    ovl,
            "merge":      mrg,
        }

    # ------------------------------------------------------------------
    def _merge_pull(self, beg, end, desc_target):
        """
        Contribution-gated adjacent-band merge pull (B1), acting on the RAW
        inter-center GAPS (not the rescaled centers). Driving a raw gap toward
        zero makes two adjacent centers coincide — one band absorbed into the
        other, yielding one wider band — and because the centers are a cumulative
        sum of the gaps, a zero gap survives the span-renormalisation (pulling
        rescaled centers together instead gets undone by the renormalisation).

            pull = mean_i  w_i * softplus(raw_gap_{i+1})^2
            w_i  = relu( redundancy_i - merge_floor )            (detached)

        raw_gap_{i+1} is the gap between center i and center i+1 (gaps are
        indexed so entry k>0 is the i->i+1 spacing). redundancy_i is high when
        the WEAKER of the adjacent pair contributes little THROUGH THE QUANTIZER
        — i.e. ablating that band through proj_down -> quantizer -> decoder
        barely changes reconstruction. A pair that both clearly earn their keep
        get w_i ~ 0 and are never pulled; a redundant neighbour is merged. The
        redundancy weight is detached: it steers where the pull acts, it is not
        itself optimised.
        """
        conv = self.encoder.Sinc_Conv
        N = conv.N_filt
        if N < 2 or not getattr(conv, "adaptive", False):
            return beg.new_zeros(())

        # raw positive gaps in the SAME order the centers are built (index k is
        # the k-1 -> k spacing); entry 0 is the cumsum origin and carries no pair.
        gaps = F.softplus(conv.raw_gap)                      # (N,) > 0, index-aligned

        # detached per-band redundancy through the quantizer
        with torch.no_grad():
            contrib = self._filter_contrib_through_quantizer(desc_target)  # (N,) >=0
            if contrib.max() > 0:
                contrib = contrib / contrib.max()
            # a pair (k-1, k) is redundant when the WEAKER band is weak:
            # redundancy = 1 - min(contrib[k-1], contrib[k])
            redundancy = 1.0 - torch.minimum(contrib[:-1], contrib[1:])     # (N-1,)
            w = (redundancy - self.merge_floor).clamp(min=0.0)              # (N-1,)

        # gap between center k-1 and k is gaps[k], k = 1..N-1
        pair_gap = gaps[1:]                                   # (N-1,)
        return (w * pair_gap ** 2).mean()

    @torch.no_grad()
    def _filter_contrib_through_quantizer(self, desc_target):
        """Per-filter contribution measured THROUGH THE QUANTIZER: for each
        filter, zero its descriptor block, push proj_down -> quantizer ->
        decoder, and record the rise in relative reconstruction error vs the
        unablated baseline. This is the same signal the filters model prunes on,
        here used (detached) only to gate the merge pull."""
        d_desc = desc_target.shape[1]
        dev = desc_target.device
        C = self.num_EEG_Channels
        n_filt = self.N_filt

        def through(d):
            z_e = self.proj_down(d)
            z_q, _, _ = self.quantizer(z_e)
            return relative_recon_error(self.decoder(z_q), desc_target)

        base = through(desc_target)
        contrib = torch.zeros(n_filt, device=dev)
        for i in range(n_filt):
            m = filter_block_mask(i, self.descriptor_name, n_filt, C, d_desc, dev)
            abl = desc_target.clone()
            abl[:, m] = 0.0
            contrib[i] = max(through(abl) - base, 0.0)
        return contrib

    # ------------------------------------------------------------------
    @torch.no_grad()
    def learned_bands_hz(self):
        """Current (low, high) band edges in Hz, center-ordered."""
        conv = self.encoder.Sinc_Conv
        beg, end = conv.band_edges()
        b = (beg.reshape(-1) * self._fs).cpu().numpy()
        e = (end.reshape(-1) * self._fs).cpu().numpy()
        c = 0.5 * (b + e)
        idx = np.argsort(c)
        return list(zip(b[idx].tolist(), e[idx].tolist()))

    @torch.no_grad()
    def merged_bands_hz(self, merge_overlap=0.8, merge_tol_hz=None):
        """
        Read off the learned COUNT. Two center-adjacent bands are treated as the
        SAME band (one absorbed into the other, spanning their union) when they
        have effectively collapsed together — judged by EITHER:
          - overlap fraction of the narrower band >= merge_overlap (default 0.8),
            i.e. the merge pull has driven them to sit almost on top of each
            other; or
          - (optional) centers closer than merge_tol_hz, if that is given.

        Merging is transitive along the chain and never opens a gap (the union
        of two overlapping/adjacent bands is contiguous). Returns the merged
        [(low, high)] list — the fixed bank the finaliser retrains at.
        """
        bands = self.learned_bands_hz()
        if not bands:
            return bands

        def same_band(cur, nxt):
            (clo, chi), (nlo, nhi) = cur, nxt
            if merge_tol_hz is not None:
                if (0.5 * (nlo + nhi)) - (0.5 * (clo + chi)) < merge_tol_hz:
                    return True
            inter = max(0.0, min(chi, nhi) - max(clo, nlo))
            narrower = max(1e-8, min(chi - clo, nhi - nlo))
            return (inter / narrower) >= merge_overlap

        merged = []
        cur_lo, cur_hi = bands[0]
        for lo, hi in bands[1:]:
            if same_band((cur_lo, cur_hi), (lo, hi)):
                cur_lo = min(cur_lo, lo)      # absorb into one wider band
                cur_hi = max(cur_hi, hi)
            else:
                merged.append((cur_lo, cur_hi))
                cur_lo, cur_hi = lo, hi
        merged.append((cur_lo, cur_hi))
        return merged

    @torch.no_grad()
    def adjacent_overlaps(self):
        """Overlap fraction (of the narrower band) for each center-ADJACENT pair
        of learned bands, in center order. Length = len(bands) - 1. This is the
        quantity the merge pull drives up for redundant pairs, and the one the
        auto-cut thresholds on."""
        bands = self.learned_bands_hz()
        fracs = []
        for (clo, chi), (nlo, nhi) in zip(bands[:-1], bands[1:]):
            inter = max(0.0, min(chi, nhi) - max(nlo, clo))
            narrower = max(1e-8, min(chi - clo, nhi - nlo))
            fracs.append(inter / narrower)
        return np.array(fracs)

    @torch.no_grad()
    def auto_merge_bands_hz(self, gap_ratio=2.0, min_overlap=0.5):
        """
        Decide the merged bank AUTOMATICALLY, with no hand-set threshold.

        The adjacent-pair overlap fractions are sorted; the gaps between
        consecutive sorted values are examined. If the LARGEST gap is dominant
        — it is at least `gap_ratio` times the second-largest gap, and the pairs
        above it overlap by at least `min_overlap` — it is a clean separation
        between "distinct" and "merged" pairs, and the implied overlap midpoint
        is used as the cut: every adjacent pair above it is merged. If no gap
        dominates, the data does not support any merge and the FULL learned bank
        is returned unchanged (no merge is a real outcome, not a fallback).

        Returns (bands, info) where info has:
            merged        : bool, whether any merge happened
            cut_overlap   : the overlap threshold used (or None)
            overlaps_sorted, gaps, gap_ratio_observed, n_merged_pairs
        so the decision can be visualised and justified.
        """
        learned = self.learned_bands_hz()
        fracs = self.adjacent_overlaps()
        info = {"merged": False, "cut_overlap": None,
                "overlaps_sorted": np.sort(fracs) if len(fracs) else np.array([]),
                "gaps": np.array([]), "gap_ratio_observed": 0.0, "n_merged_pairs": 0}
        if len(fracs) < 2:
            # 0 or 1 adjacent pair: nothing to separate; keep learned bank.
            return learned, info

        s = np.sort(fracs)
        gaps = np.diff(s)
        info["gaps"] = gaps
        order = np.argsort(gaps)[::-1]
        largest = gaps[order[0]]
        second = gaps[order[1]] if len(gaps) > 1 else 0.0
        ratio = largest / max(second, 1e-9)
        info["gap_ratio_observed"] = float(ratio)

        # the pairs ABOVE the largest gap are the "merged" cluster; the cut
        # overlap is the midpoint of that gap.
        cut = 0.5 * (s[order[0]] + s[order[0] + 1])
        above = fracs >= cut

        dominant = (ratio >= gap_ratio) and (above.any()) and (s[order[0] + 1] >= min_overlap)
        if not dominant:
            # no clean separation -> no merge, full learned bands.
            return learned, info

        info["merged"] = True
        info["cut_overlap"] = float(cut)
        info["n_merged_pairs"] = int(above.sum())
        return self.merged_bands_hz(merge_overlap=cut), info
