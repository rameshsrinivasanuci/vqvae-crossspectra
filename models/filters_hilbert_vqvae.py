"""
filters_hilbert_vqvae.py — "learn the filterbank" extension of HilbertVQVAE.

This model adds two things to the frozen HilbertVQVAE, both aimed at letting the
data decide the filterbank rather than fixing N_filt by hand:

1. A soft BAND-OVERLAP PENALTY on the learnable Sinc filters, so surviving bands
   tile the spectrum (overlap by at most `max_overlap` of the narrower band)
   instead of stacking on top of each other.

2. ABLATION-BASED FILTER CONTRIBUTIONS, measured THROUGH THE QUANTIZER: for each
   filter, its descriptor block is zeroed and the increase in reconstruction
   error (through the fixed-D, K-token bottleneck) is recorded. Filters whose
   removal barely changes reconstruction are redundant and can be pruned. This
   is only meaningful when D (codebook_dim) is held FIXED and is a real
   bottleneck (D < d_desc); otherwise adding filters is free and nothing prunes.

Workflow (general, dataset-agnostic):
  - over-provision N_filt (more than you expect to need), learnable filters on,
    overlap penalty on, D fixed and bottlenecking;
  - sweep K, select K as usual;
  - at the SELECTED K, call filter_contributions(...) and prune low-contribution
    filters;
  - rebuild at the surviving N_filt / bands and retrain with fit_vqvae.py.

The frozen HilbertVQVAE, sinc_convolution.py and descriptors.py are untouched.
"""

import numpy as np
import torch
import torch.nn.functional as F

from models.hilbert_vqvae import HilbertVQVAE, relative_recon_error


# ======================================================================
# soft band-overlap penalty
# ======================================================================

def band_overlap_penalty(filt_beg_freq, filt_end_freq, max_overlap=0.5, eps=1e-8):
    """
    Penalise any PAIR of bands overlapping by more than `max_overlap` of the
    narrower band's width.

        overlap_frac(i, j) = intersection_width(i, j) / min(width_i, width_j)
        penalty            = mean_{i<j} relu(overlap_frac - max_overlap) ** 2

    Scale-invariant (Hz or normalised give the same value); 0 for a single
    filter or when no pair exceeds the threshold. Returns a scalar tensor.
    """
    a = filt_beg_freq.reshape(-1)
    b = filt_end_freq.reshape(-1)
    N = a.shape[0]
    if N < 2:
        return a.new_zeros(())

    width = (b - a).clamp(min=eps)
    lo = torch.maximum(a.unsqueeze(1), a.unsqueeze(0))
    hi = torch.minimum(b.unsqueeze(1), b.unsqueeze(0))
    inter = (hi - lo).clamp(min=0.0)
    narrower = torch.minimum(width.unsqueeze(1), width.unsqueeze(0))
    overlap_frac = inter / narrower.clamp(min=eps)

    exceed = (overlap_frac - max_overlap).clamp(min=0.0)
    iu = torch.triu_indices(N, N, offset=1, device=a.device)
    return (exceed[iu[0], iu[1]] ** 2).mean()


# ======================================================================
# per-filter descriptor ablation mask
# ======================================================================

def filter_block_mask(filter_idx, descriptor, n_filt, C, d_desc, device):
    """
    Boolean mask over the flattened descriptor (length d_desc) selecting the
    entries that belong to filter `filter_idx`. Zeroing these entries ablates
    that filter's contribution to the descriptor.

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

class FiltersHilbertVQVAE(HilbertVQVAE):
    """
    HilbertVQVAE + learnable-filterbank features. All base behaviour is
    inherited; forward() adds the overlap penalty, and filter_contributions()
    measures ablation-through-quantizer importance for pruning.
    """

    def __init__(self, *args, overlap_weight=0.0, max_overlap=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        # overlap penalty applies to LEARNABLE filters only; 0 disables it.
        self.overlap_weight = float(overlap_weight)
        self.max_overlap    = float(max_overlap)

    def forward(self, x):
        z_e, desc_target, _, freqs = self.encode(x)
        z_q_st, tokens, commitment_loss = self.quantizer(z_e)
        desc_hat = self.decoder(z_q_st)

        recon_loss = F.mse_loss(desc_hat, desc_target)
        total_loss = recon_loss + self.quantizer.beta * commitment_loss

        filt_beg_freq, filt_end_freq = freqs
        overlap_loss = band_overlap_penalty(
            filt_beg_freq, filt_end_freq, max_overlap=self.max_overlap)
        if self.overlap_weight > 0:
            total_loss = total_loss + self.overlap_weight * overlap_loss

        return desc_hat, desc_target, tokens, {
            "total":      total_loss,
            "recon":      recon_loss,
            "commitment": commitment_loss,
            "overlap":    overlap_loss,
        }

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _recon_err_through_quantizer(self, desc_target, device):
        """
        Reconstruction error of `desc_target` (B, d_desc) sent THROUGH the
        proj_down -> quantizer -> decoder bottleneck. Used both unablated and
        with a filter block zeroed.
        """
        z_e = self.proj_down(desc_target)
        z_q_st, _, _ = self.quantizer(z_e)
        desc_hat = self.decoder(z_q_st)
        return relative_recon_error(desc_hat, desc_target)

    @torch.no_grad()
    def filter_contributions(self, dataloader, device=None):
        """
        Ablation-based per-filter contribution, measured THROUGH THE QUANTIZER.

        For each filter i: zero filter i's descriptor block, push the ablated
        descriptor through proj_down -> quantizer -> decoder, and record the
        increase in relative reconstruction error (of the FULL descriptor)
        versus the unablated baseline. A filter whose removal barely raises the
        error is redundant under the current (fixed-D, K-token) bottleneck and
        is a prune candidate.

        Returns
        -------
        contrib   : (N_filt,) np.ndarray — mean relative-error increase per
                    filter (baseline subtracted). Larger = more important.
        base_err  : float — baseline relative error (no ablation).
        """
        device = device or self.device
        self.eval()
        n_filt = self.N_filt
        C = self.num_EEG_Channels
        descriptor = self.descriptor_name

        base_sum = 0.0
        abl_sum  = np.zeros(n_filt)
        n_batches = 0
        d_desc = None
        masks = None

        for batch in dataloader:
            batch = batch.to(device)
            # descriptor target for this batch (encoder output, pre-proj_down)
            _, desc_target, _, _ = self.encode(batch)
            if d_desc is None:
                d_desc = desc_target.shape[1]
                masks = [filter_block_mask(i, descriptor, n_filt, C, d_desc, device)
                         for i in range(n_filt)]

            # unablated baseline
            base_sum += float(self._recon_err_through_quantizer(desc_target, device))

            # ablate each filter in turn
            for i in range(n_filt):
                abl = desc_target.clone()
                abl[:, masks[i]] = 0.0
                abl_sum[i] += float(self._recon_err_through_quantizer(abl, device))
            n_batches += 1

        base_err = base_sum / max(n_batches, 1)
        abl_err  = abl_sum / max(n_batches, 1)
        contrib  = abl_err - base_err          # error increase from removing filter i
        return contrib, base_err
