#!/usr/bin/env python3
"""
fit_vqvae_filters.py — finalise the Filters Hilbert VQ-VAE at the PRUNED
filterbank chosen in filters_hilbert_microstate_sweep.ipynb.

The filters sweep notebook over-provisions the learnable filterbank, sweeps K,
and at the selected K prunes redundant filters by ablation through the quantizer
(models/filters_hilbert_vqvae.py). Its handoff bundle carries SURVIVING_BANDS,
the kept bands.

This finaliser rebuilds the model with those bands FROZEN (fixed_bands =
SURVIVING_BANDS) and ALWAYS retrains reconstruction-only — the pruned filterbank
has no pre-trained sweep model, so there is no load mode. Everything else
(re-segmenting from config, codebook pruning, tokenising, the four output files
and three figures) is delegated to the frozen fit_vqvae.main() so the output
formats stay identical and defined in one place.

    python fit_vqvae_filters.py --sweep filters_sweep.pt --codebook-size 24
    python fit_vqvae_filters.py --sweep filters_sweep.pt --codebook-size 24 --full-epochs 400

Design: fit_vqvae.main() is reused verbatim via a monkeypatched build_model that
returns a FiltersHilbertVQVAE at the surviving bands, and by forcing the
--retrain branch. The frozen fit_vqvae.py is never edited.
"""

import sys
import torch

import fit_vqvae as base
from models.filters_hilbert_vqvae import FiltersHilbertVQVAE


def _build_pruned_model(cfg, codebook_size, device):
    """Drop-in for fit_vqvae.build_model: FiltersHilbertVQVAE with the
    filterbank FROZEN to the surviving (pruned) bands read from cfg."""
    surviving = cfg.get("SURVIVING_BANDS")
    if not surviving:
        raise SystemExit(
            "bundle config has no SURVIVING_BANDS — run the filters sweep "
            "notebook's prune step first (it writes the kept bands into the "
            "config).")
    surviving = [tuple(b) for b in surviving]
    return FiltersHilbertVQVAE(
        num_EEG_Channels=cfg["C"], N_filt=len(surviving), Filt_dim=cfg["FILT_DIM"],
        window_samples=cfg["SEGMENT_SAMPLES"], descriptor=cfg["DESCRIPTOR"],
        fs=cfg["FS"], cutoff=cfg["CUTOFF"],
        freq_low=cfg["FREQ_LOW"], freq_high=cfg["FREQ_HIGH"], min_band=cfg["MIN_BAND"],
        fixed_bands=surviving,                 # <- pruned filterbank, frozen
        codebook_size=codebook_size,
        codebook_dim=cfg["CODEBOOK_DIM"], decoder_hidden=cfg["DECODER_HIDDEN"],
        encoder_hidden=cfg["ENCODER_HIDDEN"],
        overlap_weight=0.0,                    # bands are fixed now; penalty is a no-op
    ).to(device)


def main():
    # fit_vqvae.main() is argparse-driven and reads the config from the bundle.
    # We reuse it verbatim so the output formats live in one place, and adapt it
    # two ways:
    #   1. force the --retrain branch (the pruned bank has no sweep model);
    #   2. wrap torch.load so the bundle's config is reshaped to the pruned bank
    #      (FIXED_BANDS/N_FILT/EFFECTIVE_N_FILT -> surviving set) and the output
    #      prefix is tagged "_filters" so it never collides with the baseline.
    # build_model is swapped for the FiltersHilbertVQVAE builder above.

    argv = sys.argv[1:]
    if "--retrain" not in argv:
        argv = argv + ["--retrain"]
    # --codebook-size is optional for adaptive bundles: if omitted, use the
    # auto-K saved in the bundle (CODEBOOK_SIZE, falling back to AUTO_K).
    if "--codebook-size" not in argv:
        swept = next((argv[i + 1] for i, a in enumerate(argv) if a == "--sweep"), None)
        if swept is not None:
            b = torch.load(swept, map_location="cpu", weights_only=False)
            cfg0 = b.get("config", {})
            autoK = cfg0.get("CODEBOOK_SIZE", cfg0.get("AUTO_K"))
            if autoK is not None:
                argv = argv + ["--codebook-size", str(int(autoK))]
                print(f"(no --codebook-size given; using saved auto-K = {int(autoK)})")
    sys.argv = [sys.argv[0]] + argv

    orig_torch_load = torch.load

    def _patched_load(path, *a, **k):
        bundle = orig_torch_load(path, *a, **k)
        if isinstance(bundle, dict) and "config" in bundle:
            cfg = bundle["config"]
            surviving = cfg.get("SURVIVING_BANDS")
            if not surviving:
                raise SystemExit(
                    "bundle config has no SURVIVING_BANDS — run the filters "
                    "sweep notebook's prune step first.")
            surviving = [tuple(b) for b in surviving]
            cfg["FIXED_BANDS"] = surviving          # label/reshape against the bank
            cfg["N_FILT"] = len(surviving)
            cfg["EFFECTIVE_N_FILT"] = len(surviving)
            # tag outputs by the workflow that produced the bank: adaptive
            # notebooks carry MERGE_WEIGHT (merged bands); filters notebooks
            # carry FILTER_PRUNE_THRESH (ablation-pruned filters).
            tag = "_adaptive" if "MERGE_WEIGHT" in cfg else "_filters"
            if not str(cfg.get("subid", "")).endswith(tag):
                cfg["subid"] = f"{cfg.get('subid', 'run')}{tag}"
        return bundle

    base.build_model = _build_pruned_model       # pruned, frozen-band model
    torch.load = _patched_load                   # reshape config to the pruned bank
    try:
        base.main()
    finally:
        torch.load = orig_torch_load


if __name__ == "__main__":
    main()
