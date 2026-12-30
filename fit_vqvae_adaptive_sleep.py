#!/usr/bin/env python3
"""
fit_vqvae_adaptive_sleep.py — finalise the Adaptive-Bands Hilbert VQ-VAE at the
merged filterbank chosen in adaptive_bands_hilbert_microstate_sweep_sleep.ipynb,
for SLEEP recordings with a hypnogram.

This is the sleep counterpart of fit_vqvae_filters.py. The adaptive sweep
notebook learns an adaptive band partition, merges redundant bands, and writes
SURVIVING_BANDS (the merged bank) into the handoff config. This finaliser
rebuilds the model with those bands FROZEN (fixed_bands = SURVIVING_BANDS) and
ALWAYS retrains reconstruction-only (the merged bank has no pre-trained sweep
model).

Everything else — re-segmenting from config, the sleep npz loader
(PICK_CHANNELS/DATA_SCALE/hypnogram), per-segment and per-token sleep-stage
labels, codebook pruning, tokenising, the four output files, the
<prefix>_sleep_staging.npz file, and the three figures — is delegated to the
frozen fit_vqvae_sleep.main() so all output formats (and the staging logic) live
in one place.

    python fit_vqvae_adaptive_sleep.py --sweep adaptive_sleep_sweep.pt --codebook-size 24
    python fit_vqvae_adaptive_sleep.py --sweep adaptive_sleep_sweep.pt --codebook-size 24 --full-epochs 400

Design: fit_vqvae_sleep.main() is reused verbatim via a monkeypatched
build_model that returns an AdaptiveBandsHilbertVQVAE at the merged bands, and
by forcing the --retrain branch. The frozen fit_vqvae_sleep.py is never edited.
"""

import sys
import torch

import fit_vqvae_sleep as base
from models.adaptive_bands_hilbert_vqvae import AdaptiveBandsHilbertVQVAE


def _build_merged_model(cfg, codebook_size, device):
    """Drop-in for fit_vqvae_sleep.build_model: AdaptiveBandsHilbertVQVAE with
    the filterbank FROZEN to the merged (surviving) bands read from cfg. At a
    fixed bank the adaptive band terms are no-ops, so it reduces to the base
    descriptor autoencoder over those exact bands."""
    surviving = cfg.get("SURVIVING_BANDS")
    if not surviving:
        raise SystemExit(
            "bundle config has no SURVIVING_BANDS — run the adaptive sweep "
            "notebook's merge step first (it writes the merged bands into the "
            "config).")
    surviving = [tuple(b) for b in surviving]
    return AdaptiveBandsHilbertVQVAE(
        num_EEG_Channels=cfg["C"], N_filt=len(surviving), Filt_dim=cfg["FILT_DIM"],
        window_samples=cfg["SEGMENT_SAMPLES"], descriptor=cfg["DESCRIPTOR"],
        fs=cfg["FS"], cutoff=cfg["CUTOFF"],
        freq_low=cfg["FREQ_LOW"], freq_high=cfg["FREQ_HIGH"], min_band=cfg["MIN_BAND"],
        fixed_bands=surviving,                 # <- merged filterbank, frozen
        codebook_size=codebook_size,
        codebook_dim=cfg["CODEBOOK_DIM"], decoder_hidden=cfg["DECODER_HIDDEN"],
        encoder_hidden=cfg["ENCODER_HIDDEN"],
        gap_weight=0.0, overlap_weight=0.0, merge_weight=0.0,  # bands fixed: no-ops
    ).to(device)


def main():
    # fit_vqvae_sleep.main() is argparse-driven and reads the config from the
    # bundle. We reuse it verbatim (so the sleep staging + output formats live in
    # one place) and adapt it two ways:
    #   1. force the --retrain branch (the merged bank has no sweep model);
    #   2. wrap torch.load so the bundle's config is reshaped to the merged bank
    #      (FIXED_BANDS/N_FILT/EFFECTIVE_N_FILT -> merged set) and the output
    #      prefix is tagged "_adaptive" so it never collides with the baseline.
    # build_model is swapped for the AdaptiveBandsHilbertVQVAE builder above.

    argv = sys.argv[1:]
    if "--retrain" not in argv:
        argv = argv + ["--retrain"]
    # --codebook-size is optional here: if omitted, use the auto-K saved in the
    # bundle (CODEBOOK_SIZE, falling back to AUTO_K). The base finaliser requires
    # it, so we read it from the bundle and inject it.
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
                    "bundle config has no SURVIVING_BANDS — run the adaptive "
                    "sweep notebook's merge step first.")
            surviving = [tuple(b) for b in surviving]
            cfg["FIXED_BANDS"] = surviving          # label/reshape against the bank
            cfg["N_FILT"] = len(surviving)
            cfg["EFFECTIVE_N_FILT"] = len(surviving)
            if not str(cfg.get("subid", "")).endswith("_adaptive"):
                cfg["subid"] = f"{cfg.get('subid', 'run')}_adaptive"
        return bundle

    base.build_model = _build_merged_model       # merged, frozen-band model
    torch.load = _patched_load                   # reshape config to the merged bank
    try:
        base.main()
    finally:
        torch.load = orig_torch_load


if __name__ == "__main__":
    main()
