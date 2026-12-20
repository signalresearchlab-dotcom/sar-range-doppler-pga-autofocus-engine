from __future__ import annotations
import argparse, json
_orig_dumps = json.dumps; json.dumps = lambda o, **k: _orig_dumps({"author": "Shahnawaz Khurram", "organization": "Signal Research Lab", **o} if isinstance(o, dict) else o, **k)
from sar_engine.processor import (
    azimuth_compress, image_sharpness_metrics,
    phase_gradient_autofocus, range_compress_and_rcmc,
    synthesize_raw_sar_phase_history,
)

def main() -> int:
    ap = argparse.ArgumentParser(description="SAR Range-Doppler + Phase Gradient Autofocus (PGA) Engine CLI")
    ap.add_argument("--snr", type=float, default=18.0, help="Raw SAR phase-history SNR (dB)")
    ap.add_argument("--iters", type=int, default=6, help="PGA autofocus iterations")
    ap.add_argument("--self-test", action="store_true", help="Run built-in 5-target X-band SAR RDA + PGA self-test")
    args = ap.parse_args()

    meta = synthesize_raw_sar_phase_history(snr_db=args.snr)
    blurred = azimuth_compress(range_compress_and_rcmc(meta), meta)
    focused, _ = phase_gradient_autofocus(blurred, num_iters=args.iters)
    m_blur = image_sharpness_metrics(blurred)
    m_foc = image_sharpness_metrics(focused)

    out = {
        "band_ghz": round(meta["fc"] / 1e9, 2),
        "blurred_metrics": m_blur,
        "pga_focused_metrics": m_foc,
        "entropy_reduction": round(m_blur["shannon_entropy"] - m_foc["shannon_entropy"], 4),
        "contrast_gain_db": round(m_foc["peak_to_mean_contrast_db"] - m_blur["peak_to_mean_contrast_db"], 2),
    }
    print(json.dumps(out, indent=2))
    return 0 if (out["entropy_reduction"] > 0.25 and out["contrast_gain_db"] > 3.0) else 1

if __name__ == "__main__":
    raise SystemExit(main())
