import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sar_engine.processor import (
    azimuth_compress, image_sharpness_metrics,
    phase_gradient_autofocus, range_compress_and_rcmc,
    sha256_file, synthesize_raw_sar_phase_history,
)

def main():
    meta = synthesize_raw_sar_phase_history(snr_db=18.0, seed=2026)
    iq_path = Path("data/xband_sar_5target_phase_error_128x256.cf32")
    meta["raw_iq"].astype(np.complex64).tofile(iq_path)

    rcmc_rd = range_compress_and_rcmc(meta)
    blurred = azimuth_compress(rcmc_rd, meta)
    focused, phi_est = phase_gradient_autofocus(blurred, num_iters=6)
    b_met = image_sharpness_metrics(blurred)
    f_met = image_sharpness_metrics(focused)

    # Plot 1: Raw Unfocused Phase History vs Range-Compressed Hyperbolic RCM Trajectory
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.2), dpi=140)
    ax[0].imshow(np.abs(meta["raw_iq"]), aspect="auto", cmap="inferno")
    ax[0].set_title("Raw 9.65 GHz LFM SAR Phase History |IQ|")
    ax[0].set_xlabel("Fast-Time Range Samples"); ax[0].set_ylabel("Slow-Time Azimuth Pulses")

    rc_only = np.fft.ifft(rcmc_rd, axis=0)
    ax[1].imshow(20.0 * np.log10(np.abs(rc_only) + 1e-6), aspect="auto", cmap="viridis")
    ax[1].set_title("After Range Compression & Hyperbolic RCMC (dB)")
    ax[1].set_xlabel("Range Bins"); ax[1].set_ylabel("Azimuth Pulses")
    plt.tight_layout(); plt.savefig("plots/01_raw_sar_and_rcmc_compression.png"); plt.close()

    # Plot 2: 2D SAR Image Before vs After Phase Gradient Autofocus (PGA)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.4), dpi=140)
    b_db = 20.0 * np.log10(np.abs(np.fft.fftshift(blurred, axes=0)) + 1e-6)
    f_db = 20.0 * np.log10(np.abs(np.fft.fftshift(focused, axes=0)) + 1e-6)
    vmax = float(np.max(f_db))
    ax[0].imshow(b_db, aspect="auto", cmap="magma", vmin=vmax - 35, vmax=vmax)
    ax[0].set_title(f"Unfocused RDA (Entropy={b_met['shannon_entropy']:.2f})")
    ax[0].set_xlabel("Range Bins"); ax[0].set_ylabel("Cross-Range (Azimuth)")
    ax[1].imshow(f_db, aspect="auto", cmap="magma", vmin=vmax - 35, vmax=vmax)
    ax[1].set_title(f"PGA Autofocused 5-Target SAR (Entropy={f_met['shannon_entropy']:.2f})")
    ax[1].set_xlabel("Range Bins"); ax[1].set_ylabel("Cross-Range (Azimuth)")
    plt.tight_layout(); plt.savefig("plots/02_sar_2d_image_before_after_pga.png"); plt.close()

    # Plot 3: True Injected Trajectory Phase Error vs Blind PGA Recovered Phase Profile
    true_p = meta["true_phase_err"] - np.mean(meta["true_phase_err"])
    idx = np.arange(len(true_p), dtype=np.float64)
    slope = (true_p[-1] - true_p[0]) / float(len(true_p) - 1)
    true_detrended = true_p - slope * idx
    true_detrended -= np.mean(true_detrended)

    plt.figure(figsize=(8.2, 4.1), dpi=140)
    plt.plot(true_detrended, "k--", lw=1.8, label="Injected Aircraft/IMU Trajectory Phase Error")
    plt.plot(phi_est, color="#1f77b4", lw=1.6, label="Blind PGA Estimated Phase Correction")
    plt.grid(True, alpha=0.3); plt.xlabel("Azimuth Pulse Index"); plt.ylabel("Phase Error (rad)")
    plt.title("Blind Phase Gradient Autofocus (PGA) Trajectory Error Recovery")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/03_pga_recovered_phase_error.png"); plt.close()

    # Plot 4: Cross-Range Point Spread Function (PSF) Impulse Response Before vs After PGA
    f_shift = np.abs(np.fft.fftshift(focused, axes=0))
    b_shift = np.abs(np.fft.fftshift(blurred, axes=0))
    pk_r, pk_c = np.unravel_index(np.argmax(f_shift), f_shift.shape)
    psf_blur = 20.0 * np.log10(b_shift[:, pk_c] / np.max(f_shift) + 1e-9)
    psf_foc = 20.0 * np.log10(f_shift[:, pk_c] / np.max(f_shift) + 1e-9)

    plt.figure(figsize=(8.2, 4.2), dpi=140)
    plt.plot(psf_blur, "--", color="#d62728", label="Blurred Azimuth PSF (Phase-Defocused)")
    plt.plot(psf_foc, lw=2.0, color="#2ca02c", label="PGA Sharpened Azimuth Impulse Response")
    plt.ylim(-45, 2); plt.grid(True, alpha=0.35)
    plt.xlabel("Cross-Range Azimuth Bin"); plt.ylabel("Normalized Response (dB)")
    plt.title(f"Center Reflector Cross-Range Point Spread Function (+{f_met['peak_to_mean_contrast_db'] - b_met['peak_to_mean_contrast_db']:.2f} dB Contrast)")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/04_cross_range_psf_impulse_response.png"); plt.close()

    rep = {
        "capture_file": str(iq_path),
        "capture_sha256": sha256_file(iq_path),
        "radar_band": "X-Band (9.65 GHz)",
        "grid_shape": "128x256",
        "blurred_metrics": b_met,
        "pga_focused_metrics": f_met,
        "contrast_gain_db": round(f_met["peak_to_mean_contrast_db"] - b_met["peak_to_mean_contrast_db"], 2),
        "hardware_status": "NOT_EXECUTED (synthetic 9.65 GHz X-Band 5-target airborne SAR benchmark)",
    }
    Path("reports/sar_pga_benchmark_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
