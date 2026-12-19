from __future__ import annotations
import hashlib, math
from pathlib import Path
import numpy as np

C_MPS = 299_792_458.0

def synthesize_raw_sar_phase_history(
    n_az: int = 128,
    n_rg: int = 256,
    fs_rg: float = 40_000_000.0,
    prf: float = 400.0,
    fc: float = 9_650_000_000.0,
    v_plat: float = 140.0,
    r0_center: float = 4500.0,
    chirp_bw: float = 24_000_000.0,
    chirp_dur: float = 2.5e-6,
    snr_db: float = 18.0,
    seed: int = 2026,
) -> dict:
    """Synthesize raw 2D LFM chirp SAR IQ with hyperbolic RCM and unknown atmospheric/IMU phase error."""
    rng = np.random.default_rng(seed)
    lam = C_MPS / fc
    kr = chirp_bw / chirp_dur
    dr = C_MPS / (2.0 * fs_rg)

    eta = (np.arange(n_az, dtype=np.float64) - n_az / 2.0) / prf
    tau = np.arange(n_rg, dtype=np.float64) / fs_rg
    t_min = 2.0 * (r0_center - (n_rg // 2) * dr) / C_MPS

    # 5 corner-reflector targets: (delta_range_m, az_offset_m, rcs_amp)
    targets = [
        (-18.0, -14.0, 1.00),
        (-18.0, +14.0, 0.95),
        (  0.0,   0.0, 1.35),
        (+22.0, -16.0, 1.05),
        (+22.0, +16.0, 0.90),
    ]

    # Unknown severe cubic + sinusoidal trajectory/turbulence phase error (rad)
    u_norm = np.linspace(-1.0, 1.0, n_az)
    true_phase_err = 3.8 * (u_norm ** 3) - 2.4 * (u_norm ** 2) + 1.15 * np.sin(2.5 * math.pi * u_norm)

    raw_iq = np.zeros((n_az, n_rg), dtype=np.complex128)
    for m in range(n_az):
        y_pos = v_plat * eta[m]
        line = np.zeros(n_rg, dtype=np.complex128)
        for dr_t, y_t, amp in targets:
            r0 = r0_center + dr_t
            r_inst = math.sqrt(r0 * r0 + (y_pos - y_t) ** 2)
            td = 2.0 * r_inst / C_MPS
            t_rel = tau + t_min - td
            mask = (t_rel >= -chirp_dur / 2.0) & (t_rel <= chirp_dur / 2.0)
            carrier_phase = -4.0 * math.pi * r_inst / lam + true_phase_err[m]
            chirp = np.exp(1j * (carrier_phase + math.pi * kr * (t_rel[mask] ** 2)))
            line[mask] += amp * chirp
        raw_iq[m] = line

    sig_pwr = max(float(np.mean(np.abs(raw_iq) ** 2)), 1e-20)
    noise_pwr = sig_pwr / (10.0 ** (snr_db / 10.0))
    noise = (rng.normal(0.0, math.sqrt(noise_pwr / 2.0), raw_iq.shape) + 1j * rng.normal(0.0, math.sqrt(noise_pwr / 2.0), raw_iq.shape))
    raw_iq += noise

    return {
        "raw_iq": raw_iq,
        "fs_rg": fs_rg,
        "prf": prf,
        "fc": fc,
        "v_plat": v_plat,
        "r0_center": r0_center,
        "chirp_bw": chirp_bw,
        "chirp_dur": chirp_dur,
        "true_phase_err": true_phase_err,
        "targets": targets,
    }

def range_compress_and_rcmc(meta: dict) -> np.ndarray:
    """Step 1 & 2 of Range-Doppler Algorithm: LFM matched filter + Range Cell Migration Correction."""
    raw = meta["raw_iq"]
    n_az, n_rg = raw.shape
    fs_rg, prf, fc, v_plat, r0 = meta["fs_rg"], meta["prf"], meta["fc"], meta["v_plat"], meta["r0_center"]
    kr, chirp_dur = meta["chirp_bw"] / meta["chirp_dur"], meta["chirp_dur"]
    lam = C_MPS / fc
    dr = C_MPS / (2.0 * fs_rg)

    # Reference LFM chirp matched filter
    n_ref = int(round(chirp_dur * fs_rg))
    t_ref = (np.arange(n_ref, dtype=np.float64) - n_ref / 2.0) / fs_rg
    ref_chirp = np.exp(1j * math.pi * kr * (t_ref ** 2)) * np.hamming(n_ref)
    H_rg = np.conj(np.fft.fft(ref_chirp, n=n_rg))

    rc = np.fft.ifft(np.fft.fft(raw, axis=1) * H_rg[None, :], axis=1)

    # Transform to Range-Doppler domain for RCMC
    rd = np.fft.fft(rc, axis=0)
    f_az = np.fft.fftfreq(n_az, d=1.0 / prf)
    rg_bins = np.arange(n_rg, dtype=np.float64)
    rcmc_data = np.zeros_like(rd)
    for k in range(n_az):
        # Hyperbolic range migration shift in range bins
        delta_r = (lam ** 2 * r0 * (f_az[k] ** 2)) / (8.0 * (v_plat ** 2))
        shift_bins = delta_r / dr
        # Sub-bin linear interpolation
        src_idx = np.clip(rg_bins + shift_bins, 0.0, n_rg - 1.001)
        i0 = np.floor(src_idx).astype(int)
        frac = src_idx - i0
        rcmc_data[k] = (1.0 - frac) * rd[k, i0] + frac * rd[k, i0 + 1]
    return rcmc_data

def azimuth_compress(rcmc_rd: np.ndarray, meta: dict) -> np.ndarray:
    """Step 3 of RDA: Azimuth FM-rate matched filtering in Range-Doppler domain."""
    n_az, n_rg = rcmc_rd.shape
    prf, fc, v_plat, r0 = meta["prf"], meta["fc"], meta["v_plat"], meta["r0_center"]
    lam = C_MPS / fc
    ka = (2.0 * (v_plat ** 2)) / (lam * r0)
    f_az = np.fft.fftfreq(n_az, d=1.0 / prf)
    H_az = np.exp(-1j * math.pi * (f_az ** 2) / ka)
    return np.fft.ifft(rcmc_rd * H_az[:, None], axis=0)

def phase_gradient_autofocus(blurred_slc: np.ndarray, num_iters: int = 6, top_bins: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Iterative Phase Gradient Autofocus (PGA) to remove unknown azimuth phase errors."""
    slc = np.array(blurred_slc, dtype=np.complex128, copy=True)
    n_az, n_rg = slc.shape
    total_phi = np.zeros(n_az, dtype=np.float64)

    for it in range(num_iters):
        mag = np.abs(slc)
        # Select strongest range lines (dominant corner reflectors)
        col_peaks = np.max(mag, axis=0)
        sel_cols = np.argsort(col_peaks)[-top_bins:]

        # Window width narrows across iterations as focus sharpens
        win_half = max(6, n_az // (2 ** (it + 2)))
        g_stack = []
        for c in sel_cols:
            col = slc[:, c]
            pk_row = int(np.argmax(np.abs(col)))
            # Circularly shift dominant scatterer to row 0 (DC)
            shifted = np.roll(col, -pk_row)
            win = np.zeros(n_az, dtype=np.float64)
            win[:win_half] = 1.0
            win[-win_half:] = 1.0
            # Transform back to phase-history (aperture) domain
            g_ap = np.fft.fft(shifted * win)
            g_stack.append(g_ap)

        G = np.array(g_stack)  # shape: (top_bins, n_az)
        # Maximum-likelihood phase gradient estimator: angle(sum(conj(G[:, n]) * G[:, n+1]))
        grad = np.angle(np.sum(np.conj(G[:, :-1]) * G[:, 1:], axis=0))
        phi_est = np.concatenate([[0.0], np.cumsum(grad)])
        # Remove linear trend (azimuth shift) and mean phase
        idx = np.arange(n_az, dtype=np.float64)
        slope = (phi_est[-1] - phi_est[0]) / max(float(n_az - 1), 1.0)
        phi_est = phi_est - slope * idx
        phi_est -= float(np.mean(phi_est))

        total_phi += phi_est
        # Apply phase correction in aperture domain
        ap_domain = np.fft.fft(slc, axis=0) * np.exp(-1j * phi_est[:, None])
        slc = np.fft.ifft(ap_domain, axis=0)

    return slc, total_phi

def image_sharpness_metrics(slc: np.ndarray) -> dict:
    """Compute Shannon image entropy (lower = sharper) and Peak-to-Mean Contrast (dB)."""
    pwr = np.abs(slc) ** 2
    tot = max(float(np.sum(pwr)), 1e-30)
    prob = np.maximum(pwr / tot, 1e-30)
    entropy = -float(np.sum(prob * np.log(prob)))
    contrast_db = 10.0 * math.log10(float(np.max(pwr)) / max(float(np.mean(pwr)), 1e-30))
    return {
        "shannon_entropy": round(entropy, 4),
        "peak_to_mean_contrast_db": round(contrast_db, 2),
    }

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
