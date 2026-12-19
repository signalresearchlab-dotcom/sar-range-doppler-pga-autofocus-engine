import json, subprocess, sys
import numpy as np
from sar_engine.processor import (
    azimuth_compress, image_sharpness_metrics,
    phase_gradient_autofocus, range_compress_and_rcmc,
    synthesize_raw_sar_phase_history,
)

def test_raw_sar_phase_history_shape():
    m = synthesize_raw_sar_phase_history(n_az=64, n_rg=128)
    assert m["raw_iq"].shape == (64, 128) and np.iscomplexobj(m["raw_iq"])

def test_rcmc_range_compression_sharpens_energy():
    m = synthesize_raw_sar_phase_history()
    rcmc = range_compress_and_rcmc(m)
    assert rcmc.shape == m["raw_iq"].shape

def test_pga_reduces_shannon_entropy_and_boosts_contrast():
    m = synthesize_raw_sar_phase_history(snr_db=18.0)
    blurred = azimuth_compress(range_compress_and_rcmc(m), m)
    focused, phi_est = phase_gradient_autofocus(blurred, num_iters=6)
    b_met = image_sharpness_metrics(blurred)
    f_met = image_sharpness_metrics(focused)
    assert f_met["shannon_entropy"] < b_met["shannon_entropy"] - 0.25
    assert f_met["peak_to_mean_contrast_db"] > b_met["peak_to_mean_contrast_db"] + 3.0
    assert len(phi_est) == m["raw_iq"].shape[0]

def test_pga_handles_low_snr_clutter():
    m = synthesize_raw_sar_phase_history(snr_db=10.0, seed=77)
    blurred = azimuth_compress(range_compress_and_rcmc(m), m)
    focused, _ = phase_gradient_autofocus(blurred, num_iters=6)
    assert image_sharpness_metrics(focused)["peak_to_mean_contrast_db"] > image_sharpness_metrics(blurred)["peak_to_mean_contrast_db"] + 2.0

def test_cli_self_test():
    r = subprocess.run([sys.executable, "-m", "sar_engine", "--self-test"], capture_output=True, text=True, check=True)
    data = json.loads(r.stdout)
    assert data["contrast_gain_db"] > 3.0
