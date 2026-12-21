# Synthetic Aperture Radar (SAR) Range-Doppler Imaging & Phase Gradient Autofocus (PGA) Engine

Industrial aerospace & defense radar DSP engine implementing 2D X-Band (9.65 GHz) LFM Chirp Range-Doppler Algorithm (RDA), Hyperbolic Range Cell Migration Correction (RCMC), and iterative Phase Gradient Autofocus (PGA) to reconstruct razor-sharp 2D radar imagery from phase-corrupted flight captures without external IMU/GPS metadata.

## Diagnostic Visualizations

![Raw SAR and RCMC Compression](https://raw.githubusercontent.com/signalresearchlab-dotcom/sar-range-doppler-pga-autofocus-engine/main/plots/01_raw_sar_and_rcmc_compression.png)
![SAR 2D Image Before and After PGA](https://raw.githubusercontent.com/signalresearchlab-dotcom/sar-range-doppler-pga-autofocus-engine/main/plots/02_sar_2d_image_before_after_pga.png)
![PGA Recovered Phase Error](https://raw.githubusercontent.com/signalresearchlab-dotcom/sar-range-doppler-pga-autofocus-engine/main/plots/03_pga_recovered_phase_error.png)
![Cross-Range PSF Impulse Response](https://raw.githubusercontent.com/signalresearchlab-dotcom/sar-range-doppler-pga-autofocus-engine/main/plots/04_cross_range_psf_impulse_response.png)

## Quickstart & CLI

    pip install numpy matplotlib pytest
    pytest -v
    python3 -m sar_engine --self-test
    python3 generate_artifacts.py

## Sample Capture & Provenance

- Format: X-Band (9.65 GHz) complex baseband phase history (`.cf32`)
- Grid shape: `[128, 256]`
- Generated artifacts: `data/` (phase history & SHA-256 checksums), `plots/` (4 diagnostic 2D SAR/PGA plots), `reports/` (metrics & provenance JSON)
- Verification: `sha256sum -c data/SHA256SUMS` (or `SHA256SUMS` at repo root) and `python3 generate_artifacts.py`

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/sar-range-doppler-pga-autofocus-engine/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
