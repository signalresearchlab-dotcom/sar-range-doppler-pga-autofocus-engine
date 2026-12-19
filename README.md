# Synthetic Aperture Radar (SAR) Range-Doppler Imaging & Phase Gradient Autofocus (PGA) Engine

Industrial aerospace & defense radar DSP engine implementing 2D X-Band (9.65 GHz) LFM Chirp Range-Doppler Algorithm (RDA), Hyperbolic Range Cell Migration Correction (RCMC), and iterative Phase Gradient Autofocus (PGA) to reconstruct razor-sharp 2D radar imagery from phase-corrupted flight captures without external IMU/GPS metadata.

## Diagnostic Visualizations
Generated diagnostic plots are stored in `plots/`.

## Quickstart & CLI
```bash
pip install numpy matplotlib pytest
pytest -v
python3 -m sar_engine --self-test
python3 generate_artifacts.py
sha256sum -c data/SHA256SUMS 2>/dev/null || sha256sum -c SHA256SUMS
python3 generate_artifacts.py
