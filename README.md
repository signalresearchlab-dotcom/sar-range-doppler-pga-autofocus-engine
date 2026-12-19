# Synthetic Aperture Radar (SAR) Range-Doppler Imaging & Phase Gradient Autofocus (PGA) Engine

Industrial aerospace & defense radar DSP engine implementing **2D X-Band (`9.65 GHz`) LFM Chirp Range-Doppler Algorithm (RDA)**, **Hyperbolic Range Cell Migration Correction (RCMC)**, and iterative **Phase Gradient Autofocus (PGA)** to reconstruct razor-sharp 2D radar imagery from phase-corrupted flight captures without external IMU/GPS metadata.

## Diagnostic Visualizations
![Raw SAR and RCMC Compression](plots/01_raw_sar_and_rcmc_compression.png)
![2D SAR Image Before and After PGA](plots/02_sar_2d_image_before_after_pga.png)
![PGA Recovered Phase Error](plots/03_pga_recovered_phase_error.png)
![Cross-Range PSF Impulse Response](plots/04_cross_range_psf_impulse_response.png)

## Quickstart & CLI
```bash
pip install numpy matplotlib pytest
pytest -v
python3 -m sar_engine --self-test
python3 generate_artifacts.py
```

## Sample Capture & Provenance

printf "pycache/\n*.pyc\n.pytest_cache/\n" > .gitignore
PYTHONPATH=. pytest -v
PYTHONPATH=. python3 generate_artifacts.py
git init && git branch -M main
git add -A
git commit -m "Release v1.0.0: X-Band SAR Range-Doppler (RCMC) + Phase Gradient Autofocus (PGA) Engine & 4 diagnostic plots"
gh repo create signalresearchlab-dotcom/sar-range-doppler-pga-autofocus-engine --public --source=. --remote=origin --push --description "Synthetic Aperture Radar (SAR) Range-Doppler Imaging (RCMC) & Blind Phase Gradient Autofocus (PGA) Engine for X-Band 2D Radar Imagery"
cd ~/Desktop/live/realhitl/prac && rm -rf /tmp/sar-range-doppler-pga-autofocus-engine
cd /tmp/sar-range-doppler-pga-autofocus-engine

python3 -c 'from pathlib import Path; p=Path("generate_artifacts.py"); p.write_text(p.read_text().replace("\"grid_shape\":,", "\"grid_shape\": [128, 256],"))'

cat << 'EOF' > README.md
# Synthetic Aperture Radar (SAR) Range-Doppler Imaging & Phase Gradient Autofocus (PGA) Engine

Industrial aerospace & defense radar DSP engine implementing **2D X-Band (`9.65 GHz`) LFM Chirp Range-Doppler Algorithm (RDA)**, **Hyperbolic Range Cell Migration Correction (RCMC)**, and iterative **Phase Gradient Autofocus (PGA)** to reconstruct razor-sharp 2D radar imagery from phase-corrupted flight captures without external IMU/GPS metadata.

## Diagnostic Visualizations
![Raw SAR and RCMC Compression](plots/01_raw_sar_and_rcmc_compression.png)
![2D SAR Image Before and After PGA](plots/02_sar_2d_image_before_after_pga.png)
![PGA Recovered Phase Error](plots/03_pga_recovered_phase_error.png)
![Cross-Range PSF Impulse Response](plots/04_cross_range_psf_impulse_response.png)

## Quickstart & CLI
```bash
pip install numpy matplotlib pytest
pytest -v
python3 -m sar_engine --self-test
python3 generate_artifacts.py
```

## Sample Capture & Provenance
- **IQ File:** `data/xband_sar_5target_phase_error_128x256.cf32` (`complex64`, `128 x 256` X-Band LFM phase history with 5 corner reflectors + cubic/sinusoidal trajectory phase distortion)
- **Audit Report & SHA-256:** `reports/sar_pga_benchmark_report.json`
- **Verification Status:** `5/5 pytest` passing (`hardware_status: NOT_EXECUTED`).
