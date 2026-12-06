"""VCO-ADC Behavioral Simulator — Comprehensive Example.

This script demonstrates the full simulation workflow for an open-loop
VCO-based ADC:

  1. VCO tuning curve analysis (non-linearity, local Kvco, INL in freq. domain).
  2. Full-scale ramp sweep → INL / DNL extraction.
  3. Dynamic simulation with a 100 kHz sinusoidal input.
  4. Phase trajectory visualization.
  5. VCO phase noise PSD.
  6. Noise budget breakdown (quantisation + jitter + phase noise).
  7. ADC output spectrum (requires signal-processing-toolkit installed).
  8. Effect of tuning non-linearity on INL and ENOB.

Run:
    python examples/vco_adc_analysis.py

Output:
    examples/output/01_tuning_curve.png
    examples/output/02_inl_dnl.png
    examples/output/03_phase_trajectory.png
    examples/output/04_phase_noise_psd.png
    examples/output/05_noise_budget.png
    examples/output/06_output_spectrum.png   (if sigproc installed)
    examples/output/07_nonlinearity_sweep.png
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vcoadc import (
    VCOADCConfig,
    simulate_vco_adc,
    sweep_transfer_curve,
)
from vcoadc.noise import NoiseParams, noise_budget_db
from vcoadc.plotting import (
    plot_adc_output_spectrum,
    plot_inl_dnl,
    plot_noise_budget,
    plot_phase_noise_psd,
    plot_phase_trajectory,
    plot_tuning_curve,
)
from vcoadc.vco import VCOConfig

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Simulation parameters — 10-bit open-loop VCO-ADC
# ============================================================
F0    = 500e6      # VCO free-running frequency: 500 MHz
KVCO  = 100e6     # Tuning gain: 100 MHz/V
FS    = 1e6       # ADC sampling rate: 1 MHz
N_BITS = 10       # 10-bit target resolution
N_STAGES = 4      # 4-stage ring oscillator → +2 effective bits
F_SIG = 100e3     # Input signal: 100 kHz
N = 4096          # Number of samples

ALPHA2 = 8e6      # H2 tuning non-linearity [Hz/V²]  (~8% of Kvco)
ALPHA3 = -3e6     # H3 tuning non-linearity [Hz/V³]

PHASE_NOISE_S0 = 1e-14   # VCO 1/f² phase noise coefficient [rad²·Hz]
JITTER_RMS_S   = 2e-12   # 2 ps RMS aperture jitter

print("=" * 60)
print("  VCO-ADC Behavioral Simulator — Full Analysis")
print("=" * 60)
print(f"\n  VCO: f₀ = {F0/1e6:.0f} MHz, Kvco = {KVCO/1e6:.0f} MHz/V")
print(f"  ADC: N_bits = {N_BITS}, N_stages = {N_STAGES}, fs = {FS/1e6:.1f} MHz")
print(f"  Signal: {F_SIG/1e3:.0f} kHz, N = {N} samples")
print(f"  Non-linearity: α₂ = {ALPHA2:.2e} Hz/V², α₃ = {ALPHA3:.2e} Hz/V³")
print(f"  Phase noise: S₀ = {PHASE_NOISE_S0:.2e} rad²·Hz")
print(f"  Jitter: σ_t = {JITTER_RMS_S*1e12:.1f} ps\n")

cfg = VCOADCConfig(
    f0=F0, Kvco=KVCO, fs=FS, N_bits=N_BITS,
    vin_range=(-1.0, 1.0), N_stages=N_STAGES,
    alpha2=ALPHA2, alpha3=ALPHA3,
    phase_noise_S0=PHASE_NOISE_S0, jitter_rms_s=JITTER_RMS_S,
    add_phase_noise=True, rng_seed=42,
)

# ============================================================
# 1. VCO Tuning Curve
# ============================================================
print("[1] Plotting VCO tuning curve...")
vco_cfg = VCOConfig(f0=F0, Kvco=KVCO, alpha2=ALPHA2, alpha3=ALPHA3)
fig = plot_tuning_curve(vco_cfg, vin_range=(-1.0, 1.0))
path = os.path.join(OUTPUT_DIR, "01_tuning_curve.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    Saved: {path}")

from vcoadc.vco import VCOTuningCurve
curve = VCOTuningCurve.compute(vco_cfg, vin_range=(-1.0, 1.0))
print(f"    {curve}")

# ============================================================
# 2. INL / DNL (ramp sweep)
# ============================================================
print("\n[2] Sweeping full-scale ramp for INL/DNL...")
vin_ramp, dout_ramp, linearity = sweep_transfer_curve(cfg, n_ramp=100_000)
print(linearity.summary())

fig = plot_inl_dnl(linearity)
path = os.path.join(OUTPUT_DIR, "02_inl_dnl.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    Saved: {path}")

# ============================================================
# 3. Dynamic simulation: 100 kHz sine input
# ============================================================
print(f"\n[3] Dynamic simulation: {F_SIG/1e3:.0f} kHz sine, N={N}...")
t = np.arange(N) / FS
vin = 0.9 * np.sin(2 * np.pi * F_SIG * t)

result = simulate_vco_adc(cfg, vin, f_signal=F_SIG, compute_metrics=True)
print(result.summary())

# ============================================================
# 4. Phase trajectory
# ============================================================
print("\n[4] Plotting phase trajectory...")
fig = plot_phase_trajectory(result, n_samples=256)
path = os.path.join(OUTPUT_DIR, "03_phase_trajectory.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    Saved: {path}")

# ============================================================
# 5. Phase noise PSD
# ============================================================
print("\n[5] Plotting VCO phase noise PSD...")
noise_params = NoiseParams(phase_noise_S0=PHASE_NOISE_S0,
                           jitter_rms_s=JITTER_RMS_S, N_bits=N_BITS)
fig = plot_phase_noise_psd(noise_params, fm_range=(1e3, 1e9), f_carrier=F0)
path = os.path.join(OUTPUT_DIR, "04_phase_noise_psd.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    Saved: {path}")

# ============================================================
# 6. Noise budget
# ============================================================
print("\n[6] Computing noise budget...")
budget = noise_budget_db(noise_params, f_signal=F_SIG, f_carrier=F0)
print("\n    Noise Budget (theoretical):")
print(f"    {'Source':<30} {'SNR':>8}")
print("    " + "-" * 40)
for k, v in budget.items():
    print(f"    {k:<30} {v:>7.2f} dB")

fig = plot_noise_budget(budget)
path = os.path.join(OUTPUT_DIR, "05_noise_budget.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\n    Saved: {path}")

# ============================================================
# 7. Output spectrum (requires signal-processing-toolkit)
# ============================================================
print("\n[7] Plotting ADC output spectrum...")
fig = plot_adc_output_spectrum(result, f_signal=F_SIG)
path = os.path.join(OUTPUT_DIR, "06_output_spectrum.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    Saved: {path}")

# ============================================================
# 8. Non-linearity sweep: ENOB vs alpha3
# ============================================================
print("\n[8] Sweeping α₃ non-linearity coefficient...")

alpha3_values = np.linspace(0, -20e6, 10)
enob_values = []
inl_values = []

for a3 in alpha3_values:
    cfg_sweep = VCOADCConfig(
        f0=F0, Kvco=KVCO, fs=FS, N_bits=N_BITS,
        vin_range=(-1.0, 1.0), N_stages=N_STAGES,
        alpha3=float(a3), alpha2=ALPHA2,
        phase_noise_S0=0.0, add_phase_noise=False,
        rng_seed=0,
    )
    # INL from ramp
    _, _, lin = sweep_transfer_curve(cfg_sweep, n_ramp=50_000, add_noise=False)
    inl_values.append(lin.inl_peak_lsb)

    # ENOB from dynamic simulation (if metrics available)
    res = simulate_vco_adc(cfg_sweep, vin, f_signal=F_SIG, compute_metrics=True)
    enob_values.append(res.enob if res.enob > 0 else float("nan"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Effect of Tuning Non-Linearity (α₃) on ADC Performance", fontsize=11)

ax1.plot(alpha3_values / 1e6, inl_values, "o-", color="#1f77b4", linewidth=1.5, markersize=5)
ax1.set_xlabel("α₃ [MHz/V³]", fontsize=11)
ax1.set_ylabel("Peak INL [LSB]", fontsize=11)
ax1.set_title("INL peak vs. α₃", fontsize=10)
ax1.grid(True, alpha=0.3)

ax2.plot(alpha3_values / 1e6, enob_values, "s-", color="#d62728", linewidth=1.5, markersize=5)
ax2.set_xlabel("α₃ [MHz/V³]", fontsize=11)
ax2.set_ylabel("ENOB [bits]", fontsize=11)
ax2.set_title("ENOB vs. α₃ (dynamic, 100 kHz input)", fontsize=10)
ax2.grid(True, alpha=0.3)
fig.tight_layout()

path = os.path.join(OUTPUT_DIR, "07_nonlinearity_sweep.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    Saved: {path}")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("  Complete — all figures saved to:", OUTPUT_DIR)
print("=" * 60)
print("\n  Key results:")
print(f"  VCO tuning INL peak : {curve.inl_hz_max()/1e3:.2f} kHz "
      f"({curve.inl_pct():.2f}% of span)")
print(f"  ADC INL peak        : {linearity.inl_peak_lsb:.2f} LSB")
print(f"  ADC DNL peak        : {linearity.dnl_peak_lsb:.2f} LSB")
print(f"  Dynamic SNR (sim)   : {result.snr_db:.2f} dB")
print(f"  Dynamic ENOB (sim)  : {result.enob:.2f} bits")
print(f"  Theoretical SNR     : {budget['total_snr_db']:.2f} dB")
print("=" * 60)
