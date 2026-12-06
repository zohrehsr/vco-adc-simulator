# VCO-ADC Behavioral Simulator (`vcoadc`)

[![CI](https://github.com/Zohrehsr/vco-adc-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/Zohrehsr/vco-adc-simulator/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A Python behavioral modeling and analysis framework for **Voltage-Controlled Oscillator-based Analog-to-Digital Converters (VCO-ADCs)**. Models open-loop VCO-ADC signal flow with realistic physical non-idealities including polynomial tuning curvature, Leeson-style $1/f^2$ phase noise, aperture clock jitter, multi-stage ring-oscillator phase quantization, and static/dynamic linearity characterization.

---

## Motivation & Research Context

VCO-based ADCs replace conventional voltage-domain comparators with time-domain phase integration, offering inherent first-order quantization noise shaping and technology scaling benefits in deep-submicron CMOS. However, their dynamic range is fundamentally limited by the **non-linearity of the VCO voltage-to-frequency tuning curve** ($K_{\text{vco}}$ variation) and oscillator phase noise.

This repository serves as **Phase IV** of an open-source behavioral modeling framework supporting M.Sc. research on **VCO-based ADC calibration using PLLs and Machine Learning**, building directly on [pll-behavioral-model](https://github.com/Zohrehsr/pll-behavioral-model) (Phase II) and [signal-processing-toolkit](https://github.com/zohrehsr/signal-processing-toolkit) (Phase III).

---

## Signal Flow & Architecture

```
Vin[n]
  │
  ▼  f(Vc) = f0 + Kvco·Vc + α2·Vc^2 + α3·Vc^3     (VCO tuning curve)
f_inst[n]  ← instantaneous frequency + phase noise
  │
  ▼  φ[n+1] = φ[n] + 2π·f_inst[n]/fs               (phase accumulation)
phase[n]
  │
  ▼  D[n] = (C[n] − C[n−1]) mod M                  (differential phase counter)
dout[n]    ← digital output with 1st-order noise shaping
```

### Key Non-Idealities Modeled

| Non-Ideality | Behavioral Model | Impact on ADC Performance |
|---|---|---|
| Tuning curvature ($\alpha_2$) | $f(V_c) = f_0 + K_{\text{vco}} V_c + \alpha_2 V_c^2$ | Parabolic INL, second-harmonic ($H_2$) distortion |
| Tuning curvature ($\alpha_3$) | $f(V_c) \mathrel{+}= \alpha_3 V_c^3$ | S-shaped INL, third-harmonic ($H_3$) distortion |
| VCO phase noise | $1/f^2$ Wiener phase diffusion (Leeson) | In-band noise floor elevation, SNR degradation |
| Aperture jitter | Gaussian sampling error $\sigma_t$ | High-frequency SNR bound $\le -20\log_{10}(2\pi f_{\text{in}} \sigma_t)$ |
| Phase quantization | $N$-bit counter with $N_{\text{stages}}$ ring taps | $\sigma_q = \Delta / \sqrt{12}$, first-order $\Delta\Sigma$-like shaping |
| Frequency clamping | Hard limits at $f_{\min}, f_{\max}$ | Saturation / clipping distortion near rails |

---

## Module Overview

| Module | Scope |
|---|---|
| `vcoadc.vco` | `VCOConfig`, `VCOTuningCurve`, `VCOState`, and `simulate_vco_phase()` with polynomial tuning and phase diffusion. |
| `vcoadc.quantizer` | `PhaseCounterConfig` and `PhaseCounter` supporting multi-stage ring oscillators ($N_{\text{stages}}$), optional TPDF dither, and differential/accumulation modes. |
| `vcoadc.nonlinearity` | Static `compute_inl_dnl()`, `polynomial_nonlinearity()`, `inl_from_alpha()`, and `INLDNLResult` with missing-code detection. |
| `vcoadc.noise` | `NoiseParams`, `phase_noise_psd()`, `rms_jitter_from_phase_noise()`, `snr_jitter_limited_db()`, and `noise_budget_db()`. |
| `vcoadc.adc` | Top-level `VCOADCConfig`, `simulate_vco_adc()`, and `sweep_transfer_curve()` for end-to-end dynamic and static characterization. |
| `vcoadc.plotting` | Six publication-grade Matplotlib figures covering tuning curves, INL/DNL, phase trajectories, phase noise PSD, noise budgets, and output spectra. |

---

## Installation

```bash
git clone https://github.com/Zohrehsr/vco-adc-simulator.git
cd vco-adc-simulator

# Editable install
pip install -e .

# With development and testing tools (pytest, pytest-cov, ruff)
pip install -e ".[dev]"
```

---

## Quick Start

### 1. Dynamic Simulation

```python
import numpy as np
from vcoadc import VCOADCConfig, simulate_vco_adc

cfg = VCOADCConfig(
    f0=500e6,              # VCO center frequency: 500 MHz
    Kvco=100e6,            # Tuning gain: 100 MHz/V
    fs=1e6,                # ADC sample rate: 1 MHz
    N_bits=10,             # 10-bit counter resolution
    N_stages=4,            # 4-stage ring oscillator (+2 effective bits)
    vin_range=(-1.0, 1.0),
    alpha2=8e6,            # 2nd-order non-linearity [Hz/V^2]
    alpha3=-3e6,           # 3rd-order non-linearity [Hz/V^3]
    phase_noise_S0=1e-14,  # 1/f^2 VCO phase noise [rad^2*Hz]
    jitter_rms_s=2e-12,    # 2 ps RMS clock jitter
)

t = np.arange(4096) / 1e6
vin = 0.9 * np.sin(2 * np.pi * 100e3 * t)

result = simulate_vco_adc(cfg, vin, f_signal=100e3)
print(result.summary())
```

### 2. Static Linearity Sweep (INL / DNL)

```python
from vcoadc import VCOADCConfig, sweep_transfer_curve

cfg = VCOADCConfig(f0=128e6, Kvco=127e6, fs=1e6, N_bits=8, alpha3=-5e6)
vin_ramp, dout_ramp, linearity = sweep_transfer_curve(cfg, n_ramp=50_000)
print(linearity.summary())
```

### 3. Complete Analysis Script

```bash
python examples/vco_adc_analysis.py
```

Generates 7 diagnostic figures in `examples/output/` covering tuning curves, INL/DNL, phase trajectories, Leeson PSD, noise budget breakdown, output spectrum, and $\alpha_3$ parametric sweeps.

---

## Verification & Testing

```bash
pytest
pytest --cov=vcoadc --cov-report=term-missing
```

The automated test suite includes **103 unit and integration tests** validating VCO phase accumulation, multi-stage counter modulo arithmetic, INL/DNL histogram calculations, Leeson phase noise slopes, jitter-limited SNR bounds, and end-to-end ADC sweeps across Python 3.10, 3.11, and 3.12 on GitHub Actions CI.

---

## Project Structure

```
vco-adc-simulator/
├── .github/workflows/ci.yml
├── examples/
│   └── vco_adc_analysis.py
├── src/vcoadc/
│   ├── __init__.py
│   ├── vco.py
│   ├── quantizer.py
│   ├── nonlinearity.py
│   ├── noise.py
│   ├── adc.py
│   └── plotting.py
├── tests/
│   ├── __init__.py
│   ├── test_vco.py
│   ├── test_quantizer_noise_nonlinearity.py
│   └── test_adc.py
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Research Roadmap

- [x] **Phase I:** [analog-circuit-simulator](https://github.com/zohrehsr/analog-circuit-simulator) — Continuous-time $s$-domain passive RC, RL, and RLC network analysis.
- [x] **Phase II:** [pll-behavioral-model](https://github.com/Zohrehsr/pll-behavioral-model) — Phase-domain PLL transient lockup, Bode stability, and charge-pump non-idealities.
- [x] **Phase III:** [signal-processing-toolkit](https://github.com/zohrehsr/signal-processing-toolkit) — Windowed FFT and IEEE Std 1241 ADC dynamic performance metrics.
- [x] **Phase IV:** `vco-adc-simulator` — Open-loop VCO-based ADC behavioral modeling with tuning non-linearity, phase noise, and INL/DNL analysis.
- [ ] **Phase V:** `vco-adc-ml-calibration` — Machine-learning post-distortion calibration for VCO-based ADCs.

---

## References

1. M. Z. Straayer and M. H. Perrott, "A 12-bit, 10-MHz bandwidth, continuous-time $\Delta\Sigma$ ADC with a 5-bit, 950-MS/s VCO-based quantizer," *IEEE J. Solid-State Circuits*, vol. 43, no. 4, pp. 805–814, Apr. 2008.
2. J. Kim, T.-K. Jang, Y.-G. Yoon, and S. Cho, "Analysis and design of voltage-controlled oscillator based analog-to-digital converter," *IEEE Trans. Circuits Syst. I*, vol. 57, no. 1, pp. 18–30, Jan. 2010.
3. D. B. Leeson, "A simple model of feedback oscillator noise spectrum," *Proc. IEEE*, vol. 54, no. 2, pp. 329–330, Feb. 1966.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Author

**Zohreh Sedighrad**  
M.Sc. in Integrated Circuits (Electronic Engineering)  
Research Focus: VCO-based ADC Calibration Using PLL and Machine Learning
