"""Publication-quality plots for VCO-ADC simulation results.

Functions
---------
plot_tuning_curve        : VCO f(Vc) curve + local Kvco + INL deviation
plot_inl_dnl             : Standard INL and DNL bar/line charts
plot_phase_trajectory    : VCO phase and instantaneous frequency vs. time
plot_phase_noise_psd     : Phase noise SSB PSD (Leeson-style log-log plot)
plot_noise_budget        : Bar chart of SNR contributions by noise source
plot_adc_output_spectrum : FFT of ADC digital output with harmonic markers
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .adc import VCOADCResult
from .noise import NoiseParams, phase_noise_psd
from .nonlinearity import INLDNLResult
from .vco import VCOConfig, VCOTuningCurve

# Colour palette
_BLUE = "#1f77b4"
_ORANGE = "#ff7f0e"
_GREEN = "#2ca02c"
_RED = "#d62728"
_PURPLE = "#9467bd"
_GREY = "#7f7f7f"


# ---------------------------------------------------------------------------
# 1. VCO Tuning Curve
# ---------------------------------------------------------------------------


def plot_tuning_curve(
    config: VCOConfig,
    vin_range: tuple[float, float] = (-1.0, 1.0),
    n_points: int = 501,
    figsize: tuple[float, float] = (10, 8),
) -> plt.Figure:
    """Plot the VCO tuning curve: f(Vc), local Kvco, and INL deviation.

    Args:
        config:    :class:`VCOConfig` instance.
        vin_range: Input voltage range (v_min, v_max) [V].
        n_points:  Number of sweep points.
        figsize:   Figure size in inches.

    Returns:
        ``matplotlib.figure.Figure`` with 3 stacked subplots.

    Example:
        >>> from vcoadc.vco import VCOConfig
        >>> from vcoadc.plotting import plot_tuning_curve
        >>> cfg = VCOConfig(f0=500e6, Kvco=100e6, alpha2=8e6, alpha3=-3e6)
        >>> fig = plot_tuning_curve(cfg)
        >>> fig.savefig("tuning_curve.png", dpi=150)
    """
    curve = VCOTuningCurve.compute(config, vin_range=vin_range, n_points=n_points)
    v = curve.voltages
    f_mhz = curve.frequencies / 1e6
    kvco_mhz = curve.kvco_local / 1e6
    inl_khz = curve.inl_hz / 1e3

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    fig.suptitle(
        f"VCO Tuning Curve\n"
        f"f₀={config.f0 / 1e6:.0f} MHz, Kvco={config.Kvco / 1e6:.0f} MHz/V, "
        f"α₂={config.alpha2:.2g}, α₃={config.alpha3:.2g}",
        fontsize=11,
        fontweight="bold",
    )

    # (a) f(Vc)
    ax = axes[0]
    ax.plot(v, f_mhz, color=_BLUE, linewidth=1.5)
    # Ideal linear
    f_ideal = (config.f0 + config.Kvco * v) / 1e6
    ax.plot(
        v, f_ideal, color=_GREY, linestyle="--", linewidth=1.0, label="Ideal (linear)"
    )
    ax.set_ylabel("Frequency [MHz]", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("(a) Tuning characteristic f(Vc)", fontsize=9)

    # (b) Local Kvco
    ax = axes[1]
    ax.plot(v, kvco_mhz, color=_ORANGE, linewidth=1.5)
    ax.axhline(
        config.Kvco / 1e6,
        color=_GREY,
        linestyle="--",
        linewidth=1.0,
        label=f"Nominal Kvco = {config.Kvco / 1e6:.0f} MHz/V",
    )
    ax.set_ylabel("Local Kvco [MHz/V]", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("(b) Local tuning gain (small-signal Kvco)", fontsize=9)

    # (c) INL (frequency domain)
    ax = axes[2]
    ax.plot(v, inl_khz, color=_RED, linewidth=1.5)
    ax.axhline(0, color=_GREY, linestyle="--", linewidth=0.8)
    ax.fill_between(v, inl_khz, 0, alpha=0.15, color=_RED)
    ax.set_xlabel("Control Voltage Vc [V]", fontsize=10)
    ax.set_ylabel("Freq. INL [kHz]", fontsize=10)
    ax.set_title(
        f"(c) Tuning INL (best-fit line removed) — peak = {curve.inl_hz_max() / 1e3:.2f} kHz "
        f"({curve.inl_pct():.2f}% of span)",
        fontsize=9,
    )
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. INL / DNL
# ---------------------------------------------------------------------------


def plot_inl_dnl(
    result: INLDNLResult,
    max_codes_shown: int = 512,
    figsize: tuple[float, float] = (12, 7),
) -> plt.Figure:
    """Plot INL and DNL curves for a VCO-ADC.

    Args:
        result:          :class:`INLDNLResult` from :func:`compute_inl_dnl`.
        max_codes_shown: Downsample codes for display if M > this value.
        figsize:         Figure size in inches.

    Returns:
        ``matplotlib.figure.Figure`` with 2 subplots (INL top, DNL bottom).
    """
    M = result.M
    codes = np.arange(M)

    # Downsample for large M
    if M > max_codes_shown:
        step = M // max_codes_shown
        codes_plot = codes[::step]
        inl_plot = result.inl[::step]
        dnl_plot = result.dnl[::step]
    else:
        codes_plot, inl_plot, dnl_plot = codes, result.inl, result.dnl

    fig, (ax_inl, ax_dnl) = plt.subplots(2, 1, figsize=figsize, sharex=False)
    fig.suptitle(
        f"ADC Static Linearity — {result.N_bits}-bit  |  "
        f"INL_peak={result.inl_peak_lsb:+.3f} LSB  |  "
        f"DNL_peak={result.dnl_peak_lsb:+.3f} LSB",
        fontsize=11,
        fontweight="bold",
    )

    # INL
    ax_inl.plot(codes_plot, inl_plot, color=_BLUE, linewidth=1.2)
    ax_inl.axhline(0, color=_GREY, linewidth=0.8, linestyle="--")
    ax_inl.axhline(+0.5, color=_ORANGE, linewidth=0.7, linestyle=":", label="±0.5 LSB")
    ax_inl.axhline(-0.5, color=_ORANGE, linewidth=0.7, linestyle=":")
    ax_inl.fill_between(codes_plot, inl_plot, 0, alpha=0.15, color=_BLUE)
    ax_inl.set_ylabel("INL [LSB]", fontsize=10)
    ax_inl.set_title("Integral Non-Linearity (INL)", fontsize=10)
    ax_inl.legend(fontsize=8, loc="upper right")
    ax_inl.grid(True, alpha=0.3)

    # DNL — bar chart for small M, line for large M
    if len(codes_plot) <= 256:
        ax_dnl.bar(
            codes_plot, dnl_plot, width=1.0, color=_GREEN, alpha=0.7, label="DNL"
        )
    else:
        ax_dnl.plot(codes_plot, dnl_plot, color=_GREEN, linewidth=0.8)
        ax_dnl.fill_between(codes_plot, dnl_plot, 0, alpha=0.15, color=_GREEN)
    ax_dnl.axhline(0, color=_GREY, linewidth=0.8, linestyle="--")
    ax_dnl.axhline(
        +1, color=_RED, linewidth=0.8, linestyle=":", label="±1 LSB (missing code)"
    )
    ax_dnl.axhline(-1, color=_RED, linewidth=0.8, linestyle=":")
    ax_dnl.set_xlabel("Output Code", fontsize=10)
    ax_dnl.set_ylabel("DNL [LSB]", fontsize=10)
    ax_dnl.set_title(
        f"Differential Non-Linearity (DNL)  |  Missing codes: {len(result.missing_codes)}",
        fontsize=10,
    )
    ax_dnl.legend(fontsize=8, loc="upper right")
    ax_dnl.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Phase trajectory
# ---------------------------------------------------------------------------


def plot_phase_trajectory(
    result: VCOADCResult,
    n_samples: int = 512,
    figsize: tuple[float, float] = (11, 7),
) -> plt.Figure:
    """Plot VCO phase accumulation and instantaneous frequency vs. time.

    Args:
        result:    :class:`VCOADCResult` from :func:`simulate_vco_adc`.
        n_samples: Number of samples to plot (first N samples shown).
        figsize:   Figure size in inches.

    Returns:
        ``matplotlib.figure.Figure`` with 3 subplots.
    """
    n = min(n_samples, len(result.t))
    t_us = result.t[:n] * 1e6
    phase_cycles = result.phase[1 : n + 1] / (2 * np.pi)
    f_inst_mhz = result.f_inst[:n] / 1e6
    dout_n = result.dout[:n]

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    cfg = result.config
    fig.suptitle(
        f"VCO-ADC Phase Trajectory  |  f₀={cfg.f0 / 1e6:.0f} MHz, "
        f"Kvco={cfg.Kvco / 1e6:.0f} MHz/V, fs={cfg.fs / 1e6:.2f} MHz",
        fontsize=11,
        fontweight="bold",
    )

    # (a) Instantaneous frequency
    axes[0].plot(t_us, f_inst_mhz, color=_BLUE, linewidth=0.9)
    axes[0].axhline(
        cfg.f0 / 1e6,
        color=_GREY,
        linestyle="--",
        linewidth=0.8,
        label=f"f₀ = {cfg.f0 / 1e6:.0f} MHz",
    )
    axes[0].set_ylabel("VCO Freq. [MHz]", fontsize=10)
    axes[0].set_title("(a) Instantaneous VCO frequency", fontsize=9)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # (b) Accumulated phase
    axes[1].plot(t_us, phase_cycles, color=_PURPLE, linewidth=0.9)
    axes[1].set_ylabel("Phase [cycles]", fontsize=10)
    axes[1].set_title("(b) Accumulated VCO phase (continuous)", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # (c) Digital output codes
    axes[2].step(t_us, dout_n, color=_GREEN, linewidth=0.9, where="post")
    axes[2].set_xlabel("Time [µs]", fontsize=10)
    axes[2].set_ylabel("D[n] [codes]", fontsize=10)
    axes[2].set_title("(c) Differential digital output D[n]", fontsize=9)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Phase noise PSD
# ---------------------------------------------------------------------------


def plot_phase_noise_psd(
    params: NoiseParams,
    fm_range: tuple[float, float] = (1e3, 1e9),
    f_carrier: Optional[float] = None,
    n_points: int = 500,
    figsize: tuple[float, float] = (9, 5),
) -> plt.Figure:
    """Plot single-sideband VCO phase noise PSD (log-log scale).

    Args:
        params:    :class:`NoiseParams` with phase noise S0.
        fm_range:  (fm_min, fm_max) offset frequency range [Hz].
        f_carrier: VCO carrier frequency [Hz] (shown as title info).
        n_points:  Number of frequency points.
        figsize:   Figure size.

    Returns:
        ``matplotlib.figure.Figure``
    """
    fm = np.logspace(np.log10(fm_range[0]), np.log10(fm_range[1]), n_points)
    pn_db = phase_noise_psd(params, fm)

    fig, ax = plt.subplots(figsize=figsize)
    ax.semilogx(fm / 1e6, pn_db, color=_BLUE, linewidth=1.5)
    ax.fill_between(fm / 1e6, pn_db, pn_db.min() - 10, alpha=0.1, color=_BLUE)

    # Mark common offset frequencies
    for fm_mark in [1e4, 1e5, 1e6, 1e7]:
        if fm_range[0] <= fm_mark <= fm_range[1]:
            L_mark = float(np.interp(fm_mark, fm, pn_db))
            ax.plot(fm_mark / 1e6, L_mark, "o", color=_RED, markersize=5)
            ax.annotate(
                f"{L_mark:.0f} dBc/Hz\n@ {fm_mark / 1e6:.0f} MHz"
                if fm_mark >= 1e6
                else f"{L_mark:.0f} dBc/Hz\n@ {fm_mark / 1e3:.0f} kHz",
                xy=(fm_mark / 1e6, L_mark),
                xytext=(10, 10),
                textcoords="offset points",
                fontsize=7.5,
                color=_RED,
            )

    ax.set_xlabel("Offset Frequency fm [MHz]", fontsize=11)
    ax.set_ylabel("Phase Noise L(fm) [dBc/Hz]", fontsize=11)
    carrier_str = f"  |  f_carrier = {f_carrier / 1e6:.0f} MHz" if f_carrier else ""
    ax.set_title(
        f"VCO Phase Noise PSD (1/f² model)  |  S₀ = {params.phase_noise_S0:.2e} rad²·Hz"
        + carrier_str,
        fontsize=10,
    )
    ax.grid(True, which="both", alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Noise budget bar chart
# ---------------------------------------------------------------------------


def plot_noise_budget(
    budget: dict[str, float],
    figsize: tuple[float, float] = (8, 5),
) -> plt.Figure:
    """Plot a bar chart of SNR contributions from each noise source.

    Args:
        budget:  Dict from :func:`~vcoadc.noise.noise_budget_db`.
        figsize: Figure size.

    Returns:
        ``matplotlib.figure.Figure``
    """
    labels = {
        "quantization_snr_db": "Quantization",
        "jitter_snr_db": "Clock Jitter",
        "phase_noise_snr_db": "VCO Phase Noise",
        "total_snr_db": "Total (combined)",
    }
    colors = [_BLUE, _ORANGE, _PURPLE, _RED]
    names = [labels.get(k, k) for k in budget]
    values = list(budget.values())

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(
        names, values, color=colors[: len(names)], alpha=0.8, edgecolor="white"
    )
    for bar, val in zip(bars, values):
        ax.text(
            val + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f} dB",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_xlabel("SNR Contribution [dB]", fontsize=11)
    ax.set_title("VCO-ADC Noise Budget (Theoretical)", fontsize=12)
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_xlim(0, max(values) * 1.25)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. ADC output spectrum
# ---------------------------------------------------------------------------


def plot_adc_output_spectrum(
    result: VCOADCResult,
    f_signal: Optional[float] = None,
    window: str = "blackman-harris",
    db_floor: float = -120.0,
    figsize: tuple[float, float] = (11, 5),
) -> plt.Figure:
    """Plot the FFT spectrum of the VCO-ADC digital output.

    Args:
        result:    :class:`VCOADCResult`.
        f_signal:  Fundamental frequency for harmonic markers [Hz].
        window:    FFT window name.
        db_floor:  Y-axis lower limit [dB].
        figsize:   Figure size.

    Returns:
        ``matplotlib.figure.Figure``

    Note:
        Requires ``signal-processing-toolkit`` to be installed (Project 3).
        If not available, returns a simple matplotlib FFT plot.
    """
    cfg = result.config
    M = (2**cfg.N_bits) * cfg.N_stages
    dout_v = result.dout.astype(float) / M * (cfg.vin_range[1] - cfg.vin_range[0])

    try:
        from sigproc import compute_spectrum
        from sigproc.plotting import plot_spectrum

        spec = compute_spectrum(dout_v, fs=cfg.fs, window=window)
        f_fund = f_signal or spec.peak_frequency
        fig = plot_spectrum(
            spec,
            title=(
                f"VCO-ADC Output Spectrum  |  N_bits={cfg.N_bits}, "
                f"Kvco={cfg.Kvco / 1e6:.0f} MHz/V, α₂={cfg.alpha2:.2g}, α₃={cfg.alpha3:.2g}"
            ),
            highlight_harmonics=f_fund,
            n_harmonics=6,
            db_floor=db_floor,
            figsize=figsize,
        )
    except ImportError:
        # Fallback: basic numpy FFT
        fig, ax = plt.subplots(figsize=figsize)
        N = len(dout_v)
        amp = np.abs(np.fft.rfft(dout_v * np.hanning(N))) * 2 / N
        freqs = np.fft.rfftfreq(N, d=1.0 / cfg.fs) / 1e3
        amp_db = 20 * np.log10(np.where(amp > 0, amp, 1e-20) / max(amp))
        ax.plot(freqs, amp_db, color=_BLUE, linewidth=0.8)
        ax.set_ylim(db_floor, 5)
        ax.set_xlabel("Frequency [kHz]", fontsize=11)
        ax.set_ylabel("Amplitude [dBc]", fontsize=11)
        ax.set_title("VCO-ADC Output Spectrum", fontsize=12)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

    return fig
