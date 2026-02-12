# MSSD — Multi-Scale Sequential Shift Detector

A Python framework for **detecting distribution shifts in tabular data** by decomposing the problem into three complementary probes, each feeding into a sequential test with false alarm control via e-values.

## Core Idea

Existing distribution shift detectors (MMD, KS) treat the data distribution as a monolithic object, applying global statistics that miss localized changes. MSSD decomposes shift detection into three scales:

1. **Body Probe** — Global distributional changes (mean/variance shifts) via KS or MMD
2. **Tail Probe** — Changes in distribution tails via CVaR gap (novel contribution)
3. **Structure Probe** — Inter-feature correlation changes via Frobenius/spectral distance

Each probe produces an e-value stream, merged into a single anytime-valid sequential test with global false alarm control.

## Architecture

```
Reference data (X_ref)

Streaming data (X_t) --> [Windowing] --> window W_t
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
        [Body Probe]  [Tail Probe]  [Structure Probe]
         KS / MMD      CVaR gap      Corr diff
             |             |             |
             v             v             v
        e-value_1(t)  e-value_2(t)  e-value_3(t)
             |             |             |
             +------+------+-------------+
                    v
           [E-value Merger]
           (weighted arithmetic mean)
                    |
                    v
           [Sequential Detector]
           E_combined(t) > 1/alpha ? --> ALARM
                    |
           [Diagnostic Output]
           Which probe(s) triggered?
```

## Installation

```bash
pip install -e .
```

For baselines and real datasets:
```bash
pip install -e ".[baselines,datasets,notebooks]"
```

## Quick Start

```python
from mssd import MultiScaleShiftMonitor
from mssd.data.synthetic import generate_reference, generate_mean_shift

# Generate data
x_ref = generate_reference(1000, 10, correlation=0.3, seed=42)
x_stream = generate_mean_shift(2000, 10, t_shift=500, delta=1.0,
                                correlation=0.3, seed=43)

# Fit and run
monitor = MultiScaleShiftMonitor(window_size=200, stride=50, alpha=0.05)
monitor.fit(x_ref)
results = monitor.run_offline(x_stream, chunk_size=50)

# Check results
for r in results:
    if r['alarm']:
        print(f"ALARM at window {r['t']}!")
        print(f"Dominant probe: {r['probe_names'][r['diagnostic']['dominant_probe']]}")
        break
```

## Experiments

```bash
# Experiment 1: Probe specialization (3x3 heatmap)
python experiments/exp1_probe_specialization.py

# Experiment 2: Detection delay comparison
python experiments/exp2_detection_delay.py

# Experiment 3: Dimensionality effect
python experiments/exp3_dimensionality.py

# Experiment 4: Real data (requires folktables)
python experiments/exp4_real_data.py
```

## Tests

```bash
pytest tests/ -v
```

## Project Structure

```
mssd/
├── mssd/
│   ├── probes/          # Body, Tail (CVaR), Structure probes
│   ├── sequential/      # E-value calibration, merging, detection
│   ├── data/            # Synthetic generators, real data loaders
│   ├── windowing.py     # Sliding window manager
│   └── monitor.py       # Main orchestrator
├── experiments/         # Experiment scripts
├── notebooks/           # Interactive demos
└── tests/               # Unit tests
```

## References

- Podkopaev & Ramdas (2022) — Sequential testing with e-values
- Gretton et al. (2012) — MMD estimator
- He, Hsu & Hu (2010) — CVaR as two-sample test (COVES test)
- Vovk & Wang (2021) — E-value merging
