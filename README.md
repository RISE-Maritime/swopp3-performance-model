# SWOPP3 Performance Model

A small, physics-based model that predicts the **shaft power required by a
wind-assisted ship** for a given set of wind and wave conditions. It was
developed by [RISE Research Institutes of Sweden](https://www.ri.se/) as part
of the [Joint Industry Project on Weather Routing and Speed Optimization](https://www.ri.se/en/maritime/project/joint-industry-project-on-weather-routing-and-speed-optimization)
and is published here for open, reproducible use.

The model sums four physically-motivated power components — calm-water hull
resistance, added resistance in waves, aerodynamic drag, and (optionally)
thrust from a wind propulsion system (WPS / sails) — to estimate the total
shaft power demand. The coefficients are fixed for a single
**generic reference vessel**; the model is intended as an open, reproducible
**benchmark** — a common power model to evaluate and compare weather-routing and
speed-optimization methods against — not as a substitute for vessel-specific
engineering analysis.

The core is implemented in Rust and exposed through both a **C ABI** (shared
library + header) and **Python bindings**.

<p align="center">
  <img src="docs/power-polar.png" alt="Required shaft power vs. wind angle at two true-wind conditions, with and without wind propulsion" width="520">
</p>

## Repository layout

| Path | Contents |
|------|----------|
| `core/` | Rust core library — the model and its physics |
| `ffi/`  | C ABI: `cdylib` + cbindgen-generated header (`swopp3_performance_model.h`) |
| `py/`   | Python bindings (PyO3 / maturin), scalar + vectorized |
| `differentiable/` | Pure-Python (NumPy / JAX) differentiable implementation |
| `test/` | C and Python smoke + differentiable-model tests |
| `plots.ipynb` | Notebook plotting power polars from the Python bindings |
| `docs/` | README figure and the script that generates it |

## Installation

Pre-built shared libraries and Python wheels are attached to each
[GitHub Release](../../releases) for Linux x64 and Windows x64
(Python 3.8–3.13).

**Python** — download the matching wheel from a release and:

```bash
pip install swopp3_performance_model-<version>-<tag>.whl
```

**C** — download the shared library (`.so`/`.dll`) and header from a release,
then include the header and link (or load) the library.

## Usage

Both implementations expose the same two functions:

- `predict_with_wps(...)` — includes wind propulsion (sail) thrust.
- `predict_no_wps(...)` — excludes sail thrust.

### Python

```python
from swopp3_performance_model import predict_with_wps, predict_no_wps

# tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms
power_kw = predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0)
print(f"Required shaft power (with WPS): {power_kw:.2f} kW")
```

### C

```c
#include "swopp3_performance_model.h"

double power_kw = swopp3_performance_model_predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0);
printf("Required shaft power (with WPS): %.2f kW\n", power_kw);
```

### Vectorized (batch) API

Each function has a `*_batch` form that evaluates many conditions at once. In
Python it takes five equal-length 1-D NumPy arrays and returns one array
(GIL released during compute — roughly 2–3× faster than an equivalent NumPy
expression):

```python
import numpy as np
from swopp3_performance_model import predict_with_wps_batch

power_kw = predict_with_wps_batch(tws, twa, swh, mwa, v)   # all np.ndarray of shape (N,)
```

In C, the caller provides input and output buffers of length `n`:

```c
void swopp3_performance_model_predict_with_wps_batch(
    const double *tws, const double *twa, const double *swh,
    const double *mwa, const double *v, double *out, size_t n);
```

### Differentiable / JAX implementation

For use inside a JAX computation graph (e.g. the
[`RISE-Maritime/timbers`](https://github.com/RISE-Maritime/timbers) weather
router, which expects a differentiable `power_fn`), a pure-Python implementation
is provided in [`differentiable/`](differentiable/). It runs under both NumPy and
`jax.numpy` and is validated against the compiled model. The compiled extension
is faster for CPU batches but cannot be traced by JAX.

### Arguments

| Name | Description |
|------|-------------|
| `tws_ms` | True wind speed [m/s] |
| `twa_deg` | True wind angle [deg, 0° = head wind] |
| `swh_m` | Significant wave height [m] |
| `mwa_deg` | Mean wave angle [deg, 0° = head seas] |
| `ship_speed_ms` | Ship speed through water [m/s] |

**Returns:** total shaft power requirement [kW]. `predict_with_wps` returns `0`
when the sails alone provide sufficient thrust.

## Building from source

Requires a [Rust toolchain](https://rustup.rs/). The C header is committed and
refreshed by [`cbindgen`](https://github.com/mozilla/cbindgen) when it is
installed (the build does not require it).

```bash
# Core library + tests
cargo test -p swopp3_performance_model

# C ABI shared library (+ header regeneration if cbindgen is installed)
cargo build -p swopp3_performance_model_ffi --release
```

For the Python bindings and the plotting notebook, install the development
dependencies (the included dev container does this automatically):

```bash
pip install -r requirements-dev.txt

# Build a Python wheel
cd py && maturin build --release
```

## Acknowledgements

Developed by RISE Research Institutes of Sweden within the
[Joint Industry Project on Weather Routing and Speed Optimization](https://www.ri.se/en/maritime/project/joint-industry-project-on-weather-routing-and-speed-optimization).

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE)
and [`NOTICE`](NOTICE). If you use this model in published work, please cite it;
see [`CITATION.cff`](CITATION.cff).
