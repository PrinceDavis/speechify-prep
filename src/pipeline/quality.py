"""4. Measure the original standardized mono clip before changing its gain."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Limits:
    min_seconds: float = 0.25
    max_seconds: float = 30
    min_rms: float = 0.005
    max_silence: float = 1.0
    max_clipping: float = 0.01
    max_zcr: float = 0.45
    quiet: float = 0.001


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def longest_silence(x, threshold):
    # The two sentinels close runs touching the start or end.
    edges = np.flatnonzero(np.diff(np.r_[False, np.abs(x) <= threshold, False]))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def measure(x, rate, quiet=0.001):
    if rate <= 0 or x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Invalid mono samples or rate")
    nonzero = x[x != 0]
    crossings = np.count_nonzero(np.diff(np.signbit(nonzero)))
    return dict(seconds=len(x)/rate, rms=rms(x), silence=longest_silence(x, quiet)/rate,
                clipping=float(np.mean(np.abs(x) >= 0.999)), zcr=crossings/max(1, len(x)-1))


def rejection_reasons(x, rate, limits=Limits()):
    try:
        m = measure(x, rate, limits.quiet)
    except ValueError:
        return ["invalid_audio"]
    checks = {
        "duration": not limits.min_seconds <= m["seconds"] <= limits.max_seconds,
        "low_rms": m["rms"] < limits.min_rms,
        "long_silence": m["silence"] > limits.max_silence,
        "clipping": m["clipping"] > limits.max_clipping,
        "high_zcr": m["zcr"] > limits.max_zcr,
    }
    return [name for name, failed in checks.items() if failed]
