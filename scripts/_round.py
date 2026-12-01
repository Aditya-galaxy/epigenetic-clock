"""Round floats before serialising, so committed results do not churn between runs.

Rerunning either analysis changed every number in the output JSON at the fifteenth decimal.
That is BLAS summation order, not a change in any result, but it makes every rerun a diff and
buries a real change in noise if one ever appears.

Twelve significant figures is far more than these estimates carry and still well inside float64,
so nothing is lost. The honest precision of an age-acceleration difference from 89 people is
about two decimals; this is not an attempt to express that, only to stop the last three bits
from rewriting the file.
"""
import math


def clean(obj, sig=12):
    """Recursively round every float in a JSON-able structure to `sig` significant figures."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return obj
        return float(f"%.{sig}g" % obj)
    if isinstance(obj, dict):
        return {k: clean(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v, sig) for v in obj]
    return obj
