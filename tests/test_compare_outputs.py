import numpy as np

from python.compare_outputs import error_report


def test_error_report_exact() -> None:
    x = np.array([1.0, 2.0], dtype=np.float32)
    report = error_report(x, x.copy())
    assert report["max_abs"] == 0.0
    assert report["max_rel"] == 0.0
