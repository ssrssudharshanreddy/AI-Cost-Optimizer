import pytest
from optimizer import run_full_optimization
from math_engine import generate_math_report

SAMPLE = {
    "Depot": (0, 0),
    "Customer": (1, 1),
}

PARAMS = {
    "a": 1.0,
    "b": 2.0,
    "c": 3.0,
    "y_max": 10.0,
    "z_max": 10.0,
    "fuel_efficiency": 10.0,
    "avg_speed": 10.0,
}


def test_run_full_optimization_basic():
    result = run_full_optimization(SAMPLE, **PARAMS)
    assert "optimal_result" in result
    opt = result["optimal_result"]
    assert opt["distance_km"] >= 0
    assert opt["cost"] >= 0


def test_generate_math_report_invalid_params():
    with pytest.raises(ValueError):
        generate_math_report(1, 2, 3, a=-1)
    with pytest.raises(ValueError):
        generate_math_report('x', 2, 3)
