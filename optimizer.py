"""
optimizer.py
============
Route optimization pipeline for the AI-Based Delivery Route Cost Optimizer.

Provides:
- Brute-force route search (for small instance sizes)
- Greedy nearest-neighbor baseline
- SciPy-based constrained optimization for (fuel efficiency, speed)
- Helper surfaces used by visualizer.py
"""

import itertools
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from math_engine import (
    cost_function,
    euclidean_distance,
    estimate_fuel,
    estimate_time,
    generate_math_report,
    total_route_distance,
)


LocationMap = Dict[str, Tuple[float, float]]


def _round4(value: float) -> float:
    return round(float(value), 4)


def _route_metrics(
    route_indices: Sequence[int],
    location_keys: Sequence[str],
    locations: LocationMap,
    a: float,
    b: float,
    c: float,
    fuel_efficiency: float,
    avg_speed: float,
    y_max: float,
    z_max: float,
) -> dict:
    distance_km = float(total_route_distance(route_indices, locations))
    fuel_litres = float(estimate_fuel(distance_km, fuel_efficiency))
    time_hours = float(estimate_time(distance_km, avg_speed))
    cost = float(cost_function([distance_km, fuel_litres, time_hours], a, b, c))
    feasible = bool(fuel_litres <= y_max and time_hours <= z_max)

    return {
        "route_indices": list(route_indices),
        "route_keys": [location_keys[i] for i in route_indices],
        "distance_km": _round4(distance_km),
        "fuel_litres": _round4(fuel_litres),
        "time_hours": _round4(time_hours),
        "cost": _round4(cost),
        "feasible": feasible,
    }


def _build_round_trip(permutation: Sequence[int]) -> List[int]:
    # Depot is index 0. Route starts at depot, visits permutation, returns to depot.
    return [0, *permutation, 0]


def _nearest_neighbor_route(locations: LocationMap) -> List[int]:
    coords = list(locations.values())
    n = len(coords)
    if n <= 1:
        return [0]

    remaining = set(range(1, n))
    route = [0]
    current = 0

    while remaining:
        nxt = min(remaining, key=lambda j: float(euclidean_distance(coords[current], coords[j])))
        route.append(nxt)
        remaining.remove(nxt)
        current = nxt

    route.append(0)
    return route


def _bruteforce_routes(
    locations: LocationMap,
    a: float,
    b: float,
    c: float,
    y_max: float,
    z_max: float,
    fuel_efficiency: float,
    avg_speed: float,
    max_bruteforce_locations: int = 9,
) -> Tuple[List[dict], bool]:
    keys = list(locations.keys())
    n = len(keys)

    if n < 2:
        return [], False
    if n > max_bruteforce_locations:
        return [], True

    all_routes: List[dict] = []
    for perm in itertools.permutations(range(1, n)):
        route = _build_round_trip(perm)
        all_routes.append(
            _route_metrics(
                route,
                keys,
                locations,
                a,
                b,
                c,
                fuel_efficiency,
                avg_speed,
                y_max,
                z_max,
            )
        )
    return all_routes, False


def _pick_best_route(routes: Sequence[dict], fallback: dict) -> dict:
    if not routes:
        return fallback

    feasible_routes = [r for r in routes if r["feasible"]]
    if feasible_routes:
        return min(feasible_routes, key=lambda r: (r["cost"], r["distance_km"]))
    return min(routes, key=lambda r: (r["cost"], r["distance_km"]))


def _run_scipy_subproblem(
    distance_km: float,
    a: float,
    b: float,
    c: float,
    y_max: float,
    z_max: float,
    fuel_efficiency0: float,
    avg_speed0: float,
) -> dict:
    # Optimize (efficiency e, speed v) for fixed route distance x.
    # y = x/e, z = x/v, cost = a*x + b*y + c*z.
    def objective(xv: np.ndarray) -> float:
        e, v = xv
        if e <= 0 or v <= 0:
            return 1e12
        y = distance_km / e
        z = distance_km / v
        return float(a * distance_km + b * y + c * z)

    constraints = [
        {"type": "ineq", "fun": lambda xv: y_max - (distance_km / xv[0])},
        {"type": "ineq", "fun": lambda xv: z_max - (distance_km / xv[1])},
    ]
    bounds = [(5.0, 40.0), (10.0, 120.0)]
    x0 = np.array(
        [
            min(max(float(fuel_efficiency0), bounds[0][0]), bounds[0][1]),
            min(max(float(avg_speed0), bounds[1][0]), bounds[1][1]),
        ],
        dtype=float,
    )

    res = minimize(
        objective,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-9},
    )

    if not res.success:
        return {
            "x_distance_km": _round4(distance_km),
            "e_optimal_kml": None,
            "v_optimal_kmh": None,
            "y_optimal_litres": None,
            "z_optimal_hours": None,
            "cost_optimal": None,
            "scipy_success": False,
            "iterations": int(getattr(res, "nit", 0)),
            "scipy_message": str(res.message),
        }

    e_opt, v_opt = map(float, res.x)
    y_opt = distance_km / e_opt
    z_opt = distance_km / v_opt
    c_opt = objective(np.array([e_opt, v_opt], dtype=float))
    return {
        "x_distance_km": _round4(distance_km),
        "e_optimal_kml": _round4(e_opt),
        "v_optimal_kmh": _round4(v_opt),
        "y_optimal_litres": _round4(y_opt),
        "z_optimal_hours": _round4(z_opt),
        "cost_optimal": _round4(c_opt),
        "scipy_success": True,
        "iterations": int(getattr(res, "nit", 0)),
        "scipy_message": str(res.message),
    }


def compute_cost_surface(
    a: float = 1.5,
    b: float = 2.0,
    c: float = 3.0,
    z_fixed: float = 2.0,
    x_range: Tuple[float, float] = (0.0, 100.0),
    y_range: Tuple[float, float] = (0.0, 60.0),
    points: int = 120,
):
    x_vals = np.linspace(x_range[0], x_range[1], points)
    y_vals = np.linspace(y_range[0], y_range[1], points)
    X, Y = np.meshgrid(x_vals, y_vals)
    Z_cost = a * X + b * Y + c * float(z_fixed)
    return X, Y, Z_cost


def compute_yz_surface(
    a: float = 1.5,
    b: float = 2.0,
    c: float = 3.0,
    x_fixed: float = 50.0,
    y_range: Tuple[float, float] = (0.0, 60.0),
    z_range: Tuple[float, float] = (0.0, 10.0),
    points: int = 90,
):
    y_vals = np.linspace(y_range[0], y_range[1], points)
    z_vals = np.linspace(z_range[0], z_range[1], points)
    Y, Z = np.meshgrid(y_vals, z_vals)
    C_surface = a * float(x_fixed) + b * Y + c * Z
    return Y, Z, C_surface


def run_full_optimization(
    locations: LocationMap,
    a: float = 1.5,
    b: float = 2.0,
    c: float = 3.0,
    y_max: float = 50.0,
    z_max: float = 8.0,
    fuel_efficiency: float = 12.0,
    avg_speed: float = 35.0,
) -> dict:
    # Basic sanity checks on inputs to avoid silent failures later
    if not isinstance(locations, dict) or len(locations) < 2:
        raise ValueError("locations must be a dict with at least 2 entries")

    for name, val in [
        ("a", a), ("b", b), ("c", c),
        ("y_max", y_max), ("z_max", z_max),
        ("fuel_efficiency", fuel_efficiency), ("avg_speed", avg_speed),
    ]:
        try:
            v = float(val)
        except Exception:
            raise ValueError(f"{name} must be a number")
        if v <= 0:
            raise ValueError(f"{name} must be > 0 (got {v})")

    keys = list(locations.keys())

    all_routes, brute_force_skipped = _bruteforce_routes(
        locations,
        a,
        b,
        c,
        y_max,
        z_max,
        fuel_efficiency,
        avg_speed,
    )

    greedy_indices = _nearest_neighbor_route(locations)
    greedy_result = _route_metrics(
        greedy_indices,
        keys,
        locations,
        a,
        b,
        c,
        fuel_efficiency,
        avg_speed,
        y_max,
        z_max,
    )

    optimal_result = _pick_best_route(all_routes, greedy_result)
    scipy_result = _run_scipy_subproblem(
        optimal_result["distance_km"],
        a,
        b,
        c,
        y_max,
        z_max,
        fuel_efficiency,
        avg_speed,
    )
    math_report = generate_math_report(
        x=optimal_result["distance_km"],
        y=optimal_result["fuel_litres"],
        z=optimal_result["time_hours"],
        a=a,
        b=b,
        c=c,
        y_max=y_max,
        z_max=z_max,
    )

    return {
        "optimal_result": optimal_result,
        "greedy_result": greedy_result,
        "scipy_result": scipy_result,
        "math_report": math_report,
        "all_routes": all_routes,
        "total_routes_evaluated": len(all_routes),
        "bruteforce_skipped": brute_force_skipped,
        "metadata": {
            "num_locations": len(keys),
            "num_customers": len(keys) - 1,
            "assume_round_trip_to_depot": True,
            "fuel_efficiency_km_per_litre": _round4(fuel_efficiency),
            "avg_speed_km_per_hr": _round4(avg_speed),
        },
    }
