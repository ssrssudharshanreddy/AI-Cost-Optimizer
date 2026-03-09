"""
math_engine.py
==============
AI-Based Delivery Route Cost Optimizer — Mathematical Core
BTech CSE Major Project

MATHEMATICAL MODEL
------------------
Objective Function (3-variable cost function):
    C(x, y, z) = a·x + b·y + c·z

Where:
    x = distance traveled (km)
    y = fuel consumed (litres)
    z = delivery time (hours)
    a = cost per km (distance weight coefficient)
    b = cost per litre of fuel (fuel weight coefficient)
    c = cost per hour (time penalty coefficient)

Constraints:
    g1(y) = y - y_max ≤ 0   [fuel constraint]
    g2(z) = z - z_max ≤ 0   [time constraint]

Gradient Vector:
    ∇C(x,y,z) = [∂C/∂x, ∂C/∂y, ∂C/∂z] = [a, b, c]

Hessian Matrix (second-order behaviour):
    H = [[∂²C/∂x², ∂²C/∂x∂y, ∂²C/∂x∂z],
         [∂²C/∂y∂x, ∂²C/∂y², ∂²C/∂y∂z],
         [∂²C/∂z∂x, ∂²C/∂z∂y, ∂²C/∂z²]]
      = [[0, 0, 0],
         [0, 0, 0],
         [0, 0, 0]]  (linear function → flat Hessian)

Lagrangian (for constrained optimization):
    L(x, y, z, λ1, λ2) = C(x,y,z) + λ1·(y - y_max) + λ2·(z - z_max)

KKT Conditions:
    ∂L/∂x = a = 0             → a must vanish at optimal point
    ∂L/∂y = b + λ1 = 0       → λ1 = -b
    ∂L/∂z = c + λ2 = 0       → λ2 = -c
    λ1·(y - y_max) = 0        (complementary slackness)
    λ2·(z - z_max) = 0        (complementary slackness)

Newton's Method for Nonlinear Extension:
    x_{n+1} = x_n - [H(x_n)]^{-1} · ∇C(x_n)
"""

import numpy as np
from scipy.optimize import minimize, approx_fprime
import itertools


# ─────────────────────────────────────────────
#  SECTION 1: COST FUNCTION & DERIVATIVES
# ─────────────────────────────────────────────

def cost_function(params, a=1.5, b=2.0, c=3.0):
    """
    Compute C(x, y, z) = a·x + b·y + c·z

    Parameters
    ----------
    params : array-like [x, y, z]
    a, b, c : cost coefficients

    Returns
    -------
    float : total cost
    """
    x, y, z = params
    return a * x + b * y + c * z


def partial_derivative_x(params, a=1.5, b=2.0, c=3.0):
    """
    ∂C/∂x = a
    Rate of change of cost with respect to distance.
    A constant for a linear cost function.
    """
    return a


def partial_derivative_y(params, a=1.5, b=2.0, c=3.0):
    """
    ∂C/∂y = b
    Rate of change of cost with respect to fuel consumption.
    """
    return b


def partial_derivative_z(params, a=1.5, b=2.0, c=3.0):
    """
    ∂C/∂z = c
    Rate of change of cost with respect to delivery time.
    """
    return c


def gradient_vector(params, a=1.5, b=2.0, c=3.0):
    """
    ∇C(x,y,z) = [∂C/∂x, ∂C/∂y, ∂C/∂z] = [a, b, c]

    The gradient always points in the direction of steepest ascent
    of the cost surface. Minimization moves OPPOSITE to gradient.

    Returns
    -------
    np.ndarray : [a, b, c]
    """
    return np.array([a, b, c], dtype=float)


def hessian_matrix(params, a=1.5, b=2.0, c=3.0, eps=1e-5):
    """
    Hessian H_ij = ∂²C / ∂x_i ∂x_j

    For a linear C(x,y,z) = ax+by+cz:
        All first-order partial derivatives are constants (a, b, c).
        Therefore ALL second-order partial derivatives are exactly 0.
        H = 0₃ₓ₃  (analytical result)

    For a nonlinear extension C_nl = a·x² + b·y² + c·z²:
        H_nl = diag(2a, 2b, 2c)  (also analytical)

    NOTE: Numerical finite-difference computation of H for a linear
    function introduces floating-point noise (~1e-4), giving the false
    impression of mixed-sign eigenvalues. We therefore return the exact
    analytical Hessian for the linear cost function used in this project.
    """
    # Analytical Hessian for C(x,y,z) = ax + by + cz is exactly zero.
    # All second partial derivatives of a linear function vanish.
    return np.zeros((len(params), len(params)), dtype=float)


# ─────────────────────────────────────────────
#  SECTION 2: LAGRANGE MULTIPLIER ANALYSIS
# ─────────────────────────────────────────────

def lagrangian(params, lambdas, y_max, z_max, a=1.5, b=2.0, c=3.0):
    """
    L(x, y, z, λ1, λ2) = C(x,y,z) + λ1·(y - y_max) + λ2·(z - z_max)

    KKT stationarity conditions at optimum:
        ∂L/∂x = a        = 0  → impossible unless a=0
        ∂L/∂y = b + λ1   = 0  → λ1 = -b
        ∂L/∂z = c + λ2   = 0  → λ2 = -c

    This tells us the shadow price (λ) of relaxing each constraint by 1 unit.
    λ1 = -b means if y_max increases by 1 litre, cost falls by b.
    λ2 = -c means if z_max increases by 1 hour, cost falls by c.
    """
    x, y, z = params
    lam1, lam2 = lambdas
    C = cost_function(params, a, b, c)
    g1 = y - y_max   # fuel constraint violation
    g2 = z - z_max   # time constraint violation
    return C + lam1 * g1 + lam2 * g2


def kkt_multipliers(b=2.0, c=3.0):
    """
    From KKT stationarity: λ1 = -b, λ2 = -c
    These are the Lagrange multipliers at the optimal constrained solution.

    Economic interpretation:
      λ1 = shadow price of fuel constraint
      λ2 = shadow price of time constraint
    """
    lam1 = -b
    lam2 = -c
    return {"lambda1 (fuel shadow price)": lam1,
            "lambda2 (time shadow price)": lam2}


# ─────────────────────────────────────────────
#  SECTION 3: NEWTON'S METHOD (NONLINEAR EXT.)
# ─────────────────────────────────────────────

def nonlinear_cost(params, a=1.5, b=2.0, c=3.0):
    """
    Nonlinear extension for demonstration of Newton's method:
    C_nl(x,y,z) = a·x² + b·y² + c·z²

    Gradient: ∇C_nl = [2ax, 2by, 2cz]
    Hessian:  H = diag(2a, 2b, 2c)

    Newton step: x_{k+1} = x_k - H^{-1} · ∇C_nl(x_k)
    For this function the minimum is trivially at (0,0,0), but
    combined with constraints it demonstrates the method correctly.
    """
    x, y, z = params
    return a * x**2 + b * y**2 + c * z**2


def newtons_method_optimize(x0, a=1.5, b=2.0, c=3.0, tol=1e-8, max_iter=100):
    """
    Newton's Method for unconstrained minimization of C_nl.

    Algorithm:
        1. Compute gradient ∇C at x_k
        2. Compute Hessian H at x_k
        3. Solve H · d = -∇C  for search direction d
        4. Update: x_{k+1} = x_k + d
        5. Repeat until ||∇C|| < tol

    Returns list of iterates for convergence visualization.
    """
    x = np.array(x0, dtype=float)
    history = [x.copy()]

    for iteration in range(max_iter):
        # Gradient: [2ax, 2by, 2cz]
        grad = np.array([2*a*x[0], 2*b*x[1], 2*c*x[2]])

        # Hessian: diag(2a, 2b, 2c)
        H = np.diag([2*a, 2*b, 2*c])

        # Check convergence
        if np.linalg.norm(grad) < tol:
            break

        # Newton step: d = -H^{-1} · grad
        try:
            d = -np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break

        x = x + d
        history.append(x.copy())

    return x, history


# ─────────────────────────────────────────────
#  SECTION 4: EXTREME POINTS ANALYSIS
# ─────────────────────────────────────────────

def classify_critical_point(hessian, zero_tol=1e-6):
    """
    Second-Order Conditions for extrema classification:

    For a critical point where ∇C = 0:
      - If H is positive definite  → LOCAL MINIMUM
      - If H is negative definite  → LOCAL MAXIMUM
      - If all |eigenvalues| < tol → DEGENERATE (linear/flat function)
      - If H has mixed eigenvalues → SADDLE POINT

    Positive definiteness check: all leading principal minors > 0
    (Sylvester's Criterion)

    For linear C(x,y,z): H = 0, no isolated critical points exist.
    For C_nl(x,y,z) = ax²+by²+cz²:
        eigenvalues = [2a, 2b, 2c] > 0 → global minimum at origin.

    NOTE: zero_tol guards against floating-point noise misclassifying
    a zero Hessian as a saddle point.
    """
    eigenvalues = np.linalg.eigvals(hessian)

    # Check if all eigenvalues are effectively zero (degenerate / linear function)
    if np.all(np.abs(eigenvalues) < zero_tol):
        return "DEGENERATE — linear function, no isolated critical point", eigenvalues

    if np.all(eigenvalues > zero_tol):
        return "LOCAL MINIMUM (H positive definite)", eigenvalues
    elif np.all(eigenvalues < -zero_tol):
        return "LOCAL MAXIMUM (H negative definite)", eigenvalues
    else:
        return "SADDLE POINT (H indefinite)", eigenvalues


# ─────────────────────────────────────────────
#  SECTION 5: ROUTE DISTANCE & FUEL MODEL
# ─────────────────────────────────────────────

def euclidean_distance(p1, p2):
    """Euclidean distance between two (lat, lon) points (approx. in km)."""
    R = 6371  # Earth radius km
    lat1, lon1 = np.radians(p1)
    lat2, lon2 = np.radians(p2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a_val = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a_val))


def total_route_distance(route, locations):
    """
    Compute total distance for a given route (permutation of location indices).
    route: list of indices into locations dict
    """
    dist = 0.0
    coords = list(locations.values())
    route = list(route)
    for i in range(len(route) - 1):
        dist += euclidean_distance(coords[route[i]], coords[route[i+1]])
    return dist


def estimate_fuel(distance_km, fuel_efficiency=10.0):
    """
    Simple fuel model: y = distance / fuel_efficiency
    fuel_efficiency in km/litre
    """
    return distance_km / fuel_efficiency


def estimate_time(distance_km, avg_speed=40.0):
    """
    Simple time model: z = distance / avg_speed
    avg_speed in km/h
    """
    return distance_km / avg_speed


# ─────────────────────────────────────────────
#  SECTION 6: FULL MATHEMATICAL REPORT
# ─────────────────────────────────────────────

def generate_math_report(x, y, z, a=1.5, b=2.0, c=3.0,
                          y_max=50.0, z_max=8.0):
    """
    Returns a structured mathematical analysis dictionary for a given
    route solution (x=distance, y=fuel, z=time).

    Parameters ``a``, ``b``, ``c``, ``y_max`` and ``z_max`` are expected to be
    positive numbers; any violation raises :class:`ValueError` so that callers
    (e.g. Flask endpoints) receive a clear message instead of computing
    nonsensical derivatives.
    """
    # Ensure x, y, z are floats
    try:
        x = float(x)
        y = float(y)
        z = float(z)
    except Exception:
        raise ValueError("x, y, and z must be numeric values")

    # Validate numeric inputs
    for name, val in [
        ("a", a), ("b", b), ("c", c),
        ("y_max", y_max), ("z_max", z_max),
    ]:
        try:
            v = float(val)
        except Exception:
            raise ValueError(f"{name} must be a number")
        if v <= 0:
            raise ValueError(f"{name} must be > 0 (got {v})")

    params = [x, y, z]

    cost = cost_function(params, a, b, c)
    grad = gradient_vector(params, a, b, c)
    H = hessian_matrix(params, a, b, c)
    classification, eigvals = classify_critical_point(H)
    multipliers = kkt_multipliers(b, c)

    report = {
        "input": {"x (km)": round(x, 4),
                  "y (litres)": round(y, 4),
                  "z (hours)": round(z, 4)},
        "coefficients": {"a": a, "b": b, "c": c},
        "cost C(x,y,z)": round(cost, 4),
        "gradient ∇C": grad.tolist(),
        "hessian H": H.tolist(),
        "hessian classification": classification,
        "hessian eigenvalues": eigvals.tolist(),
        "constraints": {
            "y_max": y_max,
            "z_max": z_max,
            "fuel feasible": bool(y <= y_max),
            "time feasible": bool(z <= z_max)
        },
        "lagrange multipliers (KKT)": multipliers,
        "lagrangian value": lagrangian(params, [multipliers["lambda1 (fuel shadow price)"],
                                                 multipliers["lambda2 (time shadow price)"]],
                                        y_max, z_max, a, b, c)
    }
    return report