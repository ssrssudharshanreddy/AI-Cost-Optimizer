"""
visualizer.py
=============
AI-Based Delivery Route Cost Optimizer — Visualization Engine
BTech CSE Major Project

Generates:
1. Route map plot (delivery points + optimal path)
2. Cost contour plot (C(x,y) for fixed z)
3. Gradient descent visualization on cost surface
4. Newton's method convergence plot
5. Cost comparison bar chart (all routes)
6. Constraint boundary visualization
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend for Flask
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import FancyArrowPatch
import os
import io
import base64

from math_engine import (
    nonlinear_cost, newtons_method_optimize,
    gradient_vector, cost_function
)
from optimizer import compute_cost_surface, compute_yz_surface


PLOT_DIR = os.path.join(os.path.dirname(__file__), 'static', 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

STYLE = {
    "optimal": "#2ecc71",
    "suboptimal": "#e74c3c",
    "greedy": "#f39c12",
    "depot": "#8e44ad",
    "bg": "#1a1a2e",
    "grid": "#2d2d44",
    "text": "#ecf0f1"
}


def _save_and_encode(fig, filename):
    """Save figure to file and return base64-encoded PNG for Flask."""
    path = os.path.join(PLOT_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)

    with open(path, 'rb') as f:
        encoded = base64.b64encode(f.read()).decode('utf-8')
    return encoded, path


# ─────────────────────────────────────────────
#  PLOT 1: ROUTE MAP
# ─────────────────────────────────────────────

def plot_route_map(locations, optimal_result, greedy_result=None):
    """
    Scatter plot of delivery locations with the optimal route drawn
    as connected arrows. Depot highlighted in purple.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor(STYLE["bg"])
    ax.set_facecolor(STYLE["bg"])

    keys = list(locations.keys())
    coords = list(locations.values())
    lats = [c[0] for c in coords]
    lons = [c[1] for c in coords]

    # Plot all locations
    ax.scatter(lons, lats, s=120, c=STYLE["optimal"], zorder=5,
               edgecolors='white', linewidth=1.5, label='Delivery Points')
    ax.scatter(lons[0], lats[0], s=200, c=STYLE["depot"], zorder=6,
               marker='*', edgecolors='white', linewidth=1.5, label='Depot')

    # Label locations
    for i, (lat, lon) in enumerate(coords):
        ax.annotate(keys[i], (lon, lat),
                    textcoords="offset points", xytext=(8, 5),
                    color=STYLE["text"], fontsize=9, fontweight='bold')

    # Draw optimal route
    opt_indices = optimal_result.get("route_indices", list(range(len(keys))))
    for k in range(len(opt_indices) - 1):
        i, j = opt_indices[k], opt_indices[k+1]
        ax.annotate("",
                    xy=(lons[j], lats[j]),
                    xytext=(lons[i], lats[i]),
                    arrowprops=dict(arrowstyle="-|>",
                                   color=STYLE["optimal"],
                                   lw=2.0,
                                   connectionstyle="arc3,rad=0.1"))

    cost_val = optimal_result.get("cost", "N/A")
    dist_val = optimal_result.get("distance_km", "N/A")
    ax.set_title(f'Optimal Delivery Route\nCost: ₹{cost_val}  |  Distance: {dist_val} km',
                 color=STYLE["text"], fontsize=13, pad=15)
    ax.set_xlabel('Longitude', color=STYLE["text"])
    ax.set_ylabel('Latitude', color=STYLE["text"])
    ax.tick_params(colors=STYLE["text"])
    ax.grid(True, color=STYLE["grid"], alpha=0.4)
    ax.legend(facecolor=STYLE["bg"], labelcolor=STYLE["text"], fontsize=9)

    return _save_and_encode(fig, "route_map.png")


# ─────────────────────────────────────────────
#  PLOT 2: COST CONTOUR (x-y plane, fixed z)
# ─────────────────────────────────────────────

def plot_cost_contour(a=1.5, b=2.0, c=3.0, z_fixed=2.0,
                       y_max=50.0, optimal_point=None):
    """
    Contour plot of C(x, y) = a·x + b·y + c·z_fixed
    Shows level curves (isocost lines), constraint boundary y=y_max,
    and the gradient direction ∇C = [a, b].

    Academic note: For a linear function, contours are parallel straight
    lines. The optimal point lies on the constraint boundary (corner solution).
    """
    X, Y, Z_cost = compute_cost_surface(a, b, c, z_fixed=z_fixed)

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor(STYLE["bg"])
    ax.set_facecolor(STYLE["bg"])

    # Filled contour
    cf = ax.contourf(X, Y, Z_cost, levels=20, cmap='plasma', alpha=0.85)
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label('Cost C(x, y)', color=STYLE["text"])
    cbar.ax.yaxis.set_tick_params(color=STYLE["text"])
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=STYLE["text"])

    # Contour lines
    cs = ax.contour(X, Y, Z_cost, levels=12, colors='white', alpha=0.3, linewidths=0.7)
    ax.clabel(cs, inline=True, fontsize=7, colors='white', fmt='%.0f')

    # Fuel constraint boundary: y = y_max
    ax.axhline(y=y_max, color='#e74c3c', lw=2, linestyle='--',
               label=f'Fuel Constraint y ≤ {y_max} L')
    ax.fill_between([0, 100], [y_max, y_max], [60, 60],
                    alpha=0.2, color='red', label='Infeasible Region')

    # Gradient arrow (direction of steepest ascent)
    gx, gy = a, b
    norm = np.sqrt(gx**2 + gy**2)
    ax.annotate("",
                xy=(50 + 10*gx/norm, 30 + 10*gy/norm),
                xytext=(50, 30),
                arrowprops=dict(arrowstyle="-|>", color='yellow', lw=2))
    ax.text(50 + 10*gx/norm + 1, 30 + 10*gy/norm,
            '∇C = [a, b]', color='yellow', fontsize=9)

    # Optimal point
    if optimal_point:
        ax.scatter([optimal_point[0]], [optimal_point[1]],
                   s=200, c='lime', zorder=10, marker='*',
                   edgecolors='white', label='Optimal Point')

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.set_title(f'Cost Contour C(x,y) = {a}x + {b}y + {c}·{z_fixed}\n'
                 f'Gradient ∇C = [{a}, {b}] (direction of cost increase)',
                 color=STYLE["text"], fontsize=11)
    ax.set_xlabel('Distance x (km)', color=STYLE["text"])
    ax.set_ylabel('Fuel y (litres)', color=STYLE["text"])
    ax.tick_params(colors=STYLE["text"])
    ax.grid(True, color=STYLE["grid"], alpha=0.3)
    ax.legend(facecolor=STYLE["bg"], labelcolor=STYLE["text"], fontsize=9)

    return _save_and_encode(fig, "cost_contour.png")


# ─────────────────────────────────────────────
#  PLOT 3: NEWTON'S METHOD CONVERGENCE
# ─────────────────────────────────────────────

def plot_newtons_convergence(a=1.5, b=2.0, c=3.0):
    """
    Visualize Newton's method iterates for minimizing C_nl(x,y,z) = ax²+by²+cz².
    Projects 3D iterates onto the x-y plane and shows cost vs iteration.

    Newton's method converges quadratically for this strongly convex function.
    """
    x0 = [80.0, 55.0, 7.0]
    x_opt, history = newtons_method_optimize(x0, a, b, c)

    costs = [nonlinear_cost(h, a, b, c) for h in history]
    x_vals = [h[0] for h in history]
    y_vals = [h[1] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(STYLE["bg"])

    # Left: x-y projection of iterates
    ax1 = axes[0]
    ax1.set_facecolor(STYLE["bg"])

    # Background cost surface slice
    xx = np.linspace(0, 90, 80)
    yy = np.linspace(0, 60, 80)
    XX, YY = np.meshgrid(xx, yy)
    ZZ = a * XX**2 + b * YY**2 + c * 0  # z=0 slice
    cf = ax1.contourf(XX, YY, ZZ, levels=20, cmap='inferno', alpha=0.7)

    # Newton path
    ax1.plot(x_vals, y_vals, 'o-', color='cyan', markersize=8,
             linewidth=2, label='Newton iterates', zorder=5)
    for k, (xi, yi) in enumerate(zip(x_vals, y_vals)):
        ax1.annotate(f'k={k}', (xi, yi),
                     textcoords="offset points", xytext=(5, 5),
                     color='white', fontsize=8)
    ax1.scatter([x_opt[0]], [x_opt[1]], s=200, c='lime',
                marker='*', zorder=10, label=f'Optimum ({x_opt[0]:.2f}, {x_opt[1]:.2f})')
    ax1.set_title("Newton's Method — Trajectory on C_nl(x,y) Contours",
                  color=STYLE["text"], fontsize=10)
    ax1.set_xlabel('x (distance)', color=STYLE["text"])
    ax1.set_ylabel('y (fuel)', color=STYLE["text"])
    ax1.tick_params(colors=STYLE["text"])
    ax1.grid(True, color=STYLE["grid"], alpha=0.3)
    ax1.legend(facecolor=STYLE["bg"], labelcolor=STYLE["text"], fontsize=8)

    # Right: cost vs iteration
    ax2 = axes[1]
    ax2.set_facecolor(STYLE["bg"])
    ax2.plot(range(len(costs)), costs, 'o-', color=STYLE["optimal"],
             markersize=8, linewidth=2.5)
    ax2.set_yscale('log')
    ax2.set_title("Newton's Method — Cost vs Iteration (Log Scale)\nQuadratic Convergence",
                  color=STYLE["text"], fontsize=10)
    ax2.set_xlabel('Iteration k', color=STYLE["text"])
    ax2.set_ylabel('C_nl(x_k)', color=STYLE["text"])
    ax2.tick_params(colors=STYLE["text"])
    ax2.grid(True, color=STYLE["grid"], alpha=0.4, which='both')

    plt.tight_layout()
    return _save_and_encode(fig, "newton_convergence.png")


# ─────────────────────────────────────────────
#  PLOT 4: ROUTE COST COMPARISON
# ─────────────────────────────────────────────

def plot_route_comparison(all_routes):
    """
    Bar chart comparing cost of all enumerated routes,
    highlighting the optimal (minimum cost) feasible route.
    Infeasible routes shown in red.
    """
    if not all_routes:
        return None, None

    costs = [r["cost"] for r in all_routes]
    feasible = [r.get("feasible", True) for r in all_routes]
    colors = [STYLE["optimal"] if f else STYLE["suboptimal"] for f in feasible]

    # Sort by cost for cleaner display
    sorted_data = sorted(zip(costs, colors, feasible), key=lambda t: t[0])

    # Guard: sorted_data could be empty if all_routes was non-empty but somehow yielded nothing
    if not sorted_data:
        return None, None

    s_costs, s_colors, s_feas = zip(*sorted_data)

    fig, ax = plt.subplots(figsize=(max(8, len(all_routes)), 5))
    fig.patch.set_facecolor(STYLE["bg"])
    ax.set_facecolor(STYLE["bg"])

    bars = ax.bar(range(len(s_costs)), s_costs,
                  color=s_colors, edgecolor='white', linewidth=0.5)

    # Highlight minimum feasible route (guard against all-infeasible)
    feasible_costs = [c for c, f in zip(s_costs, s_feas) if f]
    if feasible_costs:
        min_cost = min(feasible_costs)
        # Use index-based search to avoid float equality issues
        min_idx = next(i for i, (c, f) in enumerate(zip(s_costs, s_feas))
                       if f and abs(c - min_cost) < 1e-9)
        bars[min_idx].set_edgecolor('yellow')
        bars[min_idx].set_linewidth(3)
        title_color = STYLE["text"]
        title_str = ('Cost Comparison Across All Route Permutations\n'
                     'Green = Feasible | Red = Constraint Violated | ★ = Optimal')
    else:
        title_color = '#e74c3c'
        title_str = 'No Feasible Routes Found — All Routes Violate Constraints'

    ax.set_title(title_str, color=title_color, fontsize=11)
    ax.set_xlabel('Route (sorted by cost)', color=STYLE["text"])
    ax.set_ylabel('Total Cost C(x,y,z)', color=STYLE["text"])
    ax.tick_params(colors=STYLE["text"])
    ax.grid(True, axis='y', color=STYLE["grid"], alpha=0.4)

    # Legend patches
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=STYLE["optimal"], label='Feasible Route'),
                       Patch(facecolor=STYLE["suboptimal"], label='Infeasible Route')]
    ax.legend(handles=legend_elements, facecolor=STYLE["bg"],
              labelcolor=STYLE["text"], fontsize=9)

    plt.tight_layout()
    return _save_and_encode(fig, "route_comparison.png")


# ─────────────────────────────────────────────
#  PLOT 5: Y-Z CONSTRAINT PLANE
# ─────────────────────────────────────────────

def plot_constraint_surface(a=1.5, b=2.0, c=3.0,
                             x_fixed=50.0, y_max=50.0, z_max=8.0,
                             optimal_yz=None):
    """
    3D surface plot of C(x_fixed, y, z) = const + b·y + c·z
    with the feasible region bounded by y ≤ y_max, z ≤ z_max.

    Demonstrates the geometric intuition of Lagrange multipliers:
    the optimal solution lies at the corner of the feasible region
    where the cost level curve is tangent to the constraint boundary.
    """
    from mpl_toolkits.mplot3d import Axes3D

    Y, Z, C_surface = compute_yz_surface(a, b, c, x_fixed)

    fig = plt.figure(figsize=(11, 7))
    fig.patch.set_facecolor(STYLE["bg"])
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor(STYLE["bg"])

    surf = ax.plot_surface(Y, Z, C_surface, cmap='viridis',
                            alpha=0.75, edgecolor='none')
    fig.colorbar(surf, ax=ax, shrink=0.5, label='Cost C(x₀,y,z)')

    # Constraint planes
    y_vals_line = np.linspace(0, 60, 30)
    z_vals_line = np.linspace(0, 10, 30)

    # y = y_max plane
    ax.plot([y_max]*30, z_vals_line,
            a*x_fixed + b*y_max + c*z_vals_line,
            'r-', lw=2, label=f'y = y_max = {y_max}')

    # z = z_max plane
    ax.plot(y_vals_line, [z_max]*30,
            a*x_fixed + b*y_vals_line + c*z_max,
            'b-', lw=2, label=f'z = z_max = {z_max}')

    if optimal_yz:
        y_opt, z_opt = optimal_yz
        c_opt = a*x_fixed + b*y_opt + c*z_opt
        ax.scatter([y_opt], [z_opt], [c_opt],
                   s=200, c='yellow', marker='*', zorder=10,
                   label=f'Optimal ({y_opt:.1f}, {z_opt:.1f})')

    ax.set_xlabel('Fuel y (L)', color=STYLE["text"])
    ax.set_ylabel('Time z (h)', color=STYLE["text"])
    ax.set_zlabel('Cost', color=STYLE["text"])
    ax.set_title(f'Cost Surface C({x_fixed}, y, z) with Constraint Boundaries\n'
                 f'Feasible Region: y ≤ {y_max}, z ≤ {z_max}',
                 color=STYLE["text"], fontsize=10, pad=15)
    ax.tick_params(colors=STYLE["text"])
    ax.legend(facecolor=STYLE["bg"], labelcolor=STYLE["text"], fontsize=8, loc='upper left')

    plt.tight_layout()
    return _save_and_encode(fig, "constraint_surface.png")


# ─────────────────────────────────────────────
#  MASTER: GENERATE ALL PLOTS
# ─────────────────────────────────────────────

def generate_all_plots(
    locations,
    optimization_result,
    a=1.5,
    b=2.0,
    c=3.0,
    y_max=50.0,
    z_max=8.0,
    fuel_efficiency=None,
    avg_speed=None,
):
    """
    Generate all visualization plots and return base64-encoded images.
    Called by Flask route handler.

    The extra ``fuel_efficiency`` and ``avg_speed`` parameters are accepted
    for symmetry with ``run_full_optimization``; they are not currently used
    by any plot but are included so that callers may forward ``**DEFAULT_PARAMS``
    without causing a ``TypeError``.
    """
    plots = {}

    opt = optimization_result["optimal_result"]
    all_routes = optimization_result.get("all_routes", [])

    # Plot 1: Route map
    enc, _ = plot_route_map(locations, opt,
                             optimization_result.get("greedy_result"))
    plots["route_map"] = enc

    # Plot 2: Cost contour
    opt_point = (opt["distance_km"], opt["fuel_litres"])
    enc, _ = plot_cost_contour(a, b, c,
                                z_fixed=opt["time_hours"],
                                y_max=y_max,
                                optimal_point=opt_point)
    plots["cost_contour"] = enc

    # Plot 3: Newton convergence
    enc, _ = plot_newtons_convergence(a, b, c)
    plots["newton_convergence"] = enc

    # Plot 4: Route comparison
    if all_routes:
        enc, _ = plot_route_comparison(all_routes)
        plots["route_comparison"] = enc

    # Plot 5: Constraint surface
    enc, _ = plot_constraint_surface(
        a, b, c, x_fixed=opt["distance_km"],
        y_max=y_max, z_max=z_max,
        optimal_yz=(opt["fuel_litres"], opt["time_hours"]))
    plots["constraint_surface"] = enc

    return plots