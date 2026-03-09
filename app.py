"""
app.py
======
AI-Based Delivery Route Cost Optimizer — Flask Backend
BTech CSE Major Project

REST API Endpoints:
    GET  /               → Main dashboard (HTML)
    POST /optimize       → Run full optimization pipeline
    GET  /math-report    → Detailed mathematical analysis
    GET  /demo           → Auto-demo with sample data
    GET  /api/health     → Health check

Usage:
    python app.py
    Visit http://localhost:5000
"""

from flask import Flask, request, jsonify, send_from_directory
# ``DefaultJSONProvider`` was introduced in Flask 2.2/3.x. For older
# releases we fall back to the legacy JSONEncoder class so that the
# custom provider still works.
try:
    from flask.json.provider import DefaultJSONProvider
except ImportError:  # pragma: no cover - older Flask
    from flask.json import JSONEncoder as DefaultJSONProvider

import json
import os
import traceback
import numpy as np

from optimizer import run_full_optimization
from visualizer import generate_all_plots
from math_engine import (
    cost_function, gradient_vector, hessian_matrix,
    kkt_multipliers, newtons_method_optimize, classify_critical_point,
    generate_math_report
)


class NumpyJSONProvider(DefaultJSONProvider):
    """
    Custom JSON provider that handles NumPy types Flask cannot serialize by default.
    Registered as the app's json_provider_class (Flask >= 2.2 / 3.x API).

    Handles:
      numpy.bool_    → bool
      numpy.integer  → int
      numpy.floating → float
      numpy.ndarray  → list
    """
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

    def dumps(self, obj, **kwargs):
        # Preserve insertion order (sort_keys=False)
        kwargs.setdefault("sort_keys", False)
        return super().dumps(obj, **kwargs)


app = Flask(__name__)
app.json_provider_class = NumpyJSONProvider
app.json = NumpyJSONProvider(app)


@app.after_request
def add_cors_headers(response):
    """
    Allow local frontend clients (file://, Live Server, etc.) to call API routes.
    """
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

# ─────────────────────────────────────────────
#  SAMPLE DATA
# ─────────────────────────────────────────────

SAMPLE_LOCATIONS = {
    "Depot (Warehouse)":   (28.6139, 77.2090),   # New Delhi
    "Customer A":          (28.7041, 77.1025),   # Rohini
    "Customer B":          (28.5355, 77.3910),   # Noida
    "Customer C":          (28.4595, 77.0266),   # Gurugram
    "Customer D":          (28.6304, 77.3798),   # Ghaziabad
    "Customer E":          (28.5672, 77.3219),   # Faridabad
}

DEFAULT_PARAMS = {
    "a": 1.5,            # ₹ per km
    "b": 2.0,            # ₹ per litre
    "c": 3.0,            # ₹ per hour
    "y_max": 50.0,       # max fuel (litres)
    "z_max": 8.0,        # max time (hours)
    "fuel_efficiency": 12.0,  # km/litre
    "avg_speed": 35.0    # km/h (urban)
}


# ─────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


@app.route('/api/health')
def health():
    return jsonify({"status": "ok", "project": "AI Delivery Route Optimizer"})


@app.route('/optimize', methods=['POST'])
def optimize():
    """
    POST /optimize
    Body (JSON):
    {
        "locations": {"Name": [lat, lon], ...},
        "a": 1.5, "b": 2.0, "c": 3.0,
        "y_max": 50.0, "z_max": 8.0,
        "fuel_efficiency": 12.0, "avg_speed": 35.0
    }
    """
    try:
        data = request.get_json(force=True)

        # Parse locations — preserve insertion order (Python 3.7+)
        raw_locs = data.get("locations", SAMPLE_LOCATIONS)
        if not isinstance(raw_locs, dict):
            return jsonify({"error": "locations must be a JSON object {name: [lat, lon]}"}), 400

        locations = {}
        for name, coords in raw_locs.items():
            if not isinstance(coords, (list, tuple)) or len(coords) != 2:
                return jsonify({"error": f"Location '{name}' must have [lat, lon]"}), 400
            try:
                lat, lon = float(coords[0]), float(coords[1])
            except (TypeError, ValueError):
                return jsonify({"error": f"Location '{name}' has non-numeric coordinates"}), 400
            if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
                return jsonify({"error": f"Location '{name}' has out-of-range coordinates"}), 400
            locations[name] = (lat, lon)

        # Parse and validate parameters
        try:
            a    = float(data.get("a",    DEFAULT_PARAMS["a"]))
            b    = float(data.get("b",    DEFAULT_PARAMS["b"]))
            c    = float(data.get("c",    DEFAULT_PARAMS["c"]))
            y_max = float(data.get("y_max", DEFAULT_PARAMS["y_max"]))
            z_max = float(data.get("z_max", DEFAULT_PARAMS["z_max"]))
            fe   = float(data.get("fuel_efficiency", DEFAULT_PARAMS["fuel_efficiency"]))
            spd  = float(data.get("avg_speed",       DEFAULT_PARAMS["avg_speed"]))
        except (TypeError, ValueError) as e:
            return jsonify({"error": f"Invalid parameter value: {e}"}), 400

        if any(v <= 0 for v in [a, b, c, y_max, z_max, fe, spd]):
            return jsonify({"error": "All cost/constraint parameters must be > 0"}), 400

        if len(locations) < 2:
            return jsonify({"error": "At least 2 locations required"}), 400

        # ── Run optimization pipeline ──
        result = run_full_optimization(
            locations, a, b, c, y_max, z_max, fe, spd)

        # ── Generate visualizations ──
        plots = generate_all_plots(
            locations, result,
            a, b, c, y_max, z_max,
            fuel_efficiency=fe, avg_speed=spd,
        )
        result["plots"] = plots

        return jsonify(result)

    except Exception as e:
        return jsonify({
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500


@app.route('/demo')
def demo():
    """Auto-run with sample Delhi delivery data."""
    try:
        result = run_full_optimization(
            SAMPLE_LOCATIONS, **DEFAULT_PARAMS)
        plots = generate_all_plots(
            SAMPLE_LOCATIONS, result,
            DEFAULT_PARAMS["a"], DEFAULT_PARAMS["b"], DEFAULT_PARAMS["c"],
            DEFAULT_PARAMS["y_max"], DEFAULT_PARAMS["z_max"],
            fuel_efficiency=DEFAULT_PARAMS["fuel_efficiency"],
            avg_speed=DEFAULT_PARAMS["avg_speed"],
        )
        result["plots"] = plots
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/math-report', methods=['POST'])
def math_report_endpoint():
    """
    POST /math-report
    Body: {"x": 80.5, "y": 6.7, "z": 2.3, "a": 1.5, "b": 2.0, "c": 3.0,
           "y_max": 50, "z_max": 8}

    Returns detailed step-by-step mathematical analysis.
    """
    try:
        data = request.get_json(force=True)
        x = float(data.get("x", 80.5))
        y = float(data.get("y", 6.7))
        z = float(data.get("z", 2.3))
        a = float(data.get("a", 1.5))
        b = float(data.get("b", 2.0))
        c = float(data.get("c", 3.0))
        y_max = float(data.get("y_max", 50.0))
        z_max = float(data.get("z_max", 8.0))

        report = generate_math_report(x, y, z, a, b, c, y_max, z_max)

        # Add Newton's method analysis
        x_newton, history = newtons_method_optimize([x, y, z], a, b, c)
        report["newtons_method"] = {
            "initial_point": [x, y, z],
            "converged_to": x_newton.tolist(),
            "iterations": len(history),
            "history_x": [float(h[0]) for h in history],
            "history_y": [float(h[1]) for h in history],
            "history_z": [float(h[2]) for h in history]
        }

        # Add Hessian classification
        H = hessian_matrix([x, y, z], a, b, c)
        classification, eigvals = classify_critical_point(H)
        report["critical_point_analysis"] = {
            "hessian_classification": classification,
            "eigenvalues": eigvals.tolist(),
            "interpretation": (
                "The cost function C(x,y,z) = ax+by+cz is linear. "
                "Its Hessian is zero, meaning no isolated critical points "
                "exist in the unconstrained domain. Optimality is achieved "
                "at the constraint boundary (corner solution). This is a "
                "classic result in linear programming geometry."
            )
        }

        return jsonify(report)

    except ValueError as e:
        # Input validation issues should return 400, not 500.
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/static/plots/<path:filename>')
def serve_plot(filename):
    return send_from_directory('static/plots', filename)


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':
    os.makedirs('static/plots', exist_ok=True)
    print("\n" + "="*60)
    print("  AI-Based Delivery Route Cost Optimizer")
    print("  BTech CSE Major Project")
    print("  Flask Server starting on http://localhost:5000")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)