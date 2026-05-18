# 🚚 AI-Based Delivery Route Cost Optimizer

> **BTech CSE Major Project** — A full-stack web application that finds the minimum-cost delivery route using combinatorial search, greedy heuristics, and SciPy-based constrained optimization, backed by rigorous mathematical analysis (gradient vectors, Hessian matrices, KKT conditions, and Newton's Method).

---

## 📌 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Mathematical Foundation](#mathematical-foundation)
- [API Endpoints](#api-endpoints)
- [Getting Started](#getting-started)
- [Demo](#demo)
- [Configuration Parameters](#configuration-parameters)
- [Sample Data](#sample-data)
- [Running Tests](#running-tests)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Overview

The **AI-Based Delivery Route Cost Optimizer** solves the classic Travelling Salesman Problem (TSP) variant for urban last-mile delivery, minimizing a three-component cost function:

```
C(x, y, z) = a·x + b·y + c·z
```

Where:
- **x** = total route distance (km)
- **y** = total fuel consumed (litres)
- **z** = total travel time (hours)
- **a, b, c** = cost coefficients (₹ per unit)

Subject to constraints:
- `y ≤ y_max` (fuel capacity)
- `z ≤ z_max` (maximum allowed travel time)

---

## Features

- 🔍 **Brute-Force Optimal Search** — exhaustively evaluates all permutations for up to 9 locations to guarantee the global optimum
- 🧭 **Greedy Nearest-Neighbor Heuristic** — fast baseline route for larger instances
- ⚙️ **SciPy SLSQP Optimization** — optimizes fuel efficiency and speed for a fixed route distance under constraints
- 📐 **Full Mathematical Analysis** — gradient vectors, Hessian matrix, KKT multipliers, Newton's Method convergence, and critical point classification
- 📊 **Visualization Engine** — generates plots of cost surfaces, route maps, and optimization landscapes
- 🌐 **REST API** — clean Flask backend with CORS support, usable from any frontend
- 🖥️ **Web Dashboard** — built-in `index.html` frontend for interactive use

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.8+, Flask ≥ 2.2 |
| Optimization | SciPy (`minimize`, SLSQP) |
| Numerics | NumPy |
| Visualization | Matplotlib |
| Frontend | HTML / CSS / JavaScript |
| Testing | pytest |

---

## Project Structure

```
AI-Cost-Optimizer/
│
├── app.py              # Flask REST API — all routes and request handling
├── optimizer.py        # Core optimization pipeline (brute-force, greedy, SciPy)
├── math_engine.py      # Cost function, gradient, Hessian, KKT, Newton's Method
├── visualizer.py       # Plot generation (cost surfaces, route maps)
├── index.html          # Web dashboard frontend
├── requirements.txt    # Python dependencies
│
├── static/
│   └── plots/          # Auto-generated visualization outputs
│
└── tests/              # pytest test suite
```

---

## Mathematical Foundation

The optimizer applies several techniques from multivariable calculus and linear programming:

### Cost Function
```
C(x, y, z) = a·x + b·y + c·z        (linear in x, y, z)
```

### Gradient Vector
```
∇C = [∂C/∂x, ∂C/∂y, ∂C/∂z] = [a, b, c]
```

### Hessian Matrix
Since C is linear, the Hessian is the 3×3 zero matrix — confirming no interior critical points exist. Optimality is achieved at the constraint boundary (a classic linear programming corner solution).

### KKT Conditions
KKT multipliers are computed for the inequality constraints `y ≤ y_max` and `z ≤ z_max` to verify optimality at the boundary.

### Newton's Method
Applied to iteratively refine the operating point `(x, y, z)` using second-order information, with full convergence history tracked.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web dashboard (`index.html`) |
| `GET` | `/api/health` | Health check |
| `POST` | `/optimize` | Run the full optimization pipeline |
| `GET` | `/demo` | Auto-run with built-in Delhi delivery sample data |
| `POST` | `/math-report` | Detailed step-by-step mathematical analysis |
| `GET` | `/static/plots/<file>` | Serve a generated plot image |

### POST `/optimize` — Request Body

```json
{
  "locations": {
    "Depot (Warehouse)": [28.6139, 77.2090],
    "Customer A":        [28.7041, 77.1025],
    "Customer B":        [28.5355, 77.3910]
  },
  "a": 1.5,
  "b": 2.0,
  "c": 3.0,
  "y_max": 50.0,
  "z_max": 8.0,
  "fuel_efficiency": 12.0,
  "avg_speed": 35.0
}
```

### POST `/optimize` — Response Structure

```json
{
  "optimal_result": { "route_keys": [...], "distance_km": 82.4, "cost": 312.5, ... },
  "greedy_result":  { ... },
  "scipy_result":   { "e_optimal_kml": 14.2, "v_optimal_kmh": 42.0, ... },
  "math_report":    { "gradient": [...], "hessian": [...], "kkt_multipliers": [...], ... },
  "all_routes":     [ ... ],
  "plots":          { "route_map": "...", "cost_surface": "..." }
}
```

---

## Getting Started

### Prerequisites

- Python 3.8 or higher
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/ssrssudharshanreddy/AI-Cost-Optimizer.git
cd AI-Cost-Optimizer

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate       # Linux / macOS
venv\Scripts\activate          # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the Application

```bash
python app.py
```

Visit **http://localhost:5000** in your browser to open the dashboard.

The default port is `5000`. Override it with the `PORT` environment variable:

```bash
PORT=8080 python app.py
```

---

## Demo

Hit the demo endpoint directly to run a pre-loaded Delhi delivery scenario (depot + 5 customers):

```bash
curl http://localhost:5000/demo
```

Or open **http://localhost:5000/demo** in your browser.

**Sample locations included:**

| Stop | Area | Coordinates |
|---|---|---|
| Depot | New Delhi | 28.6139°N, 77.2090°E |
| Customer A | Rohini | 28.7041°N, 77.1025°E |
| Customer B | Noida | 28.5355°N, 77.3910°E |
| Customer C | Gurugram | 28.4595°N, 77.0266°E |
| Customer D | Ghaziabad | 28.6304°N, 77.3798°E |
| Customer E | Faridabad | 28.5672°N, 77.3219°E |

---

## Configuration Parameters

| Parameter | Default | Unit | Description |
|---|---|---|---|
| `a` | 1.5 | ₹/km | Distance cost coefficient |
| `b` | 2.0 | ₹/litre | Fuel cost coefficient |
| `c` | 3.0 | ₹/hour | Time cost coefficient |
| `y_max` | 50.0 | litres | Maximum fuel capacity |
| `z_max` | 8.0 | hours | Maximum allowed travel time |
| `fuel_efficiency` | 12.0 | km/litre | Vehicle fuel efficiency |
| `avg_speed` | 35.0 | km/h | Average urban speed |

---

## Running Tests

```bash
pytest tests/
```

---

## Future Improvements

- Support for vehicle capacity constraints (CVRP)
- Integration with real-time traffic data (Google Maps / HERE API)
- Multi-vehicle fleet optimization
- Machine learning–based travel time prediction
- Interactive map frontend (Leaflet.js / Mapbox)
- Docker containerization and deployment scripts

---

## License

This project was developed as a **BTech CSE Major Project**. See [LICENSE](LICENSE) for details.

---

*Built with Python, Flask, NumPy, SciPy, and Matplotlib.*
