"""Simulate a small world, fit a causal KAN to it, and plot its curves.

Run from kairos/:  PYTHONPATH=. venv/bin/python src/simulator.py
"""

from pathlib import Path

from src.causal_model.kan import CausalKAN
from src.causal_model.nodes import BinaryNode, Node
from src.causal_model.plot import KANPlot
from src.simulation.scenarios import savings_habits

FIGURES = Path(__file__).resolve().parents[1] / "figures"

# The true world, world 1 of src/simulation/scenarios.py before its drift:
#   income  = uniform between 0 and 4
#   savings = 0.5 * income**2 + noise (spread 0.3)
#   Y       = 1 with chance σ(-4 + income + 0.5 * savings)
#   savings -> Y = 0.5 * savings in log-odds, so 1 unit of savings is worth 0.5 units of income.
#   income -> Y = 1 * income in log-odds, so 1 unit of income is worth 2 units of savings.
WORLD = savings_habits().world


def build_model() -> CausalKAN:
    """The simulator's graph."""
    return CausalKAN([
        Node("income", [], intervals=16),
        Node("savings", ["income"], intervals=16),
        BinaryNode("Y", ["income", "savings"], intervals=16),
    ])


def main() -> None:
    model = build_model()
    model.fit(WORLD.sample(10000, seed=2))
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / "kan_curves.png"
    KANPlot(model).figure().savefig(path, dpi=110)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
