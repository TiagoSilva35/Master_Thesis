import csv
import json
from datetime import date
from pathlib import Path

import numpy as np

from src.benchmarks.causal_arena.benchmark import Result
from src.benchmarks.causal_arena.report import Report
from src.benchmarks.causal_arena.scenarios import OFFICIAL_REGIME

COLUMNS = ["method", "benchmark_family", "graph_key", "regime", "repeat", "f1", "precision", "recall", "shd", "nshd",
           "sid", "auroc", "ap", "runtime_sec", "status", "prediction_file", "timeout_sec", "config_note"]

FILL_IN = "FILL IN before sending"


class Submission:
    """One method's results as a CausalArena submission folder (the layout of the
    release's submission_template/ and schemas/summary_columns.md):

        manifest.json   the method's details; the fields marked FILL IN are for the user
        summary.csv     one row per scenario, regime and replicate
        predictions/    <graph_key>__<regime>__rep<k>.npz: score_matrix, adjacency, node_order

    Only "no background" runs go in (the protocol's), and only the regimes the method
    is scored on (`regimes`: CausalArena runs a method that reads no intervention flags
    on obs only). The adjacency is the graph that was scored: undirected pairs pointed
    at random, one seed per file. These methods give no edge scores, so score_matrix is
    the adjacency and sid, auroc and ap are left blank, as the schema allows.

    A run that failed gets status "failed", runtime 0 (its time is not measured) and
    the scores of an empty graph, as the leaderboard scores failures (see report.py).
    No time limit is applied (the protocol's is one hour per file), so "timeout" and
    "reduced_config" never appear.

    `note` goes into the manifest's notes and training disclosure: what the method
    reads, and that two public scenarios were used while developing kairos.
    """

    def __init__(self, results: list[Result], method: str, regimes: list[str], note: str = ""):
        self.results = [r for r in results if r.method == method and r.background == "no background"
                        and r.regime in regimes]
        self.method = method
        self.note = note

    def save(self, folder: Path) -> None:
        (folder / "predictions").mkdir(parents=True, exist_ok=True)
        rows = [self._row(result, folder) for result in self.results]
        with open(folder / "summary.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        (folder / "manifest.json").write_text(json.dumps(self._manifest(), indent=2) + "\n")

    def _row(self, result: Result, folder: Path) -> dict:
        regime = OFFICIAL_REGIME[result.regime]
        row = {"method": self.method, "benchmark_family": result.scenario.family,
               "graph_key": result.scenario.graph_key, "regime": regime, "repeat": result.replicate,
               "timeout_sec": "", "runtime_sec": 0, "status": Report.status(result),
               "config_note": result.error[:200]}
        if not result.variables:
            raise ValueError(f"{result.key}: saved before results kept the variable order; run it again")
        measures = Report.measures(result)
        row |= {name: round(measures[name], 6) for name in ("f1", "precision", "recall", "nshd")}
        row["shd"] = int(measures["shd"])
        if result.found is None:
            return row
        row["runtime_sec"] = round(measures["seconds"], 3)
        name = f"predictions/{result.scenario.graph_key}__{regime}__rep{result.replicate:03d}.npz"
        self._prediction(result, folder / name)
        return row | {"prediction_file": name, "config_note": ""}

    @staticmethod
    def _prediction(result: Result, path: Path) -> None:
        index = {name: position for position, name in enumerate(result.variables)}
        adjacency = np.zeros((len(index), len(index)), dtype=np.int8)  # row = cause, as in the release's g
        for cause, effect in result.arrows:
            adjacency[index[cause], index[effect]] = 1
        np.savez_compressed(path, score_matrix=adjacency.astype(float), adjacency=adjacency,
                            node_order=np.array(result.variables))

    def _manifest(self) -> dict:
        regimes = sorted({OFFICIAL_REGIME[r.regime] for r in self.results}, key=["obs", "obs_int"].index)
        return {
            "method_name": self.method, "method_family": "Graphical search", "version": FILL_IN,
            "implementation_url": FILL_IN, "checkpoint_url": "N/A", "license": FILL_IN, "contact": FILL_IN,
            "parameter_count": "N/A",
            "training_disclosure": "Not pretrained. " + self.note + " " + FILL_IN,
            "supported_regimes": regimes,
            "supported_families": sorted({r.scenario.family for r in self.results}),
            "result_files": {"summary_csv": "summary.csv", "predictions_dir": "predictions"},
            "evaluation": {
                "dataset_release": "CausalArena public release (public half only)",
                "protocol_version": "v1", "date": date.today().isoformat(), "hardware": FILL_IN,
                "timeout_sec": 3600,
                "notes": "PYTHONPATH=. python -m src.benchmarks.causal_arena.run --export (kairos repository). "
                         "Undirected pairs pointed at random with a fixed seed per file; SHD counts a reversed "
                         "edge once; nSHD = SHD / (d (d - 1)). No edge scores: score_matrix = adjacency. "
                         "No timeout was enforced. " + self.note,
            },
        }
