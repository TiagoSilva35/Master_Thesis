import csv
from pathlib import Path

import numpy as np

from src.benchmarks.causal_arena.benchmark import Result
from src.benchmarks.causal_arena.scenarios import PEOPLE_DOMAINS, REGIMES
from src.benchmarks.causal_arena.scoring import GraphScore

SHORT = {"cybersecurity_and_it_operations": "cyber", "education": "educ", "finance_and_credit": "finance",
         "government_services_and_policy_implementation": "gov", "healthcare_delivery": "health",
         "housing_and_real_estate": "housing", "manufacturing": "manuf", "public_health": "pub.h",
         "urban_transportation": "transp", "water_and_sanitation": "water"}


class Report:
    """The results as text (per family and regime: means over every scenario, over the
    people domains, mean F1 by domain, failures) and as a CSV with one row per run.
    Scores follow CausalArena's protocol; best/worst bounds are in the CSV.

    Means follow the paper (Appendix B.1): each scenario's replicates are averaged
    first, then the scenarios; ± is the spread of those per-scenario F1s. A run that
    failed is scored as an empty graph (F1 0, SHD = the number of true arrows), as the
    public leaderboard scores PC's rows where it returns no graph (PC has F1 0 on 20
    of its public semantic and formula cells; on the three formula scenarios where our
    PC fails, a singular correlation matrix, the board's SHD is the true arrow count).
    No time limit is applied (the protocol's is one hour per file).
    Every scenario here is from the public half, so these are not the paper's means
    (both halves)."""

    COLUMNS = ["family", "domain", "scenario", "graph_key", "regime", "replicate", "method", "background", "status",
               "f1",
               "precision", "recall", "shd", "nshd", "precision_best", "precision_worst", "recall_best", "recall_worst", "correct", "turned",
               "extra", "missed", "undirected", "rows", "seconds", "error"]

    def __init__(self, results: list[Result]):
        self.results = results

    def save(self, directory: Path) -> None:
        """summary.txt and results.csv in `directory`."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.txt").write_text(self.tables())
        with open(directory / "results.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, self.COLUMNS)
            writer.writeheader()
            writer.writerows(self._row(result) for result in self.results)

    def tables(self) -> str:
        lines = ["Causal discovery on CausalArena's public SCMs (Li et al., 2026): the public half only,",
                 "so not comparable with the paper's means, which use both halves.",
                 "Directed-edge F1, precision, recall, SHD and nSHD, CausalArena's protocol (undirected pairs",
                 "pointed at random, one seed per file); replicates averaged per scenario, then means over",
                 "scenarios, ± the spread of the per-scenario F1.", ""]
        for family, regime in dict.fromkeys((r.scenario.family, r.regime) for r in self.results):
            here = [r for r in self.results if r.regime == regime and r.scenario.family == family]
            lines += [f"{family}, regime {regime}: {REGIMES[regime]}", ""]
            lines += self._means(here, "every scenario")
            if family == "semantic":
                lines += self._means([r for r in here if r.scenario.domain in PEOPLE_DOMAINS], "people domains only")
            lines += self._by_domain(here)
            lines += self._failures(here)
        return "\n".join(lines)

    @staticmethod
    def line(result: Result) -> str:
        """One line per finished run, for progress."""
        if result.found is None:
            return f"{result.key} · {result.method} · {result.background}: failed ({result.error})"
        score = result.score
        return (f"{result.key} · {result.method} · {result.background}: F1 {score.f1:.2f} "
                f"(precision {score.precision:.2f}, recall {score.recall:.2f}), {result.graph.seconds:.0f}s")

    @staticmethod
    def status(result: Result) -> str:
        """"ok" or "failed", as a submission names them."""
        return "failed" if result.found is None else "ok"

    @staticmethod
    def measures(result: Result) -> dict[str, float]:
        """One run's scores; those of an empty graph, with no time, if it failed."""
        ok = Report.status(result) == "ok"
        score: GraphScore = result.score if ok else GraphScore.compare(set(), result.truth)
        return {"f1": score.f1, "precision": score.precision, "recall": score.recall, "shd": score.shd,
                "nshd": score.nshd(len(result.variables)) if result.variables else np.nan,
                "seconds": result.found.seconds if result.found is not None else np.nan}

    @staticmethod
    def scenario_means(results: list[Result]) -> list[dict[str, float]]:
        """For each scenario, its replicates' scores averaged (a failed run as an empty graph)."""
        means = []
        for scenario in dict.fromkeys(r.scenario for r in results):
            runs = [Report.measures(r) for r in results if r.scenario == scenario]
            means.append({name: float(np.nanmean([run[name] for run in runs])) if any(
                np.isfinite(run[name]) for run in runs) else np.nan for name in runs[0]})
        return means

    def _means(self, results: list[Result], title: str) -> list[str]:
        if not results:
            return []
        lines = [f"  {title} ({len({r.scenario for r in results})} scenarios, {len({r.key for r in results})} files)",
                 f"    {'method':22} {'background':15} {'runs':>4} {'failed':>6} {'F1':>11} {'precision':>9} "
                 f"{'recall':>6} {'SHD':>5} {'nSHD':>6} {'time':>6}"]
        for method, background in dict.fromkeys((r.method, r.background) for r in results):
            group = [r for r in results if r.method == method and r.background == background]
            failed = sum(self.status(r) != "ok" for r in group)
            scenarios = self.scenario_means(group)
            if not scenarios:
                lines.append(f"    {method:22} {background:15} {len(group):4d} {failed:6d}")
                continue
            mean = {name: np.nanmean([s[name] for s in scenarios]) for name in scenarios[0]}
            spread = np.std([s["f1"] for s in scenarios])
            lines.append(f"    {method:22} {background:15} {len(group):4d} {failed:6d} "
                         f"{mean['f1']:5.2f} ±{spread:4.2f} {mean['precision']:9.2f} {mean['recall']:6.2f} "
                         f"{mean['shd']:5.1f} {mean['nshd']:6.3f} {mean['seconds']:5.1f}s")
        return lines + [""]

    def _by_domain(self, results: list[Result]) -> list[str]:
        domains = list(dict.fromkeys(r.scenario.domain for r in results))
        lines = ["  mean F1 by domain (* people domains)",
                 "    " + f"{'method':22} {'background':15} "
                 + " ".join(f"{SHORT.get(d, d[:7]) + ('*' if d in PEOPLE_DOMAINS else ''):>8}" for d in domains)]
        for method, background in dict.fromkeys((r.method, r.background) for r in results):
            cells = []
            for domain in domains:
                f1 = [s["f1"] for s in self.scenario_means([r for r in results if r.method == method and
                      r.background == background and r.scenario.domain == domain])]
                cells.append(f"{np.mean(f1):8.2f}" if f1 else f"{'-':>8}")
            lines.append(f"    {method:22} {background:15} " + " ".join(cells))
        return lines + [""]

    @staticmethod
    def _failures(results: list[Result]) -> list[str]:
        failed = [r for r in results if r.found is None]
        if not failed:
            return []
        errors: dict[tuple[str, str], int] = {}
        for result in failed:
            errors[(result.method, result.error)] = errors.get((result.method, result.error), 0) + 1
        return (["  failures"] + [f"    {method}: {count}× {error}" for (method, error), count in errors.items()]
                + [""])

    @staticmethod
    def _row(result: Result) -> dict:
        row = {"family": result.scenario.family, "domain": result.scenario.domain, "scenario": result.scenario.slug,
               "graph_key": result.scenario.graph_key, "regime": result.regime,
               "replicate": result.replicate, "method": result.method, "background": result.background,
               "error": result.error, "status": Report.status(result)}
        measures = Report.measures(result)  # as summary.txt scores it: an empty graph if it failed
        row |= {"f1": round(measures["f1"], 4), "precision": round(measures["precision"], 4),
                "recall": round(measures["recall"], 4), "shd": int(measures["shd"]),
                "nshd": round(measures["nshd"], 6) if result.variables else ""}
        if result.found is not None:
            score, best, worst = result.score, result.best, result.worst
            row |= {"precision_best": round(best.precision, 4), "precision_worst": round(worst.precision, 4),
                    "recall_best": round(best.recall, 4), "recall_worst": round(worst.recall, 4),
                    "correct": score.correct, "turned": score.reversed, "extra": score.extra,
                    "missed": score.missing, "undirected": len(result.found.undirected),
                    "rows": result.found.rows, "seconds": round(result.found.seconds, 1)}
        return row
