import json
import re
from pathlib import Path

import numpy as np

from src.benchmarks.causal_arena.benchmark import Result
from src.benchmarks.causal_arena.files import ArenaFiles
from src.benchmarks.causal_arena.report import Report

SPACE = "https://huggingface.co/spaces/LAMDA-Tabular/CausalArena-leaderboard/resolve/main"
THEIR_NAMES = {"PC (Fisher z)": "PC"}  # our method → its leaderboard name, where it is the same method
THEIR_REGIMES = {"obs_only": "obs-only", "obs_int": "obs+int"}


class LeaderboardReference:
    """The public leaderboard's own numbers (Hugging Face Space LAMDA-Tabular/
    CausalArena-leaderboard), from the JSON in its index.html (<script id="payload">):

    semformula_case_results  per semantic or formula scenario, regime and method:
                             f1, precision, recall, shd, nshd, sid (the public 50 + 50)
    leaderboard_splits       per method, means over the public half ("public") and over
                             the held-back half ("heldout")

    No per-scenario synthetic numbers exist there, so synthetic runs have no reference.
    """

    def __init__(self, payload: dict):
        self.cases = {(c["graph_key"], c["regime"], c["method"]): c for c in payload["semformula_case_results"]}
        self.public = {row["method"]: row for row in payload["leaderboard_splits"]["public"]}

    @classmethod
    def load(cls, folder: Path) -> "LeaderboardReference":
        """index.html is downloaded into `folder` the first time (about 8 MB)."""
        files = ArenaFiles(folder, lambda relative, local: ArenaFiles.download(relative, local, SPACE))
        page = files.path("index.html").read_text(encoding="utf-8")
        payload = re.search(r'<script[^>]*id="payload"[^>]*>(.*?)</script>', page, re.S)
        if payload is None:
            raise ValueError("the leaderboard page has no payload script")
        return cls(json.loads(payload.group(1)))

    def table(self, results: list[Result]) -> str:
        """Our per-scenario means next to theirs, for every method that is on the board."""
        lines = ["Our numbers next to the public leaderboard's (per scenario, replicates averaged).",
                 "Theirs: Space LAMDA-Tabular/CausalArena-leaderboard, semformula_case_results.", ""]
        for method, theirs in THEIR_NAMES.items():
            for regime in dict.fromkeys(r.regime for r in results):
                lines += self._method(results, method, theirs, regime)
            if theirs in self.public:
                row = self.public[theirs]
                lines += [f"  {theirs} on the public board, over all its family-regime cells: F1 {row['mean_f1']:.3f}, "
                          f"SHD {row['mean_shd']:.1f}, nSHD {row['mean_nshd']:.3f}", ""]
        return "\n".join(lines)

    def _method(self, results: list[Result], method: str, theirs: str, regime: str) -> list[str]:
        ours = [r for r in results if r.method == method and r.background == "no background" and r.regime == regime]
        rows, pairs = [], []
        for scenario in dict.fromkeys(r.scenario for r in ours):
            key = f"{scenario.family.capitalize()}|{scenario.domain}|{scenario.slug}"
            case = self.cases.get((key, THEIR_REGIMES[regime], theirs))
            mine = Report.scenario_means([r for r in ours if r.scenario == scenario])
            if case is None or not mine:
                continue
            pairs.append((mine[0]["f1"], case["f1"], mine[0]["shd"], case["shd"]))
            rows.append(f"    {scenario.family:9} {scenario.slug[:44]:44} {mine[0]['f1']:6.3f} {case['f1']:6.3f} "
                        f"{mine[0]['shd']:6.1f} {case['shd']:6.1f}")
        if not pairs:
            return []
        f1, their_f1, shd, their_shd = np.array(pairs).T
        return ([f"  {method} vs their {theirs}, {regime} ({len(pairs)} scenarios)",
                 f"    {'family':9} {'scenario':44} {'F1':>6} {'theirs':>6} {'SHD':>6} {'theirs':>6}"] + rows +
                [f"    {'mean':54} {f1.mean():6.3f} {their_f1.mean():6.3f} {shd.mean():6.1f} {their_shd.mean():6.1f}",
                 f"    F1 difference per scenario: mean {np.mean(f1 - their_f1):+.3f}, "
                 f"largest {np.max(np.abs(f1 - their_f1)):.3f}", ""])
