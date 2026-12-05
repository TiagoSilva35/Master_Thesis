"""The scenarios: CausalArena's public SCMs (Li, Liu, Wang and Ye, 2026), in three families.

- semantic: 50 structural causal models of operational processes (a mortgage book, a
  classroom, a tax office...) with 17-25 named variables, 5 in each of 10 domains.
- formula: 50 models built on scientific equations (Monod growth, an oscillator...),
  5 in each of 10 domains.
- synthetic: 500 generated models with variables X00, X01, ... in 10 graph families
  (chain, tree, er, ...) and 5 sizes (10, 20, 30, 50 and 100 variables).

Each is sampled 5 times (replicates) in two regimes: 1,000 observational rows, or 800
observational and 200 interventional rows. This is the public half of each family; the
other half is held back by the authors, so means over these files are "public half"
numbers, not the paper's (which use both halves)."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from src.benchmarks.causal_arena.files import ArenaFiles

MANIFEST = "scm/semantic/release_split_manifest.json"
MANIFESTS = {"semantic": MANIFEST, "formula": "scm/formula/release_split_manifest.json",
             "synthetic": "scm/manifests/synthetic_selected_500_manifest.csv"}
FAMILIES = tuple(MANIFESTS)

REGIMES = {"obs_only": "observational", "obs_int": "observational + interventional"}
OFFICIAL_REGIME = {"obs_only": "obs", "obs_int": "obs_int"}  # the names a submission uses

# The domains about decisions on people, the setting of the thesis.
PEOPLE_DOMAINS = ("education", "finance_and_credit", "government_services_and_policy_implementation",
                  "healthcare_delivery", "housing_and_real_estate")


@dataclass(frozen=True)
class Scenario:
    domain: str                  # semantic and formula: the domain; synthetic: the graph family
    slug: str                    # e.g. mortgage_prepayment_interest_rate_shock, or chain_d010_scm01
    directory: str               # its artifacts folder, e.g. 011_mortgage_prepayment_...; "" for synthetic
    data_files: tuple[str, ...]  # repository paths of every sampled file (both regimes, all replicates)
    family: str = "semantic"

    def data_file(self, regime: str, replicate: int) -> str:
        ending = f"_{regime}__rep{replicate:03d}.npz"
        return next(path for path in self.data_files if path.endswith(ending))

    def replicates(self, regime: str) -> int:
        return sum(f"_{regime}__rep" in path for path in self.data_files)

    @property
    def graph_key(self) -> str:
        """The scenario's name in submissions: its file names up to the first "__"."""
        return Path(self.data_files[0]).name.split("__")[0]

    @property
    def graph_file(self) -> str | None:
        """graph.json: the variables' descriptions (measurement scale, units...) and the
        arrows. Synthetic scenarios have none."""
        if self.family == "synthetic":
            return None
        return f"scm/{self.family}/artifacts/{self.domain}/{self.directory}/graph.json"


class ScenarioIndex:
    """The public scenarios of one family, read from its release manifest."""

    @staticmethod
    def load(files: ArenaFiles, family: str = "semantic") -> list[Scenario]:
        if family == "synthetic":
            return ScenarioIndex._synthetic(files)
        manifest = json.loads(files.path(MANIFESTS[family]).read_text())
        return [Scenario(domain, entry["data_slug"], entry["scenario_dir"],
                         tuple(f"scm/{family}/{path}" for path in entry["data_files"]), family)
                for domain, entries in manifest["domains"].items() for entry in entries]

    @staticmethod
    def _synthetic(files: ArenaFiles) -> list[Scenario]:
        """One row per model: graph family, size, index, replicates and regimes."""
        scenarios = []
        with open(files.path(MANIFESTS["synthetic"]), newline="") as manifest:
            for row in csv.DictReader(manifest):
                slug = f"{row['graph_family']}_d{int(row['dimension']):03d}_{row['scm_index']}"
                paths = tuple(f"scm/synthetic/data/{regime}/{slug}__{regime}__{replicate}.npz"
                              for regime in row["released_splits"].split(",")
                              for replicate in row["released_replicates"].split(","))
                scenarios.append(Scenario(row["graph_family"], slug, "", paths, "synthetic"))
        return scenarios
