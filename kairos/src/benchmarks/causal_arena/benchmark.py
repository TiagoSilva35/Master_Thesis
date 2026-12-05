import traceback
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from src.benchmarks.causal_arena.data import ArenaData, ScenarioData
from src.benchmarks.causal_arena.found import FoundGraph
from src.benchmarks.causal_arena.methods import BACKGROUNDS, DiscoveryMethod
from src.benchmarks.causal_arena.scenarios import Scenario
from src.benchmarks.causal_arena.scoring import GraphScore
from src.causal_model.discovery import Arrow


@dataclass(frozen=True)
class Result:
    """One method on one file (scenario, regime, replicate) with one kind of
    background knowledge. A run that raised an error keeps the error instead of a graph."""

    scenario: Scenario
    regime: str
    replicate: int
    key: str                 # the file's name, which also seeds the random orientation
    method: str
    background: str
    truth: set[Arrow]
    found: FoundGraph | None = None
    error: str = ""
    variables: tuple[str, ...] = ()  # in the file's order (results saved before this field have none)

    @property
    def arrows(self) -> set[Arrow]:
        """The graph CausalArena scores: undirected pairs pointed at random, one fixed seed
        per file (paper, Appendix B.2: "For PC and GIES, remaining undirected CPDAG edges
        are randomly oriented with a fixed per-file seed")."""
        return self.graph.oriented(self.truth, "random", zlib.crc32(self.key.encode()))

    @property
    def score(self) -> GraphScore:
        """CausalArena's protocol (see `arrows`)."""
        return GraphScore.compare(self.arrows, self.truth)

    @property
    def best(self) -> GraphScore:
        """Undirected pairs counted in their true direction."""
        return GraphScore.compare(self.graph.oriented(self.truth, "best"), self.truth)

    @property
    def worst(self) -> GraphScore:
        """Undirected pairs counted the wrong way round."""
        return GraphScore.compare(self.graph.oriented(self.truth, "worst"), self.truth)

    @property
    def graph(self) -> FoundGraph:
        if self.found is None:
            raise ValueError(f"{self.method} failed on {self.key}: {self.error}")
        return self.found


class ArenaBenchmark:
    """Every method on one file, once per kind of background knowledge it takes,
    each scored against the scenario's true graph. A method that fails is recorded
    and the others go on. `roots_given` False skips the diagnostic "roots given" runs,
    which halves the time of a big run."""

    def __init__(self, data: ArenaData, methods: list[DiscoveryMethod], roots_given: bool = True):
        self.data = data
        self.methods = methods
        self.backgrounds = BACKGROUNDS if roots_given else BACKGROUNDS[:1]

    def run(self, scenario: Scenario, regime: str, replicate: int) -> Iterator[Result]:
        """The results one by one, as each method finishes."""
        data = self.data.load(scenario, regime, replicate)
        for method in self.methods:
            if method.needs_change and data.change is None:
                continue
            for background in self.backgrounds if method.uses_background else BACKGROUNDS[:1]:
                roots = data.roots if background == "roots given" else set()
                yield self._one(data, method, background, roots)

    @staticmethod
    def _one(data: ScenarioData, method: DiscoveryMethod, background: str, roots: set[str]) -> Result:
        fixed = (data.scenario, data.regime, data.replicate, data.key, method.name, background, data.truth)
        variables = tuple(data.variables)
        try:
            return Result(*fixed, found=method.find(data, roots), variables=variables)
        except Exception as error:  # a method can fail on some data; record it and go on
            last = traceback.extract_tb(error.__traceback__)[-1]  # where it broke
            place = f" (at {Path(last.filename).name}:{last.lineno} in {last.name})"
            return Result(*fixed, error=f"{type(error).__name__}: {error}{place}", variables=variables)
