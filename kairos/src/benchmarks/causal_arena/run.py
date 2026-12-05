"""Run the baselines on CausalArena's public SCMs and write the results.

From kairos/:
    PYTHONPATH=. venv/bin/python -m src.benchmarks.causal_arena.run
    PYTHONPATH=. venv/bin/python -m src.benchmarks.causal_arena.run --domains people --replicates 1
    PYTHONPATH=. venv/bin/python -m src.benchmarks.causal_arena.run --domains finance_and_credit --limit 1 \\
        --replicates 1 --regimes obs_only --methods kairos pc-fisherz
    PYTHONPATH=. venv/bin/python -m src.benchmarks.causal_arena.run --families synthetic --sizes 10 \\
        --limit 1 --replicates 1 --methods pc-fisherz --export

--families picks semantic (the default), formula and/or synthetic; --domains are then
the families' domains (synthetic: graph families such as chain or er) and --sizes
keeps synthetic models with that many variables. Every scenario is from the public
half of the release, so the means are not the paper's (both halves).

Files are downloaded from Hugging Face the first time a run needs them, into --data
(about 50 MB for semantic; the synthetic data is larger). summary.txt and results.csv
are rewritten in --out after each file. --workers runs that many files at once; a run
started again with the same --out and --methods skips the files it has finished (see
parallel.py). --export also writes one submission folder per method in --out/submission
(see export.py): only "no background" runs, and obs only for methods that read no
intervention flags (pc-*), as CausalArena scores them. Each kairos manifest says what
it reads; "kairos" reads more than CausalArena's wrappers get. --reference prints our
per-scenario means next to the public leaderboard's (semantic and formula; reference.py).

"kairos" reads the measurement scales in graph.json and the original units;
"kairos-standardised" gets only the standardised table, as CausalArena's wrappers do.
"roots given" runs are told the true roots: a diagnosis, never a protocol score.
cdnod-authors is not in the default run: several hours per file.
"""

import argparse
from pathlib import Path

from src.benchmarks.causal_arena.benchmark import ArenaBenchmark
from src.benchmarks.causal_arena.data import ArenaData
from src.benchmarks.causal_arena.export import Submission
from src.benchmarks.causal_arena.files import ArenaFiles
from src.benchmarks.causal_arena.methods import (AuthorsCDNODSearch, CDNODSearch, DiscoveryMethod, KairosSearch,
                                                 PCSearch)
from src.benchmarks.causal_arena.parallel import ParallelRun
from src.benchmarks.causal_arena.reference import LeaderboardReference
from src.benchmarks.causal_arena.report import Report
from src.benchmarks.causal_arena.scenarios import FAMILIES, PEOPLE_DOMAINS, REGIMES, Scenario, ScenarioIndex


def baselines() -> dict[str, DiscoveryMethod]:
    """Every baseline, by the short name the command line uses. To add one, write a
    class as in methods/base.py and add it here."""
    return {
        "kairos": KairosSearch(),
        "kairos-standardised": KairosSearch(standardised=True),
        "pc-fisherz": PCSearch("fisherz"),
        "pc-rcit": PCSearch("rcit"),
        "cdnod-fisherz": CDNODSearch("fisherz"),
        "cdnod-rcit": CDNODSearch("rcit"),
        "cdnod-authors": AuthorsCDNODSearch(),
    }


DEVELOPMENT = ("kairos was developed on two public semantic scenarios, mortgage_prepayment_interest_rate_shock "
               "and medication_titration_cgm_meal_timing (src/causal_model/TYPES_AND_NOISE_PLAN.md, diagnostics/smoke/).")
NOTES = {  # what a submission's manifest says about the method's inputs
    "kairos": "Reads each variable's measurement scale from graph.json (semantic) and the original units "
              "(metadata_json standardization, raw_x), which CausalArena's wrappers do not get. " + DEVELOPMENT,
    "kairos-standardised": "Uses only the released standardised table and the intervention flags; kinds "
                           "come from the number of distinct values. " + DEVELOPMENT,
}

DEFAULT_METHODS = ["kairos", "pc-fisherz", "pc-rcit", "cdnod-fisherz", "cdnod-rcit"]


def chosen_scenarios(scenarios: list[Scenario], domains: list[str], limit: int | None,
                     sizes: list[int] | None = None) -> list[Scenario]:
    """The scenarios of the chosen domains ("people" = the five people domains), at
    most `limit` per domain; synthetic ones only with `sizes` variables, if given."""
    if sizes:
        scenarios = [s for s in scenarios if s.family != "synthetic" or int(s.slug.split("_d")[-1][:3]) in sizes]
    wanted = set(PEOPLE_DOMAINS) if domains == ["people"] else set(domains)
    known = {scenario.domain for scenario in scenarios}
    if not wanted <= known and domains != ["all"]:
        raise SystemExit(f"unknown domains {sorted(wanted - known)}; choose from {sorted(known)}, all or people")
    picked, per_domain = [], {}
    for scenario in scenarios:
        if domains == ["all"] or scenario.domain in wanted:
            per_domain[scenario.domain] = per_domain.get(scenario.domain, 0) + 1
            if limit is None or per_domain[scenario.domain] <= limit:
                picked.append(scenario)
    return picked


def main() -> None:
    every = baselines()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=["semantic"])
    parser.add_argument("--domains", nargs="+", default=["all"], help="domain names, 'people' or 'all'")
    parser.add_argument("--sizes", nargs="+", type=int, help="synthetic only: numbers of variables (10 20 30 50 100)")
    parser.add_argument("--limit", type=int, default=None, help="at most this many scenarios per domain")
    parser.add_argument("--regimes", nargs="+", choices=list(REGIMES), default=list(REGIMES))
    parser.add_argument("--replicates", type=int, default=5, help="replicates per scenario and regime (up to 5)")
    parser.add_argument("--methods", nargs="+", choices=list(every), default=DEFAULT_METHODS)
    parser.add_argument("--data", type=Path, default=Path("data/causal_arena"), help="where files are kept")
    parser.add_argument("--out", type=Path, default=Path("figures/benchmarks/causal_arena"))
    parser.add_argument("--workers", type=int, default=1, help="how many files to run at once")
    parser.add_argument("--no-roots-given", action="store_true",
                        help="skip the diagnostic 'roots given' runs (half the time; the protocol needs only "
                             "'no background')")
    parser.add_argument("--export", action="store_true", help="also write submission folders (export.py)")
    parser.add_argument("--reference", action="store_true",
                        help="also compare with the public leaderboard's per-scenario numbers (reference.py)")
    args = parser.parse_args()

    files = ArenaFiles(args.data)
    every_scenario = [scenario for family in args.families for scenario in ScenarioIndex.load(files, family)]
    scenarios = chosen_scenarios(every_scenario, args.domains, args.limit, args.sizes)
    benchmark = ArenaBenchmark(ArenaData(files), [every[name] for name in args.methods], not args.no_roots_given)
    tasks = [(scenario, regime, replicate) for scenario in scenarios for regime in args.regimes
             for replicate in range(min(args.replicates, scenario.replicates(regime)))]
    results = []
    # other methods or backgrounds, other files
    kept = args.out / "files" / ("+".join(args.methods) + ("+no-roots-given" if args.no_roots_given else ""))
    for done, found in enumerate(ParallelRun(benchmark, kept, args.workers).results(tasks), 1):
        results += found
        for result in found:
            print(Report.line(result))
        print(f"--- {done} of {len(tasks)} files", flush=True)
        Report(results).save(args.out)
    print(Report(results).tables())
    print(f"saved {args.out / 'summary.txt'} and {args.out / 'results.csv'}")
    if args.reference:
        table = LeaderboardReference.load(args.data / "leaderboard").table(results)
        (args.out / "reference.txt").write_text(table)
        print(table)
    if args.export:
        for name in args.methods:
            method = every[name]
            regimes = list(REGIMES) if method.uses_interventions else ["obs_only"]
            Submission(results, method.name, regimes, NOTES.get(name, "")).save(args.out / "submission" / name)
            print(f"saved the submission folder {args.out / 'submission' / name}")


if __name__ == "__main__":
    main()
