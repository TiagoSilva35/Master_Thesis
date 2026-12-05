"""Steps for causal_arena_protocol.feature. Results, scores and scenarios are built
by hand, so nothing is downloaded."""

import csv

import numpy as np
from pytest_bdd import given, parsers, scenarios, then, when

from src.benchmarks.causal_arena import GraphScore, Scenario, ScenarioData
from src.benchmarks.causal_arena.benchmark import Result
from src.benchmarks.causal_arena.export import Submission
from src.benchmarks.causal_arena.methods import KairosInputs
from src.benchmarks.causal_arena.report import Report

scenarios("causal_arena_protocol.feature")

TOY = Scenario("chain", "chain_d004_scm00", "",
               ("scm/synthetic/data/obs_only/chain_d004_scm00__obs_only__rep000.npz",), "synthetic")


# --- a failed run -------------------------------------------------------------------

@given("the true arrows a → b, b → c and c → d over the variables a, b, c and d")
def chain_of_four(context):
    context["truth"] = {("a", "b"), ("b", "c"), ("c", "d")}
    context["variables"] = ("a", "b", "c", "d")


@given(parsers.parse('a kairos run on that graph that failed with "{error}"'))
def failed_run(context, error):
    context["result"] = Result(TOY, "obs_only", 0, "chain/chain_d004_scm00/obs_only/rep0", "kairos",
                               "no background", context["truth"], found=None, error=error,
                               variables=context["variables"])


@when("the run is scored")
def score_run(context, tmp_path):
    context["measures"] = Report.measures(context["result"])
    Submission([context["result"]], "kairos", ["obs_only"]).save(tmp_path / "submission")
    with open(tmp_path / "submission" / "summary.csv", newline="") as file:
        context["rows"] = list(csv.DictReader(file))


@then("its F1, precision and recall are 0")
def all_zero(context):
    measures = context["measures"]
    assert measures["f1"] == measures["precision"] == measures["recall"] == 0


@then("its SHD is 3, the number of true arrows")
def shd_is_missing_arrows(context):
    assert context["measures"]["shd"] == 3 == len(context["truth"])


@then('its exported row has status "failed", F1 0, SHD 3 and the error in its note')
def exported_row(context):
    assert len(context["rows"]) == 1
    row = context["rows"][0]
    assert row["status"] == "failed" and float(row["f1"]) == 0 and int(row["shd"]) == 3
    assert "ValueError: boom" in row["config_note"]


# --- nSHD ----------------------------------------------------------------------------

@given("the true arrows a → b and b → c, and the found arrows b → a and a → c")
def turned_and_extra(context):
    context["truth"] = {("a", "b"), ("b", "c")}
    context["found"] = {("b", "a"), ("a", "c")}


@when("the found arrows are compared with the true ones")
def compare(context):
    context["score"] = GraphScore.compare(context["found"], context["truth"])


@then("the SHD is 3: one turned arrow, one extra and one missing")
def shd_parts(context):
    score = context["score"]
    assert (score.reversed, score.extra, score.missing, score.shd) == (1, 1, 1, 3)


@then("over 3 variables the nSHD is 3 / 6 = 0.5")
def nshd(context):
    assert context["score"].nshd(3) == 0.5


# --- kinds without a measurement scale -------------------------------------------------

@given(parsers.re(r'a variable with (?P<levels>\d+) distinct values and the measurement scale "(?P<scale>[^"]*)"'),
       converters={"levels": int})
def one_variable(context, levels, scale):
    raw = np.arange(200, dtype=float) % levels
    values = (raw - raw.mean()) / raw.std()
    context["data"] = ScenarioData(TOY, "obs_only", 0, ["x"], values[:, None], raw[:, None],
                                   {"x": scale} if scale else {}, np.zeros((200, 1), dtype=bool),
                                   set(), None, "none")


@when(parsers.parse("kairos reads it with standardised={standardised}"))
def read_kind(context, standardised):
    context["kind"] = KairosInputs(context["data"], standardised=standardised == "True").kinds["x"]


@then(parsers.parse("kairos treats that variable as {kind}"))
def treated_as(context, kind):
    assert context["kind"] == kind


# --- graph_key -------------------------------------------------------------------------

@given(parsers.parse('a scenario whose first file is "{path}"'))
def scenario_with_file(context, path):
    context["scenario"] = Scenario("any", "any", "", (path,))


@then(parsers.parse('its graph_key is "{key}"'))
def graph_key(context, key):
    assert context["scenario"].graph_key == key
