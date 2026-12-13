import json
import re

from fakes import FakeLLM, FakeModels, FakeSources, document
from gapscout import analyze
from gapscout.cli import run_stats, save_run
from gapscout.config import Config
from gapscout.graph import build_graph
from gapscout.models import Claim, Complaint, Extraction, Gap, Rejection, Themes, Verdicts


def complaint(cid, competitor, severity):
    return Complaint(id=cid, competitor=competitor, problem="p", quote="q", severity=severity,
                     chunk_id="c", url="u", source="hn")


def test_score_uses_reach_severity_and_unmet():
    complaints = {c.id: c for c in [complaint("1", "A", 3), complaint("2", "B", 3), complaint("3", "B", 3)]}
    gap = Gap(title="t", description="d", complaint_ids=["1", "2", "3"], competitors=["A", "B"],
              claims=[Claim(competitor="A", quote="q", url="u")], checked=["A", "B"])
    analyze.score(gap, complaints, total_competitors=4)
    assert (gap.reach, gap.severity, gap.unmet, gap.score) == (0.5, 1.0, 0.5, 65.0)


def test_unread_vendor_sites_do_not_count_as_unmet():
    complaints = {"1": complaint("1", "A", 3)}
    gap = Gap(title="t", description="d", complaint_ids=["1"], competitors=["A", "B"])
    assert analyze.score(gap, complaints, 2).unmet == 0.0
    gap.checked, gap.claims = ["A"], [Claim(competitor="A", quote="q", url="u")]
    assert analyze.score(gap, complaints, 2).unmet == 0.0
    gap.claims = []
    assert analyze.score(gap, complaints, 2).unmet == 1.0


def test_gate_needs_enough_quotes_products_and_documents():
    complaints = {i: complaint(i, "A", 1) for i in "123"}
    for i, c in complaints.items():
        c.url = f"u{i}"
    gap = Gap(title="t", description="d", complaint_ids=["1", "2", "3"], competitors=["A"])
    assert not analyze.passes_gate(gap, complaints, 3, 2, 3)
    gap.competitors = ["A", "B"]
    assert analyze.passes_gate(gap, complaints, 3, 2, 3)
    complaints["3"].url = "u1"
    assert not analyze.passes_gate(gap, complaints, 3, 2, 3)


def run(cfg, llm, sources):
    graph = build_graph(cfg, llm, sources, FakeModels(), log=lambda *_: None)
    return graph.invoke({"market": "AI code review"})


def test_searches_again_until_the_gap_has_enough_evidence(tmp_path):
    cfg = Config(min_gaps=1, max_rounds=3, data_dir=tmp_path)
    sources, llm = FakeSources(), FakeLLM()
    state = run(cfg, llm, sources)

    # Round 1 gives 2 quotes (gate is 3), so a second round must happen, and no third.
    assert state["round"] == 2
    assert sorted(sources.rounds_seen) == [("Alpha", 1), ("Alpha", 2), ("Beta", 1), ("Beta", 2)]
    gap = state["gaps"][0]
    assert gap.passed and len(gap.complaint_ids) == 4
    assert [c.competitor for c in gap.claims] == ["Alpha"] and gap.unmet == 0.5
    assert "Noisy reviews (score" in state["report"]
    assert len({c.id for c in state["candidates"]}) == len(state["candidates"])

    stats = run_stats(cfg, state, llm, 1.0, {})
    assert stats["verified"] == 4 and stats["gaps_passed"] == 1
    out = save_run(cfg, state, stats)
    assert json.loads((out / "run.json").read_text())["stats"]["documents"] == 6


def test_stops_at_max_rounds_and_reports_no_gap(tmp_path):
    cfg = Config(min_gaps=1, max_rounds=2, data_dir=tmp_path)
    state = run(cfg, FakeLLM(supported=False), FakeSources())
    assert state["round"] == 2 and state["gaps"] == []
    assert "No gap met the evidence bar" in state["report"]
    assert len(state["rejected"]) == 4


def test_round_two_reads_only_new_passages(tmp_path):
    class Spy(FakeLLM):
        sent = []

        def ask(self, prompt, schema, system=""):
            if schema is Extraction:
                self.sent += re.findall(r"^\[(\w+-\d+)\]", prompt, re.M)
            return super().ask(prompt, schema, system)

    class Praise(FakeSources):  # nothing to complain about, so no candidates mark a passage
        def hacker_news(self, c, limit, round_no=1):
            return [document(c.name, "hn", f"{c.name} works well for us, note {round_no}.", round_no)]

    llm = Spy()
    run(Config(max_rounds=2, data_dir=tmp_path), llm, Praise())
    assert len(llm.sent) == 4 and len(set(llm.sent)) == 4


def test_bracketed_ids_from_the_llm_are_accepted():
    answer = Extraction(complaints=[{"chunk_id": "[ab-0]", "problem": "p", "quote": "q", "severity": 1}])
    assert answer.complaints[0].chunk_id == "ab-0"
    assert Verdicts(verdicts=[{"id": " [ab] ", "supported": True, "reason": ""}]).verdicts[0].id == "ab"
    assert Themes(themes=[{"title": "t", "description": "d",
                           "complaint_ids": ["[ab]"]}]).themes[0].complaint_ids == ["ab"]


def test_judge_reason_is_not_counted_as_a_verbatim_failure():
    rejected = [Rejection(complaint=complaint("1", "A", 1), reason="judge: not a verbatim complaint")]
    state = {"documents": [], "competitors": [], "round": 1, "rejected": rejected}
    stats = run_stats(Config(), state, FakeLLM(), 1.0, {})
    assert (stats["rejected_not_verbatim"], stats["rejected_by_judge"]) == (0, 1)
