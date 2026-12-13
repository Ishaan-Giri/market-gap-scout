from fakes import FakeLLM
from gapscout import verify
from gapscout.models import Chunk, Complaint

TEXT = "Honestly the tool “floods every pull request” with noise and we turned it off."


def complaint(cid, quote, chunk_id="c1"):
    return Complaint(id=cid, competitor="Alpha", problem="noise", quote=quote, severity=2,
                     chunk_id=chunk_id, url="u", source="hn")


def test_quote_match_ignores_case_space_and_curly_quotes():
    assert verify.quote_in_text('the tool "floods every   PULL request"', TEXT)
    assert verify.quote_in_text("...with noise and we turned it off.", TEXT)


def test_paraphrase_and_too_short_quotes_fail():
    assert not verify.quote_in_text("the tool floods all pull requests", TEXT)
    assert not verify.quote_in_text("with noise", TEXT)


def test_check_verbatim_explains_each_rejection():
    chunks = {"c1": Chunk(id="c1", competitor="Alpha", source="hn", url="u", text=TEXT)}
    kept, rejected = verify.check_verbatim(
        [complaint("a", "with noise and we turned it off"),
         complaint("b", "it deleted our whole production database"),
         complaint("c", "with noise and we turned it off", "nope")], chunks)
    assert [c.id for c in kept] == ["a"]
    assert {r.complaint.id: r.reason for r in rejected} == {
        "b": "quote is not verbatim in the passage",
        "c": "cites a passage that does not exist"}


def test_judge_rejects_unsupported_and_missing_verdicts():
    chunks = {"c1": Chunk(id="c1", competitor="Alpha", source="hn", url="u", text=TEXT)}
    items = [complaint("a", "with noise and we turned it off")]
    kept, rejected = verify.judge(items, chunks, FakeLLM(supported=False))
    assert not kept and rejected[0].reason == "judge: fake"

    class Silent:
        def ask(self, prompt, schema, system=""):
            return schema(verdicts=[])

    kept, rejected = verify.judge(items, chunks, Silent())
    assert not kept and "no verdict" in rejected[0].reason


def test_part_of_a_quote_from_the_same_page_is_a_repeat():
    seen = [(verify.bare_quote("Snyk is good, but it is far too expensive."), "u1")]
    assert verify.is_repeat("but it is far too expensive", "u1", seen)
    assert not verify.is_repeat("but it is far too expensive", "u2", seen)
    assert verify.is_repeat("Snyk is good, but it is far too expensive", "u2", seen)
    assert not verify.is_repeat("the scans are also very slow", "u1", seen)
