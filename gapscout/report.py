"""Turn the final state into Markdown."""


def render(state: dict) -> str:
    complaints = {c.id: c for c in state.get("complaints", [])}
    documents = {d.id: d for d in state.get("documents", [])}
    passed = [g for g in state.get("gaps", []) if g.passed]
    weak = [g for g in state.get("gaps", []) if not g.passed]
    lines = [
        f"# Market gaps: {state['market']}", "",
        f"Products studied: {', '.join(c.name for c in state['competitors'])}", "",
        f"{len(documents)} documents, {len(complaints)} verified complaints, "
        f"{len(state.get('rejected', []))} rejected.", "",
        "## Gaps with enough evidence", "",
    ]
    if not passed:
        lines += ["No gap met the evidence bar.", ""]
    for number, gap in enumerate(passed, 1):
        unmet = (f"{gap.unmet:.2f} ({len(gap.checked)} of {len(gap.competitors)} vendor sites read)"
                 if gap.checked else "not checked (no vendor site could be read)")
        lines += [
            f"### {number}. {gap.title} (score {gap.score})", "", gap.description, "",
            f"Reach {gap.reach:.2f}, severity {gap.severity:.2f}, unmet {unmet}. "
            f"Affects: {', '.join(gap.competitors)}.", "",
        ]
        for cid in gap.complaint_ids:
            c = complaints[cid]
            quote = " ".join(c.quote.split())
            lines.append(f"- {c.competitor}: \"{quote}\" ([{c.source}]({c.url}))")
        if gap.claims:
            lines += ["", "Vendors that say they solve it:"]
            lines += [f"- {x.competitor}: \"{' '.join(x.quote.split())}\" ([site]({x.url}))"
                      for x in gap.claims]
        lines.append("")
    if weak:
        lines += ["## Weak signals (not enough evidence)", ""]
        lines += [f"- {g.title}: {len(g.complaint_ids)} quote(s) from {len(g.competitors)} product(s)"
                  for g in weak]
        lines.append("")
    return "\n".join(lines)
