"""Tests for the rules that stop editions repeating themselves.

  Gate 5f   contrarian rotation   - the contrarian's publisher rotates
  Gate 10a  recycled citations    - nothing the last 4 editions cited
  Gate 3    editorial length      - the rejection names the gap
  read_memory / opening turn      - the rules are stated up front

Gates 5f and 10a only enforce themselves while there is something to
swap in, and name reads for the loop to pin when nothing spare has been
read. Both halves are tested: a gate the agent cannot satisfy would pin
it to a refused publish, which is how the 2026-10-18 run failed.

Unlike test_publish_gates.py, the history here is synthetic - written
to a scratch directory - so a newly published edition cannot change
these outcomes.

Run with:  python3 scripts/tests/test_rotation_and_recycling.py
"""
import atexit
import json
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import Results, load_agent_sharp  # noqa: E402

agent = load_agent_sharp()

_TMP = Path(tempfile.mkdtemp(prefix="agent_sharp_rotation_"))
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)
agent.AGENT_DIR = _TMP
agent.INDEX_FILE = _TMP / "index.json"

RECENT = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()

# This week's pieces: four distinct trusted domains, as in the other
# gate tests, plus one spare to swap in.
LENNY = "https://www.lennysnewsletter.com/p/some-real-piece"
SVPG = "https://www.svpg.com/articles/a-second-piece"
TALK = "https://www.producttalk.org/2026/09/a-third-piece"
MTP = "https://www.mindtheproduct.com/2026/09/fourth-piece"
SPARE = "https://www.reforge.com/blog/a-spare-piece"

# Pieces earlier editions cited.
OLD_EVANS = "https://www.ben-evans.com/benedictevans/2026/9/3/ai-tools-and-transformation"
OLD_STRAT = "https://stratechery.com/2026/an-old-contrarian/"
TOO_OLD = "https://www.exponentialview.co/p/five-editions-ago"


def past(date, must_reads, contrarian, hook, audience, headline):
    return {
        "edition": date,
        "headline_theme": headline,
        "target_audience": audience,
        "hook_source": hook,
        "editorial": "x",
        "must_reads": [
            {"title": t, "url": u, "source": s, "why": "w"}
            for t, u, s in must_reads
        ],
        "contrarian": {"title": contrarian[0], "url": contrarian[1],
                       "source": contrarian[2], "note": "n"},
    }


# Newest first, as index.json lists them. Headlines share no words with
# the test edition's, so the theme gate stays out of the way.
HISTORY = [
    past("2026-01-25",
         [("AI, tools and transformation", OLD_EVANS, "Benedict Evans")],
         ("An old contrarian", OLD_STRAT, "Stratechery"),
         "SVPG", "Staff PM", "Pricing ladders reward loyal buyers"),
    past("2026-01-18",
         [("Hiring loops", "https://www.svpg.com/articles/hiring", "SVPG")],
         ("Another view", "https://www.ben-evans.com/x", "Benedict Evans"),
         "Lenny's Newsletter", "Senior PM", "Hiring loops slow everything"),
    past("2026-01-11",
         [("Roadmaps", "https://www.svpg.com/articles/roadmaps", "SVPG")],
         ("Bloomberg take", "https://www.bloomberg.com/news/x", "Bloomberg"),
         "SVPG", "Lead/Principal PM", "Roadmaps as contracts"),
    past("2026-01-04",
         [("Onboarding", "https://www.svpg.com/articles/onboarding", "SVPG")],
         ("Ft take", "https://www.ft.com/content/x", "FT"),
         "SVPG", "Staff PM", "Onboarding funnels leak"),
    past("2025-12-28",
         [("Five editions ago", TOO_OLD, "Exponential View")],
         ("Old atlantic", "https://www.theatlantic.com/x", "The Atlantic"),
         "SVPG", "Senior PM", "Budget season games"),
]


def reset(read=(LENNY, SVPG, TALK, MTP), seen=(), titles=None):
    """Write the synthetic history and a clean run state.

    read: URLs fetched this run. seen: URLs seen in a feed but not read.
    """
    for stale in _TMP.glob("*.json"):
        stale.unlink()
    for ed in HISTORY:
        (_TMP / f"{ed['edition']}.json").write_text(json.dumps(ed))
    agent.INDEX_FILE.write_text(json.dumps({"editions": [
        {"date": ed["edition"], "headline_theme": ed["headline_theme"],
         "file": f"agent/{ed['edition']}.json"}
        for ed in HISTORY
    ]}))
    for state in (agent.SEEN_SOURCES, agent.FETCHED_TEXT,
                  agent.FETCHED_URLS, agent.TOOL_RESULTS_LOG,
                  agent.TOOL_CALL_COUNTS):
        state.clear()
    agent.TOOL_CALL_COUNTS.update(
        {"fetch_feeds": 4, "web_search": 3, "fetch_article": 3}
    )
    for url in list(read) + list(seen):
        agent.SEEN_SOURCES[url] = {
            "title": (titles or {}).get(url, "T"), "source": "S", "date": RECENT,
        }
    for url in read:
        agent.FETCHED_TEXT[url] = "body"
        agent.FETCHED_URLS[url] = "fetched successfully"


def edition(**overrides):
    """An edition that clears every gate against HISTORY: audience and
    hook_source are the ones the history leaves free."""
    base = dict(
        headline_theme="Discovery habits beat feature velocity",
        editorial=" ".join(["Teams keep shipping features nobody asked for."] * 40),
        must_reads=[
            {"title": "A", "url": LENNY, "source": "Lenny's Newsletter",
             "why": "The author is right that discovery is a habit, not a phase."},
            {"title": "B", "url": SVPG, "source": "SVPG",
             "why": "Wrong on cadence, right that outcomes beat output."},
            {"title": "C", "url": TALK, "source": "Product Talk",
             "why": "The sharpest case against velocity worship this month."},
        ],
        key_takeaways=["one", "two", "three"],
        pm_homework=["do a thing", "do another thing", "and a third"],
        contrarian={"title": "D", "url": MTP, "source": "Mind the Product",
                    "note": "Argues the opposite and mostly lands the point."},
        target_audience="Lead/Principal PM",
        hook_source="Product Talk",
    )
    base.update(overrides)
    return base


def publish(**overrides):
    return agent.tool_publish_edition(**edition(**overrides))


def must_reads_with(url, title="A"):
    """The default must_reads with the first one swapped for url."""
    mrs = edition()["must_reads"]
    mrs[0] = dict(mrs[0], url=url, title=title)
    return mrs


def rejected_for(result, needle):
    return (
        isinstance(result, dict)
        and str(result.get("error", "")).startswith("Refusing to publish")
        and needle in result["error"]
    )


def published(result):
    return isinstance(result, dict) and result.get("status") == "published"


def main():
    r = Results()

    print("--- baseline ---")
    reset()
    out = publish()
    r.check("a clean edition publishes against the synthetic history",
            published(out), out.get("error"))

    print("\n--- Gate 10a: recycled citations ---")
    reset(read=(OLD_EVANS, SVPG, TALK, MTP, SPARE))
    out = publish(must_reads=must_reads_with(OLD_EVANS))
    r.check("a must_read cited last week is rejected",
            rejected_for(out, "already appeared"), out.get("error"))
    r.check("the error names the edition that cited it",
            "2026-01-25" in str(out.get("error")), out.get("error"))
    r.check("with a spare piece read, the fix is a swap: no read is pinned",
            out.get("unread_urls") == [], out.get("unread_urls"))
    r.check("the digest in the error offers the spare, not the repeat",
            SPARE in out["error"].split("Readers have seen")[1]
            and OLD_EVANS not in out["error"].split("Readers have seen")[1],
            out["error"][-400:])

    reset(read=(OLD_EVANS, SVPG, TALK, MTP), seen=(SPARE,))
    out = publish(must_reads=must_reads_with(OLD_EVANS))
    r.check("with nothing spare read, the rejection names a read to pin",
            rejected_for(out, "already appeared")
            and out.get("unread_urls") == [SPARE], out.get("unread_urls"))

    reset(read=(OLD_EVANS, SVPG, TALK, MTP))
    out = publish(must_reads=must_reads_with(OLD_EVANS))
    r.check("with nothing fresh to swap in, the repeat is allowed",
            published(out), out.get("error"))

    reset(read=(LENNY, SVPG, TALK, MTP, SPARE))
    out = publish(must_reads=must_reads_with(
        LENNY, title="AI, tools and transformation"))
    r.check("the same piece under a different URL is caught by title",
            rejected_for(out, "already appeared"), out.get("error"))

    reset(read=(LENNY, OLD_STRAT, SVPG, TALK, SPARE))
    out = publish(contrarian={"title": "An old contrarian", "url": OLD_STRAT,
                              "source": "Mind the Product", "note": "n" * 40})
    r.check("a recycled contrarian is rejected too",
            rejected_for(out, "already appeared"), out.get("error"))

    reset(read=(TOO_OLD, SVPG, TALK, MTP, SPARE))
    out = publish(must_reads=must_reads_with(TOO_OLD))
    r.check("a piece last cited five editions ago may return",
            published(out), out.get("error"))

    print("\n--- recycled pieces are not offered or counted ---")
    reset(read=(OLD_EVANS, LENNY, SVPG, TALK), seen=(MTP,))
    r.check("a read but recycled piece is not a citable read",
            OLD_EVANS not in agent._read_citable_sources(),
            agent._read_citable_sources())
    reset(read=(LENNY,), seen=(OLD_EVANS, MTP))
    r.check("a seen but recycled piece is not offered for a read",
            agent._unread_citable_sources() == [MTP],
            agent._unread_citable_sources())

    # Four pieces read, one of them recycled: only three count, so once
    # the budget is spent the loop must pin another read, not a publish
    # the recycling gate would refuse.
    reset(read=(OLD_EVANS, LENNY, SVPG, TALK), seen=(MTP,))
    agent.TOOL_CALL_COUNTS.clear()
    agent.TOOL_CALL_COUNTS.update(
        {"fetch_feeds": 3, "web_search": 3, "read_memory": 3}
    )
    r.check("budget spent with a recycled read: the pin is a fresh read",
            agent._budget_pin(0) == "fetch_article", agent._budget_pin(0))

    print("\n--- Gate 5f: contrarian rotation ---")
    reset(read=(LENNY, SVPG, TALK, MTP, SPARE))
    out = publish(contrarian={"title": "D", "url": MTP,
                              "source": "Stratechery", "note": "n" * 40})
    r.check("last week's contrarian source is rejected",
            rejected_for(out, "was the contrarian"), out.get("error"))

    reset(read=(LENNY, SVPG, TALK, MTP, SPARE))
    out = publish(contrarian={"title": "D", "url": MTP,
                              "source": "benedict evans", "note": "n" * 40})
    r.check("two weeks ago, matched case-insensitively, is rejected",
            rejected_for(out, "was the contrarian"), out.get("error"))

    reset(read=(LENNY, SVPG, TALK, MTP, SPARE))
    out = publish(contrarian={"title": "D", "url": MTP,
                              "source": "Bloomberg", "note": "n" * 40})
    r.check("three editions ago is outside the lookback and passes",
            not rejected_for(out, "was the contrarian"), out.get("error"))

    reset(read=(LENNY, SVPG, TALK, MTP), seen=(SPARE,))
    out = publish(contrarian={"title": "D", "url": MTP,
                              "source": "Stratechery", "note": "n" * 40})
    r.check("with nothing spare read, the rejection names a read to pin",
            rejected_for(out, "was the contrarian")
            and out.get("unread_urls") == [SPARE], out.get("unread_urls"))

    reset(read=(LENNY, SVPG, TALK, MTP))
    out = publish(contrarian={"title": "D", "url": MTP,
                              "source": "Stratechery", "note": "n" * 40})
    r.check("with nothing to swap in, the repeat source is allowed",
            published(out), out.get("error"))

    print("\n--- Gate 3: the length rejection names the gap ---")
    reset()
    out = publish(editorial=" ".join(["word"] * 238))
    r.check("a short editorial is told how far short it is",
            rejected_for(out, "12 words short of the minimum"), out.get("error"))
    r.check("and is given the target, not the floor",
            "Aim for 320-380" in str(out.get("error")), out.get("error"))
    reset()
    out = publish(editorial=" ".join(["word"] * 520))
    r.check("a long editorial is told how far over it is",
            rejected_for(out, "20 words over the maximum"), out.get("error"))

    print("\n--- the rules are stated up front ---")
    reset()
    rules = agent._rules_this_week()
    r.check("the free audience is the one the last two editions left",
            rules["target_audience_options"] == ["Lead/Principal PM"],
            rules["target_audience_options"])
    r.check("the blocked hook sources are the last two",
            rules["hook_source_not_allowed"] == ["svpg", "lenny's newsletter"],
            rules["hook_source_not_allowed"])
    r.check("the blocked contrarian sources are the last two",
            rules["contrarian_source_not_allowed"]
            == ["stratechery", "benedict evans"],
            rules["contrarian_source_not_allowed"])
    r.check("do_not_cite covers four editions, contrarians included",
            OLD_EVANS in rules["do_not_cite"] and OLD_STRAT in rules["do_not_cite"]
            and TOO_OLD not in rules["do_not_cite"], rules["do_not_cite"])

    memory = agent.tool_read_memory()
    r.check("read_memory carries the rules",
            memory.get("rules_this_week") == rules, list(memory))
    r.check("read_memory shows each edition's contrarian",
            memory["editions"][0]["contrarian"]["source"] == "Stratechery",
            memory["editions"][0].get("contrarian"))

    text = agent._rules_this_week_text()
    r.check("the opening-turn text names the allowed audience and blocked sources",
            "Lead/Principal PM" in text and "stratechery" in text
            and "lenny's newsletter" in text, text)
    r.check("but leaves the URL list to read_memory",
            OLD_EVANS not in text, text)

    return r.report()


if __name__ == "__main__":
    sys.exit(main())
