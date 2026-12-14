import json

from fastapi.testclient import TestClient

from app.api import create_app
from app.extraction import GuidedRange, Guidance, extract_guidance, qoq_table
from app.pipeline import RAGPipeline
from evals.metrics import field_prf, page_recall, percentile
from tests.conftest import KeywordReranker, fake_chat

Q2_JSON = json.dumps({
    "revenue_growth": {"low": 3, "high": 4, "unit": "%", "basis": "constant currency",
                       "quote": "raising our FY27 revenue growth guidance to 3% to 4%",
                       "citation": "[ACME Q2FY27 transcript p.2]"},
    "operating_margin": {"low": 20, "high": 22, "unit": "%", "quote": "Operating margin guidance remains 20% to 22%",
                         "citation": "[ACME Q2FY27 transcript p.2]"},
    "capex": {"low": 2500, "high": 2500, "unit": "INR crore", "quote": "Capex will be around INR 2,500 crore",
              "citation": "[ACME Q2FY27 transcript p.42]"},  # fabricated page: must be dropped
    "headcount": None,
    "commentary": "Management raised growth guidance [ACME Q2FY27 transcript p.2].",
})


def _pipe(retriever, llm):
    return RAGPipeline(retriever, llm, retriever.embeddings, reranker=KeywordReranker())


def test_extraction_repairs_bad_json_and_drops_unverifiable_values(retriever):
    llm = fake_chat("Here is the guidance: {not json", Q2_JSON)
    g = extract_guidance(_pipe(retriever, llm), "acme", "Q2FY27")

    assert llm.calls == 2  # one repair round
    assert (g.company, g.quarter) == ("ACME", "Q2FY27")
    assert (g.revenue_growth.low, g.revenue_growth.high) == (3, 4)
    assert g.capex is None and "capex" in g.warnings[0]
    assert g.headcount is None


def test_qoq_table_marks_raised_unchanged_and_new():
    r = lambda lo, hi, unit="%": GuidedRange(low=lo, high=hi, unit=unit, quote="q", citation="[c]")  # noqa: E731
    q1 = Guidance(company="ACME", quarter="Q1FY27", revenue_growth=r(1, 3), operating_margin=r(20, 22))
    q2 = Guidance(company="ACME", quarter="Q2FY27", revenue_growth=r(3, 4), operating_margin=r(20, 22),
                  headcount=r(15000, 15000, "employees"))
    rows = {row["field"]: row for row in qoq_table([q2, q1])}  # input order shouldn't matter
    assert rows["revenue_growth"]["change"] == "raised"
    assert rows["revenue_growth"]["from"] == "1-3 %"
    assert rows["operating_margin"]["change"] == "unchanged"
    assert rows["headcount"]["change"] == "new"
    assert rows["capex"]["change"] == "not guided"


def test_api_ask_and_guidance(retriever):
    llm = fake_chat("Guidance 3-4% [ACME Q2FY27 transcript p.2]", Q2_JSON)
    client = TestClient(create_app(lambda: _pipe(retriever, llm)))

    r = client.post("/ask", json={"question": "FY27 revenue guidance?", "company": "ACME", "quarter": "q2fy27"})
    assert r.status_code == 200 and r.json()["citations"] == ["[ACME Q2FY27 transcript p.2]"]

    g = client.get("/guidance/acme", params={"quarters": ["Q2FY27"]})
    assert g.status_code == 200
    body = g.json()
    assert body["quarters"][0]["revenue_growth"]["high"] == 4
    assert body["changes"] == []  # one quarter: nothing to compare

    assert client.get("/guidance/NOPE").status_code == 404
    assert client.post("/ask", json={"question": "x"}).status_code == 422


def test_field_level_prf():
    pred = Guidance(company="A", quarter="Q1FY27",
                    revenue_growth=GuidedRange(low=3, high=4, unit="%", quote="q"),          # correct
                    operating_margin=GuidedRange(low=18, high=20, unit="%", quote="q"),     # wrong
                    capex=GuidedRange(low=100, high=100, unit="INR crore", quote="q"))      # not in label
    gold = {"company": "A", "quarter": "Q1FY27",
            "revenue_growth": {"low": 3.2, "high": 4, "unit": "%"},
            "operating_margin": {"low": 20, "high": 22, "unit": "%"},
            "capex": None,
            "headcount": {"low": 5000, "high": 5000, "unit": "employees"}}                 # missed
    m = field_prf([pred], [gold])["micro"]
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 2)
    assert round(m["precision"], 3) == 0.333 and m["recall"] == 1 / 3


def test_small_metrics():
    assert percentile([1, 2, 3, 4, 100], 95) == 100 and percentile([1, 2, 3], 50) == 2
    assert page_recall(["[a]", "[b]"], ["[a]", "[c]"]) == 0.5
    assert page_recall([], ["[a]"]) is None
