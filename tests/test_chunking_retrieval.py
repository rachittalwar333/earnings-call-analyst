import pytest

from app.chunking import chunk_documents, fixed_size, recursive, structure
from app.documents import normalize_quarter, parse_filename, quarter_sort_key
from app.retrieval import rrf_fuse
from tests.conftest import ACME_Q2_TRANSCRIPT, BETA_Q2_RESULTS, DOCS


def test_structure_chunking_follows_speaker_turns():
    chunks = structure(ACME_Q2_TRANSCRIPT, size=200, overlap=20)
    speakers = [c.speaker for c in chunks]
    assert "Moderator" in speakers and "Vikram Iyer" in speakers
    assert "Rahul Mehta" in speakers  # "Rahul Mehta - Example Securities:" -> name only
    for c in chunks:
        if c.speaker:  # whole turns contain "Name ... :"; pieces of a split turn get a "Name: " prefix
            assert c.speaker in c.text
    # The guidance answer is on page 2 of the transcript
    guidance = next(c for c in chunks if "raising our FY27" in c.text)
    assert guidance.page == 2 and guidance.label == "[ACME Q2FY27 transcript p.2]"


def test_structure_merges_short_turns_so_question_stays_with_answer():
    chunks = structure(ACME_Q2_TRANSCRIPT, size=1000, overlap=50)
    qa = next(c for c in chunks if "What is your revenue growth guidance" in c.text)
    assert "raising our FY27 revenue growth guidance" in qa.text


def test_structure_splits_results_release_at_headings():
    chunks = structure(BETA_Q2_RESULTS, size=60, overlap=0)
    outlook = next(c for c in chunks if "4% to 5%" in c.text)
    assert outlook.speaker == "Outlook"


@pytest.mark.parametrize("chunker", [fixed_size, recursive, structure])
def test_every_strategy_respects_size_and_keeps_metadata(chunker):
    chunks = chunker(ACME_Q2_TRANSCRIPT, 150, 20)
    assert chunks and all(len(c.text) <= 150 for c in chunks)
    assert all((c.company, c.quarter, c.doc_type) == ("ACME", "Q2FY27", "transcript") for c in chunks)
    assert {c.page for c in chunks} <= {1, 2, 3}
    assert len({c.id for c in chunks}) == len(chunks)


def test_filenames_and_quarters():
    from pathlib import Path

    assert parse_filename(Path("infy_q2fy27_transcript.pdf")) == ("INFY", "Q2FY27", "transcript")
    with pytest.raises(ValueError):
        parse_filename(Path("INFY_2027_call.pdf"))
    assert normalize_quarter("q4fy26") == "Q4FY26"
    assert sorted(["Q1FY27", "Q4FY26", "Q3FY26"], key=quarter_sort_key) == ["Q3FY26", "Q4FY26", "Q1FY27"]


def test_rrf():
    assert [d for d, _ in rrf_fuse([["a", "b"], ["b", "c"]])][0] == "b"


def test_filters_isolate_company_and_quarter(retriever):
    hits = retriever.search("revenue growth guidance FY27", company="acme", quarter="Q1FY27", k=20)
    assert hits and all((h.company, h.quarter) == ("ACME", "Q1FY27") for h in hits)
    beta = retriever.search("revenue growth", company="BETA", doc_type="results", k=20)
    assert beta and all(h.company == "BETA" for h in beta)
    assert retriever.quarters("ACME") == ["Q1FY27", "Q2FY27"]


def test_chunk_documents_rejects_unknown_strategy():
    with pytest.raises(ValueError):
        chunk_documents(DOCS, "semantic")
