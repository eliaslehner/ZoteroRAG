import logging

from indexer.extract import collect_papers


def test_collect_papers_recognizes_mixed_case_extensions_and_orders_keys(tmp_path):
    for key, name in (("TEST0002", "Second.PDF"), ("TEST0001", "First.PdF")):
        folder = tmp_path / key
        folder.mkdir()
        (folder / name).touch()
        (folder / "not-a-file.pdf").mkdir()
        (folder / "archived.pdf.bak").touch()

    papers = collect_papers(tmp_path)

    assert [(paper.zotero_key, paper.filename) for paper in papers] == [
        ("TEST0001", "First.PdF"), ("TEST0002", "Second.PDF")
    ]


def test_collect_papers_selects_first_casefolded_filename_and_logs_duplicates(tmp_path, caplog):
    folder = tmp_path / "TEST0001"
    folder.mkdir()
    for filename in ("B.pdf", "c.PDF", "a.PdF"):
        (folder / filename).touch()

    with caplog.at_level(logging.WARNING, logger="indexer.extract"):
        paper, = collect_papers(tmp_path)

    assert paper.pdf_path == folder / "a.PdF"
    assert "Attachment TEST0001 contains 3 PDFs. Using a.PdF." in caplog.messages
