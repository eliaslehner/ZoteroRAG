import json
import sqlite3
from contextlib import closing
from dataclasses import replace

from indexer.config import PathsConfig
from indexer.extract import Paper
from indexer.metadata import enrich_papers


def create_database(db):
    db.executescript("""
        CREATE TABLE items (itemID INTEGER PRIMARY KEY, key TEXT);
        CREATE TABLE itemAttachments (itemID INTEGER, parentItemID INTEGER);
        CREATE TABLE itemData (itemID INTEGER, fieldID INTEGER, valueID INTEGER);
        CREATE TABLE fields (fieldID INTEGER, fieldName TEXT);
        CREATE TABLE itemDataValues (valueID INTEGER, value TEXT);
        CREATE TABLE creators (creatorID INTEGER, firstName TEXT, lastName TEXT);
        CREATE TABLE creatorTypes (creatorTypeID INTEGER, creatorType TEXT);
        CREATE TABLE itemCreators (itemID INTEGER, creatorID INTEGER, creatorTypeID INTEGER,
                                   orderIndex INTEGER);
        INSERT INTO items VALUES (1, 'PARENT01'), (2, 'ATTACH01'), (3, 'ATTACH02');
        INSERT INTO itemAttachments VALUES (2, 1), (3, 1);
        INSERT INTO fields VALUES (1, 'title'), (2, 'date'), (3, 'extra'), (4, 'citationKey');
        INSERT INTO itemData VALUES (1, 1, 1), (1, 2, 2), (1, 3, 3), (2, 1, 4);
        INSERT INTO itemDataValues VALUES (1, 'Parent title'), (2, '0000-00-00 Fall 2019'),
                                          (3, 'Citation Key: PinnedExample'), (4, 'Attachment');
        INSERT INTO creators VALUES (1, 'B', 'Second'), (2, '', 'Group'), (3, 'E', 'Editor');
        INSERT INTO creatorTypes VALUES (1, 'author'), (2, 'editor');
        INSERT INTO itemCreators VALUES (1, 1, 1, 1), (1, 3, 2, 0), (1, 2, 1, 0);
    """)


def test_parent_metadata_and_source_precedence(tmp_path):
    path = tmp_path / "zotero.sqlite"
    with closing(sqlite3.connect(path)) as db:
        create_database(db)
    export = tmp_path / "csl.json"
    export.write_text(json.dumps([
        {"id": "PARENT01", "title": "Export title", "DOI": "10.0000/example"},
        {"id": "PARENT03", "title": "Matched by filename", "author": [{"family": "Doe"}],
         "issued": {"date-parts": [[2021]]}},
    ]))
    paths = PathsConfig(tmp_path, export, tmp_path, None, path)
    papers = [Paper(key, tmp_path / name, name) for key, name in [
        ("ATTACH01", "renamed.pdf"),
        ("ATTACH02", "scan.pdf"),
        ("ATTACH03", "Doe - 2021 - Example.pdf"),
        ("ATTACH04", "Jones - 2020 - Filename title.pdf"),
    ]]
    assert enrich_papers(papers, paths) == {"sqlite": 2, "csl": 1, "filename": 1}
    for paper in papers[:2]:
        assert paper.title == "Parent title"
        assert paper.year == 2019
        assert paper.authors == ["Group", "Second, B"]
        assert paper.doi == "10.0000/example"
        assert paper.citation_key == "PinnedExample"
    assert papers[2].title == "Matched by filename"
    assert papers[2].citation_key is None
    assert papers[3].title == "Filename title"
    assert papers[3].year == 2020
    assert papers[3].citation_key is None
    assert enrich_papers(papers[:1], replace(paths, zotero_sqlite=None))["filename"] == 1
    assert papers[0].doi is None


def test_read_committed_metadata_from_open_wal(tmp_path):
    path = tmp_path / "zotero.sqlite"
    paths = PathsConfig(tmp_path, None, tmp_path, None, path)
    paper = Paper("ATTACH01", tmp_path / "sample.pdf", "sample.pdf")
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("PRAGMA journal_mode = WAL")
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        create_database(writer)
        writer.execute("INSERT INTO itemData VALUES (1, 4, 5)")
        writer.execute("INSERT INTO itemDataValues VALUES (5, 'NativeKey')")
        writer.commit()
        writer.execute("UPDATE itemDataValues SET value='Uncommitted' WHERE valueID=1")
        assert (tmp_path / "zotero.sqlite-wal").is_file()
        assert enrich_papers([paper], paths)["sqlite"] == 1
        assert paper.title == "Parent title"
        assert paper.citation_key == "NativeKey"
        writer.rollback()


def test_missing_optional_database_uses_filename(tmp_path):
    paths = PathsConfig(tmp_path, None, tmp_path, None, tmp_path / "missing.sqlite")
    paper = Paper("ATTACH01", tmp_path / "unstructured.pdf", "unstructured.pdf")
    assert enrich_papers([paper], paths)["filename"] == 1
    assert paper.title == "unstructured"
    assert paper.authors == []
    assert paper.year is None
    assert not paths.zotero_sqlite.exists()
