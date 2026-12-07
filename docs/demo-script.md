# Record the citation demo

## Before recording

In the project environment, run `python -m evaluation.fetch_public`. Import the five downloaded PDFs from `evaluation/public/pdfs/` as stored attachments in a separate Zotero profile with its own data directory. Retrieve their parent metadata so the paper titles appear on screen.

Copy `config.example.toml` to `config.demo.local.toml`. Set `paths.zotero_storage` and `paths.zotero_sqlite` to the demo profile's storage folder and database. Give `paths.qdrant_path` a new directory for the demo index. Run `python -m indexer.build_index --config config.demo.local.toml`. Point the Claude Desktop server's `ZOTERO_RAG_CONFIG` at the absolute path to this configuration and restart the client.

## Claude Desktop recording

| Time | On screen |
|---|---|
| 0–4 s | Submit “Whose photograph appeared over the letters in the face-based P300 spelling experiment? Show me the passage and PDF page.” |
| 4–9 s | Expand `search_papers`. Show the result titled *Use of a Green Familiar Faces Paradigm Improves P300-Speller Brain-Computer Interface Performance*. |
| 9–14 s | Show `get_paper_context` with the result's `zotero_key` and `page=3`. Highlight “a familiar face (David Beckham)” in the methods passage. |
| 14–18 s | Hold on the answer “The researchers used a photograph of David Beckham. Li et al. (2015), PDF p. 3.” |

Check the source PDF before recording. The methods on physical page 3 identify the photograph in the description of the first spelling condition. The public dataset marks this passage under `li-portrait`. Save the finished clip as `docs/assets/demo.gif`. [Li, Liu, Li and Bai (2015)](https://doi.org/10.1371/journal.pone.0130325) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
