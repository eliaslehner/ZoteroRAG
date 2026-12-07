<p align="center"><img src="docs/assets/icon.png" width="104" height="104" alt="A bracket marking a passage on a page"></p>

# Zotero RAG MCP

Find the passage behind a claim in an English manuscript. Enter the claim or a research question in the terminal to search your Zotero PDFs. Each hit includes the source text, attachment key and PDF page range. An agent can retrieve the same evidence through a stdio MCP client.

[Quickstart](#quickstart) · [MCP tools](#mcp-tools) · [Compare embedding models](docs/evaluation.md) · [Configuration](config.example.toml)

For example, a draft might say that moving visual feedback improved accuracy. Search for the claim, narrow the results to the cited paper, then open the returned page to check which group improved and by how much. A high similarity score can also lead to a passage that contradicts the claim.

## Quickstart

You need Python 3.11 or newer and Zotero attachments downloaded to your computer. The indexer reads PDFs with extractable text. Scanned pages need a text layer for passage search. The model runs through PyTorch on CUDA, Apple Silicon (MPS) or CPU.

From the cloned repository, create and activate a virtual environment.

| | Windows PowerShell | macOS / Linux |
|---|---|---|
| Create | `py -3.11 -m venv .venv` | `python3 -m venv .venv` |
| Activate | `.\.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| Copy configuration | `Copy-Item config.example.toml config.local.toml` | `cp config.example.toml config.local.toml` |

For NVIDIA GPUs, install a CUDA-enabled PyTorch build in the environment first. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```sh
python -m pip install -e .
python -m indexer.config
```

Check the storage path and device printed by the second command. The default attachment directory is `~/Zotero/storage`. If yours is elsewhere, set `paths.zotero_storage` in `config.local.toml`. An optional Better CSL JSON export supplies bibliographic metadata such as authors, years and citation keys.

Start with a few PDFs, try a question, then index the rest. The first run downloads the configured embedding model. Later builds skip unchanged PDFs.

```sh
python -m indexer.build_index --limit 3
python -m scripts.test_search "What outcome did the authors measure?"
python -m indexer.build_index
```

To explore the evaluation format before indexing a library, run the bundled example with four English questions. Validation checks each reference against the supplied text and requires no model download.

```sh
python -m evaluation.run --dataset evaluation/example.json --validate-only
```

## MCP tools

| Tool | When to use it | What you get |
|---|---|---|
| `search_papers` | Find passages across the library, optionally within a publication-year range | Ranked text with paper keys and PDF page locations |
| `verify_claim` | Look up a statement in one cited paper | The closest passages for the supplied Zotero attachment key, ready to inspect |
| `get_paper_context` | Read around a result | Adjacent chunks by paper key and chunk index or PDF page |
| `list_papers` | Find the indexed key for a paper | Filenames and available bibliographic metadata |

PDF pages count from 1, including covers and front matter. Check the printed page label before copying a citation into a manuscript. Older indexes retain only the start page until rebuilt.

### Connect a client

The server runs over standard input and output. In your client's MCP configuration, point the command at the project's virtual-environment Python and set `ZOTERO_RAG_CONFIG` to the absolute path of your config. Ready-to-edit examples are provided for [Windows](examples/claude-desktop/windows.json) and [macOS](examples/claude-desktop/macos.json).

For Claude Desktop, merge the example's `zotero-rag` entry into `mcpServers` in `claude_desktop_config.json` and restart the app. Indexing and embedding run locally. When you invoke a tool, the client receives its returned passages.

## Models and indexes

The default is Qwen3-Embedding-4B. The evaluation includes pinned settings for Qwen, IBM Granite Multilingual R2, Microsoft Harrier and NVIDIA Nemotron. To choose a model, compare how often it retrieves a passage you can cite on your own questions. [Model cards, commands and scoring](docs/evaluation.md)

A collection belongs to its document embedding model. For a different model, set a new `qdrant.collection_name` and build that index. If an older collection predates model tracking and you know its original configuration, register it once with `python -m indexer.build_index --adopt-legacy-index`. Use a new collection if the original settings are uncertain.

## Repository layout

| Directory | Contents |
|---|---|
| `indexer/` | PDF extraction, page-aware chunking, embedding and local Qdrant storage |
| `mcp_server/` | Search queries, result formatting and the stdio server |
| `evaluation/` | Reference-passage evaluator, fictional example and pinned model settings |
| `examples/claude-desktop/` | Client configuration for Windows and macOS |
| `scripts/` | CLI search, index statistics and optional database transfer helpers |
| `tests/` | Regression tests for retrieval, page locations, storage and evaluation |

## Development

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
```

For indexing on one machine and querying on another, close clients using the local store before copying the complete Qdrant directory. Both machines need the same embedding settings. If Qdrant reports a lock, close the process that owns the store and retry.
