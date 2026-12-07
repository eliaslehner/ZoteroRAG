# ZoteroRAG

Check a claim from an English manuscript against the papers in your Zotero library. Enter the claim in the terminal, or ask a research question when you need a source. Each hit gives you the passage in the paper's own words, its attachment key and the physical PDF page range. A connected agent can run the same search through the Model Context Protocol (MCP) and read the surrounding text with you.

[Quickstart](#quickstart) · [Connect a client](#connect-a-client) · [MCP tools](#mcp-tools)

## Checking a claim against the source

Suppose your draft says that median accuracy in the moving-cursor group rose from 62 to 71 percent. With the source PDFs indexed, search for the claim directly.

```sh
python -m scripts.test_search "Median accuracy in the moving-cursor group rose from 62 to 71 percent."
```

![Reference passage from the fictional feedback study, PDF page 2. “Its median accuracy increased from 62 to 71 percent.”](docs/assets/citation-example.svg)

In the fictional example, PDF page 2 identifies the moving-cursor group, reports the increase and says the comparison group stayed at 63 percent. Read all three sentences before citing the result. A search for a *decrease* can retrieve the same passage. The word “increased” determines which claim the paper supports. [Example data](evaluation/example.json)

In a connected client, you can ask “Which paper in my library reports this increase? Show me the passage and page.” The client can use `search_papers` across the library, then `get_paper_context` to read around a hit. For a known source, `verify_claim` searches within one attachment. The CLI accepts the same restriction with `--paper <attachment-key>`.

## Quickstart

From the repository root, create a Python 3.11+ virtual environment and copy the example configuration.

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item config.example.toml config.local.toml
```

**macOS or Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
cp config.example.toml config.local.toml
```

To use an NVIDIA GPU, install a CUDA-enabled PyTorch build in the active environment first. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```sh
python -m pip install -e .
python -m indexer.config
```

Validate the annotations for the four sample questions before indexing a library. This checks that the reference passages occur on the annotated pages and are reachable in the indexed text. A successful run reports `"queries_without_matching_chunks": []`.

```sh
python -m evaluation.run --dataset evaluation/example.json --validate-only
```

### Search your own PDFs

Check that the storage directory printed by `indexer.config` contains your downloaded Zotero attachments. The default is `~/Zotero/storage`. Set `paths.zotero_storage` in `config.local.toml` to change it. Scanned PDFs need a text layer.

The indexer embeds overlapping passages and stores them with their page ranges in a local Qdrant collection. The first build downloads the model, which runs on CUDA, Apple Silicon (MPS) or CPU. Start with three PDFs and a question.

```sh
python -m indexer.build_index --limit 3
python -m scripts.test_search "What outcome did the authors measure?"
```

Run `python -m indexer.build_index` to add the rest of the library. Later builds skip unchanged PDFs. To include authors, years and citation keys, set `paths.better_bibtex_json` to a Better CSL JSON export. [Configuration options](config.example.toml)

## Connect a client

For Claude Desktop, merge the example’s `zotero-rag` entry into `mcpServers` in `claude_desktop_config.json`. Replace `command` with the absolute path to your virtual environment’s Python and `ZOTERO_RAG_CONFIG` with the absolute path to `config.local.toml`. Restart the client. [Windows example](examples/claude-desktop/windows.json) · [macOS example](examples/claude-desktop/macos.json)

Codex and other stdio MCP clients can launch the same command, `python -m mcp_server.server`. Indexing and embedding run on your machine. The client receives the passages returned by each tool call. [Codex MCP setup](https://developers.openai.com/codex/mcp/)

## MCP tools

| Tool | Use it to |
| --- | --- |
| `search_papers` | Find passages across papers, optionally filtered by publication year. |
| `list_papers` | Look up a paper’s attachment key and metadata. |
| `verify_claim` | Find passages for a claim in one attachment. |
| `get_paper_context` | Read nearby passages by attachment key and PDF page or chunk index. |

`verify_claim` returns `REVIEW_PASSAGES` when it finds passages for the attachment. Read them to decide whether the paper supports, qualifies or contradicts the claim. Context passages from `get_paper_context` are selected by position and carry a fixed `score` of `1.0`. PDF pages count from 1, including covers. Check the printed page label before citing.

## Models and indexes

The default model is Qwen3-Embedding-4B. Compare it with Granite, Harrier or Nemotron using questions with known source passages from your own papers. [Model presets and evaluation guide](docs/evaluation.md)

<details>
<summary>Changing models, upgrading an old index or moving between machines</summary>

- Give each document embedding model its own `qdrant.collection_name` and rebuild when you change models.
- For an unlabelled legacy index, use its original settings with `python -m indexer.build_index --adopt-legacy-index`. A subsequent build with `--force` adds missing end pages. If the original settings are uncertain, start a new collection.
- To move an index, close clients using the local store before copying the entire Qdrant directory. Use matching embedding settings on both machines. If the store is locked, close the process that owns it and retry.

</details>

## Development

Install the development dependencies in the active environment and run the test suite.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
```

[Indexer](indexer/) · [MCP server](mcp_server/) · [Evaluation](evaluation/) · [Utility scripts](scripts/) · [Tests](tests/)
