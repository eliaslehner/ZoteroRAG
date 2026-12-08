# ZoteroRAG

Check a claim from an English manuscript against the papers in your Zotero library. Enter the claim in the terminal, or ask a research question when you need a source. Each hit gives you the passage in the paper's own words, its attachment key and the physical PDF page range. A connected agent can run the same search through the Model Context Protocol (MCP) and read the surrounding text with you.

![ZoteroRAG finds the P300 spelling study, retrieves the surrounding passage and shows PDF page 3, where the authors identify David Beckham as the familiar face.](docs/assets/demo.gif)

The demo replays two local MCP tool responses. The PDF excerpt is cropped from page 3 of the original paper. [Li, Liu, Li and Bai (2015)](https://doi.org/10.1371/journal.pone.0130325) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

[Quickstart](#quickstart) · [Connect a client](#connect-a-client) · [Results](#results) · [Demo script](docs/demo-script.md)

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

Run `python -m indexer.build_index` to add the rest of the library. Full builds remove deleted attachments and refresh changed metadata. ZoteroRAG reads each attachment's parent record from a temporary copy of `zotero.sqlite`. A Better CSL JSON export can supply missing fields and citation keys. [Configuration options](config.example.toml)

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
| `reindex` | Update the open library in the background. Set `status_only` to check progress. |

`verify_claim` returns `REVIEW_PASSAGES` when it finds passages for the attachment. Read them to decide whether the paper supports, qualifies or contradicts the claim. Context passages from `get_paper_context` are selected by position and carry a fixed `score` of `1.0`. PDF pages count from 1, including covers. Check the printed page label before citing.

## Models and indexes

New configurations use Nemotron 3 Embed 1B with dense retrieval. Granite with hybrid retrieval is a smaller option for memory-constrained GPUs. Qwen3-Embedding-4B remains available for larger GPUs. [Benchmark results](#results) · [Model presets](docs/evaluation.md#models-in-the-comparison)

<details>
<summary>Changing models, upgrading an old index or moving between machines</summary>

- Your existing local configuration still opens its original index. To switch to Nemotron, save a copy of the old configuration, then copy the new `[embedding]` section from `config.example.toml` into `config.local.toml`. Under `[qdrant]`, set `collection_name = "zotero_papers_nemotron_1b"` and `retrieval_mode = "dense"`. Run `python -m indexer.build_index` to build the separate collection.
- To try lexical search on a dense index, choose a new collection name in your local config, set `qdrant.retrieval_mode = "hybrid"` and run the indexer. To add the cross-encoder, select `"hybrid+rerank"` on the same hybrid collection. Keep the original config to reopen the dense index.
- For an unlabelled legacy index, use its original settings with `python -m indexer.build_index --adopt-legacy-index`. A subsequent build with `--force` adds missing end pages. If the original settings are uncertain, start a new collection.
- To move an index, close clients using the local store before copying the entire Qdrant directory. Use matching embedding settings on both machines. If the store is locked, close the process that owns it and retry.

</details>

## Results

The public benchmark has 20 English questions over five EEG papers. The private benchmark has 40 English questions over 46 documents. A hit must return the annotated passage from the correct paper and physical PDF page. Article licenses and the instructions for reproducing the public run are in the [evaluation guide](docs/evaluation.md).

Nemotron dense is the default because it returned the annotated evidence in the top five for 75% of public questions and 62.5% of private questions. Its hybrid variant tied on the public set and scored lower on the private set. With 20 and 40 questions the confidence intervals overlap, and a different passage that also supports the claim can count as a miss.

<details>
<summary>Public EEG papers · 20 questions</summary>

| Model | Mode | Hit@1 % (95% CI) | Hit@5 % (95% CI) | MRR@5 (95% CI) | Index (s) | Median query (ms) | Peak PyTorch VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen3-Embedding-4B | dense | 30.0 [10.0, 50.0] | 60.0 [40.0, 80.0] | 0.399 [0.222, 0.592] | 23.895 | 43.34 | 8,824 |
| Qwen/Qwen3-Embedding-4B | hybrid | 30.0 [10.0, 50.0] | 65.0 [45.0, 85.0] | 0.439 [0.260, 0.622] | 23.939 | 36.36 | 8,824 |
| Qwen/Qwen3-Embedding-4B | hybrid+rerank | 25.0 [10.0, 45.0] | 60.0 [40.0, 80.0] | 0.356 [0.189, 0.533] | 23.939 | 71.80 | 8,824 |
| ibm-granite/granite-embedding-311m-multilingual-r2 | dense | 20.0 [5.0, 40.0] | 40.0 [20.0, 60.0] | 0.268 [0.103, 0.450] | 7.334 | 14.42 | 737 |
| ibm-granite/granite-embedding-311m-multilingual-r2 | hybrid | 30.0 [10.0, 50.0] | 60.0 [40.0, 80.0] | 0.372 [0.194, 0.568] | 7.378 | 10.75 | 737 |
| ibm-granite/granite-embedding-311m-multilingual-r2 | hybrid+rerank | 30.0 [10.0, 50.0] | 65.0 [45.0, 85.0] | 0.414 [0.241, 0.600] | 7.378 | 42.81 | 872 |
| microsoft/harrier-oss-v1-270m | dense | 20.0 [5.0, 40.0] | 45.0 [25.0, 65.0] | 0.292 [0.129, 0.467] | 7.557 | 21.85 | 621 |
| microsoft/harrier-oss-v1-270m | hybrid | 25.0 [10.0, 45.0] | 65.0 [45.0, 85.0] | 0.412 [0.250, 0.588] | 7.602 | 21.84 | 621 |
| microsoft/harrier-oss-v1-270m | hybrid+rerank | 30.0 [10.0, 50.0] | 65.0 [45.0, 85.0] | 0.418 [0.243, 0.602] | 7.602 | 58.45 | 779 |
| nvidia/Nemotron-3-Embed-1B-BF16 | dense | 30.0 [10.0, 50.0] | 75.0 [55.0, 90.0] | 0.430 [0.263, 0.605] | 14.601 | 17.20 | 2,758 |
| nvidia/Nemotron-3-Embed-1B-BF16 | hybrid | 20.0 [5.0, 40.0] | 75.0 [55.0, 90.0] | 0.420 [0.273, 0.575] | 14.645 | 16.94 | 2,758 |
| nvidia/Nemotron-3-Embed-1B-BF16 | hybrid+rerank | 30.0 [10.0, 50.0] | 60.0 [40.0, 80.0] | 0.396 [0.217, 0.592] | 14.645 | 50.49 | 2,758 |

</details>

<details>
<summary>Private research corpus · 40 questions</summary>

The private questions and source passages are withheld for copyright and confidentiality. Only aggregate measurements are published.

| Model | Mode | Hit@1 % (95% CI) | Hit@5 % (95% CI) | MRR@5 (95% CI) | Index (s) | Median query (ms) | Peak PyTorch VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen3-Embedding-4B | dense | 27.5 [15.0, 42.5] | 55.0 [40.0, 70.0] | 0.375 [0.249, 0.506] | 131.287 | 39.39 | 9,449 |
| Qwen/Qwen3-Embedding-4B | hybrid | 30.0 [17.5, 45.0] | 55.0 [40.0, 70.0] | 0.399 [0.268, 0.535] | 131.644 | 50.91 | 9,449 |
| Qwen/Qwen3-Embedding-4B | hybrid+rerank | 27.5 [15.0, 42.5] | 47.5 [32.5, 62.5] | 0.344 [0.212, 0.481] | 131.644 | 74.16 | 9,449 |
| ibm-granite/granite-embedding-311m-multilingual-r2 | dense | 12.5 [2.5, 22.5] | 45.0 [30.0, 60.0] | 0.265 [0.165, 0.375] | 17.157 | 10.93 | 826 |
| ibm-granite/granite-embedding-311m-multilingual-r2 | hybrid | 22.5 [10.0, 35.0] | 57.5 [42.5, 72.5] | 0.338 [0.223, 0.461] | 17.486 | 11.35 | 826 |
| ibm-granite/granite-embedding-311m-multilingual-r2 | hybrid+rerank | 27.5 [15.0, 42.5] | 47.5 [32.5, 62.5] | 0.335 [0.204, 0.471] | 17.486 | 47.50 | 873 |
| microsoft/harrier-oss-v1-270m | dense | 2.5 [0.0, 7.5] | 17.5 [7.5, 30.0] | 0.082 [0.025, 0.151] | 19.428 | 31.69 | 689 |
| microsoft/harrier-oss-v1-270m | hybrid | 10.0 [2.5, 20.0] | 42.5 [27.5, 57.5] | 0.197 [0.108, 0.298] | 19.909 | 31.43 | 689 |
| microsoft/harrier-oss-v1-270m | hybrid+rerank | 25.0 [12.5, 37.5] | 47.5 [32.5, 62.5] | 0.312 [0.188, 0.445] | 19.909 | 60.77 | 779 |
| nvidia/Nemotron-3-Embed-1B-BF16 | dense | 27.5 [15.0, 42.5] | 62.5 [47.5, 77.5] | 0.419 [0.296, 0.546] | 42.486 | 13.32 | 3,142 |
| nvidia/Nemotron-3-Embed-1B-BF16 | hybrid | 25.0 [12.5, 40.0] | 60.0 [45.0, 75.0] | 0.378 [0.256, 0.506] | 42.940 | 28.07 | 3,142 |
| nvidia/Nemotron-3-Embed-1B-BF16 | hybrid+rerank | 27.5 [15.0, 42.5] | 50.0 [35.0, 65.0] | 0.351 [0.224, 0.487] | 42.940 | 55.27 | 3,142 |

</details>

The tables show 95% bootstrap intervals over questions. Timings cover in-memory retrieval on an NVIDIA GeForce RTX 5080. Index time includes loading the embedding model and encoding the passages. Median query time follows a warmup. Peak memory is the maximum allocated by PyTorch during indexing or search. PDF extraction, Qdrant persistence and MCP transport are outside these measurements.

## Design decisions

- **Cite PDF pages.** A reader can open the physical page range even after an index rebuild changes the chunk numbers. The attachment key distinguishes PDF editions.
- **Read the passage before citing it.** A paper can discuss the same outcome and report the opposite direction. `verify_claim` returns the wording and location so the reader can judge support or contradiction in context.
- **Record how the index was built.** The collection stores the model identity and chunking settings. A change in model or page segmentation requires a separate collection so a search uses comparable vectors.
- **Keep the library local.** PDF extraction, ranking and storage run on your machine. A connected MCP client receives the passages it requests.
- **Make lexical search selectable.** Matching terms and numbers alongside dense similarity raised top-five recall for both small encoders. Nemotron did best with dense search alone. The optional cross-encoder adds a second scoring pass and had mixed results across models.

## Development

Install the development dependencies in the active environment and run the test suite.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
```

[Indexer](indexer/) · [MCP server](mcp_server/) · [Evaluation](evaluation/) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
