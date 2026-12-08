# Changelog

## 0.1.0 - 2026-12-08

### Added

- Search Zotero PDFs from the terminal or an MCP client. Each result includes the passage, attachment key and physical PDF page range.
- Resolve an attachment to its parent item in a local copy of the Zotero database to retrieve bibliographic metadata.
- Rebuild the index in the background with the MCP `reindex` tool. The server starts loading the shared embedding model at startup.
- Compare dense retrieval with a hybrid search that combines BM25 and dense ranks. A third mode reranks the hybrid candidates with a cross-encoder.
- Generate a Markdown table from evaluation runs with matching datasets, chunking and search depth. Each row includes query latency and bootstrap intervals for retrieval quality.
- Reproduce the public EEG benchmark with checksummed publisher PDFs and page-level evidence. Article credits and licenses are listed in the [public manifest](evaluation/public/manifest.json).
- Follow a local MCP search from the question to the highlighted passage on the original PDF page in the [citation demo](docs/assets/demo.gif).

### Changed

- New installations use Nemotron 3 Embed 1B with dense retrieval and a dedicated `zotero_papers_nemotron_1b` collection. Existing local configurations continue to select their original model and index. [Benchmark results](README.md#results)
- A full build removes papers whose attachments have disappeared and refreshes changed metadata without recomputing embeddings. Limited builds preserve the rest of the library.
- Collections record the embedding and chunking settings used for indexing. The indexer checks these settings before writing to an existing collection and can adopt a legacy collection with its original settings.
- The sync scripts accept local and SSH paths and obtain a store lock before reading or replacing index data.

### Fixed

- Install a compatible MCP Python SDK so fresh environments can start the server and list its tools.
- Preserve hyphens across wrapped scientific terms and numeric ranges. Select PDF attachments consistently across filename casing and filesystem order.
- Respect the configured result limit when checking a claim, include context from long papers, and explain empty year-filter results when the collection lacks publication years.
