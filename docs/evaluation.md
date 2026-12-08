# Evaluate citation retrieval

Start with a statement whose source you can check. The evaluator asks whether a ranked passage comes from the right document, includes the physical PDF page and contains a marked excerpt after text normalization. That makes a plausible passage from a different paper a measurable miss.

## Run a comparison

From the repository root, activate the project's Python environment. The bundled example pairs four English research questions with passages from two fictional studies. Use it to check the workflow. To compare models for your manuscript, use claims or questions you would actually enter in the terminal or give to an agent, and mark the evidence in each paper's original wording.

```sh
python -m evaluation.run --dataset evaluation/example.json --validate-only
python -m evaluation.fetch_public
python -m evaluation.run --dataset evaluation/public/dataset.json --validate-only --top-k 5
```

The public reference set covers five EEG papers. The fetcher verifies each publisher PDF against the checksum in the [source and license manifest](../evaluation/public/manifest.json). For a private comparison, keep the approved reference set under `evaluation/private/` and reference the original PDFs outside the repository. Drafts can be validated before the gold passages are approved.

Run the following PowerShell commands in the active environment. They produce one JSON per model and corpus and one aggregate Markdown table per corpus. For a public-only run, keep just the public entry in the dataset list.

```powershell
$datasets = [ordered]@{
    public = "evaluation/public/dataset.json"
    private = "evaluation/private/thesis.json"
}
foreach ($corpus in $datasets.Keys) {
    $reports = foreach ($preset in "granite-r2", "harrier-270m", "nemotron-1b", "qwen3-4b") {
        $report = "evaluation/results/$corpus/$preset.json"
        python -m evaluation.run --dataset $datasets[$corpus] --config "evaluation/models/$preset.toml" --mode dense --mode hybrid --mode hybrid+rerank --rerank-top-n 20 --top-k 5 --output $report
        if ($LASTEXITCODE) { throw "Benchmark failed for $corpus and $preset" }
        $report
    }
    python -m evaluation.report_table @reports --output "evaluation/results/$corpus/table.md"
    if ($LASTEXITCODE) { throw "Table generation failed for $corpus" }
}
```

By default the model loader runs offline. Add `--allow-download` to the public model runs to populate the cache on a fresh machine, or set `HF_HOME` to an existing cache before starting Python. Each model encodes the corpus once and reuses those vectors across its three runs. The benchmark ranks passages in memory. Extraction, Qdrant writes and the MCP client are outside the measured times.

The published run used Python 3.11.15 on Windows with an NVIDIA GeForce RTX 5080, PyTorch 2.11.0+cu128, sentence-transformers 5.4.1, Transformers 5.5.4, NumPy 2.4.4, PyMuPDF 1.27.2.2 and langchain-text-splitters 1.1.2. The public dataset fingerprint was `efb221013e1709932e51d23f5aa1cab30f08f206f91f1251fa87f95e7be66c7e`. Check this value after PDF extraction when reproducing a run.

### Retrieval modes

| Mode | Passage ranking |
|---|---|
| `dense` | Rank all passages by cosine similarity to the encoded query. |
| `hybrid` | Combine the dense ranking with BM25 using reciprocal rank fusion. A lexical match on a number or technical term contributes a second rank. |
| `hybrid+rerank` | Run a cross-encoder on the first 20 hybrid candidates and return the five highest scoring passages. A passage outside the candidate set cannot be recovered. |

BM25 uses case-folded words and numbers, with `k1=1.2` and `b=0.75`. Fusion uses one-based ranks, a constant of 60 and equal weights. The reranker is the Apache-2.0 MS MARCO MiniLM L6 v2 model. It scores the query and passage together with a 512-token input limit. [Pinned model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/blob/233902d25c440f23af6f7d6e94d2946bac0bee0a/README.md)

The CLI and MCP share a Qdrant implementation. For a hybrid collection, both candidate lists use the requested paper or year filter. The first hybrid search after adding, replacing or deleting text refreshes the BM25 weights for the current corpus. Later searches reuse those weights. `mcp.rerank_top_n` controls how many candidates the optional cross-encoder reads and defaults to 20. Hybrid results label their scores as reciprocal rank fusion scores or cross-encoder logits.

An independent checkout reproduced all public top-five rankings from newly fetched PDFs. As a separate application check, the five papers were indexed in local Qdrant. For Granite, the MCP server returned the same first-evidence rank as the benchmark for every public question in both hybrid modes. The demo question also returned its source through the terminal and the MCP context tool.

With the Nemotron dense default, the terminal returned the demo paper first and the MCP context included the marked passage. The public question `sannelli-predictor` illustrates a difference between the two search paths. Its marked passage appeared at the cutoff in the in-memory benchmark and fell outside the returned results in the local Qdrant check. The tables report the in-memory runs.

### Models in the comparison

| Model | Dimensions | Retrieval format | Why include it |
|---|---:|---|---|
| Qwen3-Embedding-4B | 2,560 | Instruction on the query | Previous default and an option for larger GPUs. [Model card](https://huggingface.co/Qwen/Qwen3-Embedding-4B) |
| Granite Embedding 311M Multilingual R2 | 768 | Plain query and passage | Small encoder for testing how much model size matters for locating evidence. [Model card](https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2) |
| Harrier OSS v1 270M | 640 | Instruction on the query | Compact decoder with the smallest output vector of these four. [Model card](https://huggingface.co/microsoft/harrier-oss-v1-270m) |
| Nemotron 3 Embed 1B | 2,048 | `query: ` and `passage: ` | Default encoder for dense retrieval. [Model card](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16) |

We chose Nemotron dense using Hit@5 because the citation workflow lets a reader inspect several passages. It led the private benchmark and shared the highest public Hit@5 with Nemotron hybrid. Granite hybrid used less GPU memory on both sets. The default configuration builds a separate `zotero_papers_nemotron_1b` collection. Existing libraries can keep using their previous model and collection. [Measured results](../README.md#results) · [Switching models](../README.md#models-and-indexes)

The model files pin Hugging Face revisions. Qwen uses FP16. The other three use BF16. The instruction-based profiles use the same English EEG/BCI retrieval instruction. Adapt both instructions together for another research domain. All profiles use native output dimensions and batches of four. For CPU runs or devices with limited BF16 support, make a local copy of each profile and use `dtype = "float32"`.

## Build a reference set from a thesis

For a statement drawing on someone else's work, mark the cited paper's original evidence. For an original measurement or finding, mark the thesis itself. Include the thesis, original papers and related papers together so a restatement of the claim competes with the source that actually reports it.

Keep private datasets under `evaluation/private/` and measured reports under `evaluation/results/`. Replace the illustrative text below with a short excerpt you have checked on the actual PDF page.

```json
{
  "chunking": { "chunk_size": 2500, "chunk_overlap": 500, "min_chunk_chars": 200 },
  "documents": [
    { "id": "study", "pdf": "papers/study.pdf" },
    { "id": "thesis", "pdf": "papers/thesis.pdf" }
  ],
  "queries": [{
    "id": "training-sessions",
    "query": "How long after training did the researchers test the participants?",
    "evidence": [{
      "document": "study",
      "page": 7,
      "quote": "The final assessment took place two sessions after training."
    }]
  }]
}
```

Paths resolve relative to the dataset file and can also be absolute. Count PDF pages from 1. Word the question independently of the excerpt. If several passages support it, add each acceptable location to `evidence`. If a table or scanned page extracts poorly, inspect the extracted text before scoring it.

## Read the report

| Field | Interpretation |
|---|---|
| `hit_rate@1` | Fraction of questions whose first result contains marked evidence |
| `hit_rate@k` | Fraction with at least one such passage among the first k results |
| `mrr@k` | Mean reciprocal rank of the first matching passage. Rank 2 contributes 0.5, a miss contributes 0 |
| `first_evidence_rank` | Rank to inspect for one question. A null value means no annotated passage appeared in the first k |
| `queries_without_matching_chunks` | Quotes found on a source page but absent from all eligible chunks. Inspect extraction, chunk boundaries and the page mapping |
| `confidence_intervals` | 95% percentile bootstrap intervals for Hit@1, Hit@k and MRR@k, resampling questions with replacement |
| `index_seconds` | Time to load the embedding model and encode the passages, including lexical index construction in the hybrid modes |
| `query_latency_ms` | Median and 95th percentile across individual questions after one warmup query per mode. Includes query encoding, ranking and any reranking |
| `peak_torch_allocated_mib` | Larger of the shared document-encoding peak and the mode's loading, warmup and retrieval peak on CUDA. Other GPU processes and driver memory are outside this figure |

Generate each table from reports with the same dataset fingerprint, chunking and k. Timing reflects the measured machine and run. The bootstrap represents uncertainty across the annotated questions. With a small reference set, a handful of different hits can move the rankings considerably. Read misses alongside their top passages. A different excerpt can be valid evidence, especially if only one quote per question was annotated. Similarity and rank alone cannot determine whether a claim follows from a passage.
