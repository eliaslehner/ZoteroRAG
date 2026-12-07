# Evaluate citation retrieval

Start with a statement whose source you can check. The evaluator asks whether a ranked passage comes from the right document, includes the physical PDF page and contains a marked excerpt after text normalization. That makes a plausible passage from a different paper a measurable miss.

## Run a comparison

From the repository root, activate the project's Python environment. The bundled example pairs four English research questions with passages from two fictional studies. Use it to check the workflow. To compare models for your manuscript, use claims or questions you would actually enter in the terminal or give to an agent, and mark the evidence in each paper's original wording.

```sh
python -m evaluation.run --dataset evaluation/example.json --validate-only
python -m evaluation.run --dataset evaluation/example.json --config evaluation/models/granite-r2.toml --config evaluation/models/nemotron-1b.toml --config evaluation/models/harrier-270m.toml --config evaluation/models/qwen3-4b.toml --top-k 5 --output evaluation/results/comparison.json --allow-download
```

On the first model run, `--allow-download` lets the loader fetch the pinned model files from Hugging Face. Omit it for an offline run once the weights are cached. For a custom cache, set `HF_HOME` to its root before starting Python. The evaluator embeds each model's copy of the same passages in a fresh process. It ranks the entire corpus by cosine similarity in memory, independently of your Qdrant library.

### Models in the comparison

| Model | Dimensions | Retrieval format | Why include it |
|---|---:|---|---|
| Qwen3-Embedding-4B | 2,560 | Instruction on the query | Baseline for existing indexes. [Model card](https://huggingface.co/Qwen/Qwen3-Embedding-4B) |
| Granite Embedding 311M Multilingual R2 | 768 | Plain query and passage | Small encoder for testing how much model size matters for locating evidence. [Model card](https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2) |
| Harrier OSS v1 270M | 640 | Instruction on the query | Compact decoder with the smallest output vector of these four. [Model card](https://huggingface.co/microsoft/harrier-oss-v1-270m) |
| Nemotron 3 Embed 1B | 2,048 | `query: ` and `passage: ` | Mid-sized encoder for comparison with the smaller models and Qwen. [Model card](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16) |

The model files pin Hugging Face revisions. Qwen uses FP16. The other three use BF16. The instruction-based profiles use the same English EEG/BCI retrieval instruction. Adapt both instructions together for another research domain. All profiles use native output dimensions and batches of four. For CPU runs or devices with limited BF16 support, make a local copy of each profile and use `dtype = "float32"`.

## Build a reference set from a thesis

For a statement drawing on someone else's work, mark the cited paper's original evidence. For an original measurement or finding, mark the thesis itself. Include the thesis, original papers and related papers together so a restatement of the claim competes with the source that actually reports it.

Keep custom datasets and reports under `evaluation/private/`. The example below shows the file layout. Replace the illustrative text with a short excerpt you have checked on the actual PDF page.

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
| `peak_torch_allocated_mib` | Peak memory allocated by PyTorch on CUDA during that model run. Other GPU processes and driver memory are outside this figure |

Compare reports with the same dataset fingerprint, chunking and k. The timings separate model loading plus corpus encoding from query encoding plus ranking. Read misses alongside their top passages. A different excerpt can be valid evidence, especially if only one quote per question was annotated. Similarity and rank alone cannot determine whether a claim follows from a passage.
