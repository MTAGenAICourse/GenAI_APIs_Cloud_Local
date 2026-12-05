# Customizing LLMs: RAG and fine-tuning (Labs 31–40)

Part 3 of the course labs. A general model knows nothing about your company, your course or your project.
Two ways to change that:

- **RAG** (Labs 31–36) gives the model your **knowledge** at question time: retrieve the relevant passages, answer from them, cite them.
- **Fine-tuning** (Labs 37–39) gives a model your **behaviour**: train a small LoRA adapter so that a 0.6B-parameter
  local model does one narrow job reliably.

Every lab uses the same small knowledge base, the fictional company **Zefira** ([documents/](documents/), 12 Markdown
files, 30,794 characters), and every claim is measured on the same 30 questions ([golden_set.json](golden_set.json)).

Part 1 (Labs 01–10: cloud APIs and local OpenVINO models) is in the [repo root](../README.md);
Part 2 (Labs 11–27: agents, MCP, Skills, orchestration) is in [Agents_MCP_Skills/](../Agents_MCP_Skills/README.md).
Slides: [PAGA-5_Custom_LLM_RAG_FineTuning.pptx](PAGA-5_Custom_LLM_RAG_FineTuning.pptx), Labs 31–39 in lab order, with speaker notes on every slide.
The instructor's live demo run sheet: [README_Custom_Demo.md](README_Custom_Demo.md).

## Labs

**Run every command from the repo root** (the model folders live there).

| Lab | File | What you learn | Run |
| --- | --- | --- | --- |
| 31 | `Custom_lab31_rag_from_scratch.py` | RAG in one file: load, chunk, embed, retrieve, augment, generate. A NumPy matrix is the vector database | `python CustomLLM/Custom_lab31_rag_from_scratch.py` |
| 32 | `Custom_lab32_chunking_lab.py` | Fixed, recursive and heading-aware chunks, and contextual headers, measured with recall, hit and MRR | `python CustomLLM/Custom_lab32_chunking_lab.py` |
| 33 | `Custom_lab33_hybrid_rerank.py` | Vector search + BM25 keywords, Reciprocal Rank Fusion, a cross-encoder reranker | `python CustomLLM/Custom_lab33_hybrid_rerank.py` |
| 34 | `Custom_lab34_agentic_rag.py` | Retrieval as a tool: the model searches, reads and searches again (multi-hop questions) | `python CustomLLM/Custom_lab34_agentic_rag.py --compare` |
| 35 | `Custom_lab35_rag_eval.py` | A golden set, retrieval hit, and an LLM judge (correct, faithful) over four systems | `python CustomLLM/Custom_lab35_rag_eval.py --limit 6` |
| 36 | `Custom_lab36_rag_app.py` | A chat app with citations you can open; cloud or local model; upload your own documents | `streamlit run CustomLLM/Custom_lab36_rag_app.py` |
| 37 | `Custom_lab37_finetune_dataset.py` | Build a training set by distillation: a large cloud model writes and labels support tickets | `python CustomLLM/Custom_lab37_finetune_dataset.py --scale 0.1 --out-dir output/tickets_trial` |
| 38 | `Custom_lab38_finetune_lora.py` | LoRA fine-tuning of Qwen3-0.6B on the CPU with PyTorch + PEFT | `python CustomLLM/Custom_lab38_finetune_lora.py --quick` |
| 39 | `Custom_lab39_finetune_openvino.py` | Run the adapter with OpenVINO GenAI; compare base, rules-in-prompt and tuned | `python CustomLLM/Custom_lab39_finetune_openvino.py` |
| 40 | `Custom_lab40_embedders.py` | **Add-on.** Embedders that are not OpenVINO: a PyTorch model with sentence-transformers and a cloud embeddings API, in the same index | `python CustomLLM/Custom_lab40_embedders.py` |

`rag_core.py` is the shared module of Labs 32–36: three chunkers, the local embedder, BM25 written out,
RRF fusion, the reranker, one `Retriever` with four modes (`vector`, `bm25`, `hybrid`, `hybrid+rerank`), the answer
call, and the retrieval metrics. Lab 31 does not import it on purpose: read Lab 31 first, then `rag_core.py`.
Try it alone: `python CustomLLM/rag_core.py`.

## Setup

Do the Part 1 setup first ([README](../README.md#setup)), then, from the repo root:

```bash
pip install -r CustomLLM/requirements.txt

# Labs 31-36: a local embedding model (107 MB) and a local reranker (298 MB)
hf download OpenVINO/bge-base-en-v1.5-int8-ov --local-dir bge-base-en-v1.5-int8-ov
hf download OpenVINO/bge-reranker-base-int8-ov --local-dir bge-reranker-base-int8-ov

# Lab 39: the small model that Lab 38 fine-tunes, converted for OpenVINO (1.2 GB)
hf download OpenVINO/Qwen3-0.6B-fp16-ov --local-dir Qwen3-0.6B-fp16-ov
```

| Lab | Needs |
| --- | --- |
| 31 | `bge-base-en-v1.5-int8-ov`; the Lab 01 `.env` keys (`AZURE_OPENAI_*`) for the answer. `--retrieve-only` needs no key |
| 32, 33 | the two bge models. No API key: both labs run entirely on the laptop |
| 34, 35 | the two bge models and the Lab 01 `.env` keys |
| 36 | the two bge models; the Lab 01 `.env` keys for the cloud model, or `Qwen3-1.7B-int4-ov` (the Lab 20 download) for the local one; `pip install pypdf` to upload PDF files |
| 37 | the Lab 01 `.env` keys (the teacher model). Optional: the dataset it writes is already in [finetune_data/](finetune_data/) |
| 38 | `torch`, `transformers`, `peft` (in `requirements.txt`). Downloads `Qwen/Qwen3-0.6B` (about 1.4 GB) to your Hugging Face cache on first run |
| 39 | `Qwen3-0.6B-fp16-ov` and the adapter that Lab 38 writes to `CustomLLM/finetune_out/` |
| 40 | `bge-base-en-v1.5-int8-ov` for the first row; `pip install sentence-transformers` for the PyTorch rows; an embeddings deployment on your Foundry resource (for example `text-embedding-3-large`) and the Lab 01 `.env` keys for the cloud rows. A row whose model or deployment is missing is skipped |

The model folders and `CustomLLM/finetune_out/` are git-ignored. The embedding, reranking and fine-tuned models run
with OpenVINO GenAI on the CPU; set `LAB_DEVICE=GPU` to try the integrated GPU in Labs 32–36.

## What the RAG labs measured

One laptop (Windows 11, Intel CPU), `gpt-5.4` as the cloud model and as the judge, December 2026. The golden set
has 30 questions of six kinds: plain facts (10), paraphrases (5), exact error codes (4), questions where an archived
document contradicts the current one (3), questions that need two documents (5), and questions the documents
cannot answer (3). Retrieval is scored on the 27 questions that have evidence in the documents.

**Lab 32 — chunking** (vector search, top 5)

| Configuration | Chunks | Recall@5 | Hit@5 | MRR |
| --- | --- | --- | --- | --- |
| fixed 200 | 177 | 0.72 | 0.70 | 0.61 |
| fixed 500 | 74 | 0.78 | 0.74 | 0.68 |
| fixed 1000 | 41 | 0.89 | 0.85 | 0.73 |
| recursive 500 | 83 | 0.91 | 0.85 | 0.85 |
| markdown 500 | 118 | 0.83 | 0.78 | 0.80 |
| **markdown 500 + header** | 118 | **0.91** | **0.85** | **0.86** |
| markdown 1000 + header | 104 | 0.91 | 0.89 | 0.84 |
| fixed 500 + header | 74 | 0.85 | 0.81 | 0.81 |

Keeping paragraphs and tables whole matters more than the chunk size, and a contextual header (document title and
heading path in front of the chunk) is nearly free. No chunker fixes multi-hop questions (hit 0.40–0.60 in every row).

**Lab 33 — retrievers** (118 chunks, top 3)

| Retriever | Recall@3 | Hit@3 | MRR | ms per query |
| --- | --- | --- | --- | --- |
| vector | 0.85 | 0.81 | 0.85 | 9 |
| bm25 | 0.81 | 0.78 | 0.72 | < 1 |
| hybrid (RRF) | 0.83 | 0.78 | 0.83 | 8 |
| **hybrid + rerank** | **0.96** | **0.93** | 0.83 | 670 |

On this corpus fusion alone did not beat vector search; the reranker gave the gain, and it costs about 0.7 s per query on the CPU.

**Lab 40 — the same index with other embedders** (118 chunks, vector search only, top 3; measured 2026-12-05)

| Embedder | Runs | Vector length | Embed 118 chunks | ms per query | Recall@3 | Hit@3 | MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bge-base-en-v1.5 int8, OpenVINO GenAI (Labs 32–36) | laptop | 768 | 2.8 s | 9 | 0.85 | 0.81 | 0.85 |
| BAAI/bge-base-en-v1.5, sentence-transformers (PyTorch) | laptop | 768 | 4.0 s | 19 | 0.85 | 0.81 | 0.85 |
| BAAI/bge-small-en-v1.5, sentence-transformers | laptop | 384 | 1.2 s | 10 | 0.89 | 0.85 | 0.82 |
| all-MiniLM-L6-v2, sentence-transformers | laptop | 384 | 0.6 s | 6 | 0.80 | 0.74 | 0.72 |
| text-embedding-3-large, embeddings API | cloud | 3072 | 3.7 s | 319 | 0.93 | 0.89 | 0.88 |
| text-embedding-3-large, `dimensions=256` | cloud | 256 | 1.9 s | 280 | 0.93 | 0.89 | 0.87 |
| text-embedding-3-large, `dimensions=64` | cloud | 64 | 1.8 s | 283 | 0.78 | 0.74 | 0.71 |

To the retriever an embedder is two methods, `embed_documents(texts)` and `embed_query(text)`, that return unit-length
vectors; Lab 40 writes them for sentence-transformers and for the OpenAI embeddings API in about 15 lines each. The
int8 OpenVINO model scores the same as its original PyTorch weights and answers a query in half the time. The cloud
model found one or two more questions and sent 8,123 tokens (every chunk and every question) to the API; cut to 256
numbers per vector it scored the same with a twelfth of the index, and at 64 it lost ground. One question is about
4 points here, so bge-small at 0.85 and bge-base at 0.81 are one question apart. Without the query instruction the
PyTorch bge-base row was 0.87 / 0.81 / 0.86: on this corpus the instruction made no measurable difference.

**Lab 35 — four systems, 30 questions** (3 chunks per search; the full run took 192 s)

| System | Correct | Faithful | Retrieval hit | Input tokens | s per question |
| --- | --- | --- | --- | --- | --- |
| no-rag: the model alone | 0.13 | — | — | 52 | 3.4 |
| naive: fixed 500-character chunks, vector search | 0.73 | 0.97 | 0.63 | 469 | 3.3 |
| advanced: markdown chunks + headers, hybrid + rerank | 0.90 | 1.00 | 0.93 | 348 | 5.4 |
| agentic: the advanced retriever as a tool | 1.00 | 0.97 | 1.00 | 1,306 | 7.8 |

| Correct, by question type | fact | paraphrase | exact_code | stale | multi_hop | unanswerable |
| --- | --- | --- | --- | --- | --- | --- |
| no-rag | 0.00 | 0.20 | 0.00 | 0.00 | 0.00 | 1.00 |
| naive | 0.80 | 0.80 | 0.75 | 1.00 | 0.20 | 1.00 |
| advanced | 1.00 | 1.00 | 1.00 | 1.00 | 0.40 | 1.00 |
| agentic | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Better retrieval fixed facts, paraphrases and codes, and used fewer tokens than the naive pipeline. Only the agentic
loop fixed multi-hop questions, at 3.8 times the input tokens of the advanced system.

**Read these numbers with care.** The set is small: one question is 3.3 points (about 4 points in the retrieval
tables), so 0.85 and 0.89 are the same result. The judge is the same model as the system it judges; read ten of its
verdicts by hand (`--show-failures`, and `output/lab35_rag_eval.json`). The questions were written by someone who
knew the documents. Model answers, token counts and seconds change from run to run.

<!-- FINETUNE-RESULTS -->
## What the fine-tuning labs measured

The task is Zefira support-ticket triage: a free-text ticket goes in, one JSON record comes out (`product`,
`severity` P1–P4, `team`, `summary`), following the rules of [documents/support_runbook.md](documents/support_runbook.md).
Same laptop, CPU only, December 2026 (torch 2.15, transformers 5.26, peft 0.22, openvino-genai 2026.4).

**Lab 37 — the dataset.** The cloud model wrote 456 tickets for 22 planned situations and labelled them in a
separate call that saw only the tickets and the runbook. 22 were rejected because that label disagreed with the
situation the ticket was written for. The rest is in [finetune_data/](finetune_data/): 359 train and 75 test tickets.

**Lab 38 — LoRA on the CPU.** `Qwen/Qwen3-0.6B`, rank 16 on the four attention projections of all 28 layers:
4,587,520 trainable parameters of 600,637,440 (0.76%). 3 epochs of 45 steps, batch 8, learning rate 5e-4:
26.0 minutes, loss 2.168 → 0.253. The adapter file is 18.4 MB. On the 30 test tickets this lab
measures, "all three fields correct" went from 0% to 80%.

**Lab 39 — three systems, the 75 test tickets** (`Qwen3-0.6B-fp16-ov` with OpenVINO GenAI; exact match per field)

| System | Valid JSON | Product | Severity | Team | All three | Prompt tokens | s per ticket |
| --- | --- | --- | --- | --- | --- | --- | --- |
| (a) base model, short prompt | 79% | 33% | 0% | 1% | 0% | 116 | 2.5 |
| (b) base model, the whole runbook in the prompt | 97% | 73% | 47% | 77% | 33% | 916 | 2.8 |
| **(c) LoRA-tuned, the short prompt of (a)** | 100% | 93% | 89% | 95% | **83%** | 116 | 1.9 |

| All three correct, by kind of ticket | n | (a) | (b) | (c) |
| --- | --- | --- | --- | --- |
| P1: outage, data loss, breach | 16 | 0% | 56% | 100% |
| P2: degraded for several users | 13 | 0% | 0% | 54% |
| P3: one user, or a workaround | 14 | 0% | 86% | 79% |
| P4: how-to questions | 14 | 0% | 7% | 79% |
| Billing | 14 | 0% | 7% | 100% |
| Two products mentioned | 4 | 0% | 50% | 75% |

The base model with the short prompt never gets a ticket fully right: it does not know Zefira's severity scale or team names. Pasting the
whole runbook into the prompt lifts it to 33% at 916 prompt tokens per ticket. The LoRA-tuned model reaches 83% with the 116-token
prompt and writes valid JSON every time. It is wrong on 13 tickets: 8 have only the severity wrong (6 of them by one level) and 5 name
the wrong product. The weakest kind is P2, a feature degraded for several users with no workaround. Every answer of every system
is in `output/lab39_finetune_outputs.jsonl`. Seconds per ticket change with the load on the machine; accuracy was identical in two runs.

**Read these numbers with care.** 75 tickets: one ticket is 1.3 points. Train and test tickets come from the same
generator, so the test set looks like the training set; real tickets are messier, and a tuned model fails silently
on input unlike its training data. The teacher's labels are taken as the truth. One training run, one seed. The
rules now live in the weights: when the runbook changes, the dataset and the training run have to be repeated.
<!-- /FINETUNE-RESULTS -->

## Tips

- **Local retrieval, cloud answer.** The documents are embedded, indexed and reranked on your laptop. Only the
  question and the retrieved chunks go to the cloud model. With the local model in Lab 36, nothing leaves the laptop.
- **Proxy.** Labs 31 and 34–37 call your Foundry deployment. Against a private Foundry resource behind a corporate
  proxy they need `.openai.azure.com` in `NO_PROXY` — see [Proxy: set, check, unset](../README_Reproduce_Demo.md#proxy-set-check-unset).
- **A stalled `hf download`.** Behind some proxies a large file stops part-way. Run the same command again. If it
  starts from zero every time, fetch the large file with `curl -L -C - -o <file> https://huggingface.co/<repo>/resolve/main/<file>`,
  which resumes. Check that the folder holds `openvino_model.bin` and no `.incomplete` file before you run a lab.
- **Fine-tuning: keep the prompt identical.** `SYSTEM` and `enable_thinking=False` must be the same in Labs 38 and 39:
  an adapter only works with the prompt it was trained on. Lab 38 trains with `lora_alpha = r`, so OpenVINO applies
  the adapter at weight 1.0; if you change `lora_alpha`, pass `alpha / r` as the weight in `AdapterConfig(adapter, weight)`.
- **Fine-tuning time.** The full Lab 38 run took 26 minutes here; `--quick` (1 epoch) takes about 10 and already
  learns the JSON format. Rebuilding the dataset with Lab 37 changes the tickets, so the Lab 38–39 numbers move.
- **Changing the embedder means re-indexing.** Vectors from two embedding models cannot be compared, and they often
  differ in length. Check three things for a new model: whether queries need a prefix, how many tokens it reads
  (longer text is cut off without an error), and where the text is sent. Lab 40 shows all three.
- **Change one thing, then measure.** `python CustomLLM/Custom_lab35_rag_eval.py --systems naive advanced` takes
  about two minutes. If the number you care about did not move, the change did not help.
- **Your own documents.** Put Markdown files in a folder and pass it to `build_retriever(folder=...)`, or upload them
  in Lab 36. Then write your own golden set: 15 or more questions, with at least two the documents cannot answer.

## Homework

1. Run Labs 31–33. Change the chunk size in Lab 31 to 150 and to 2000 and explain what happens to the answer.
2. Build a RAG assistant over your own documents (at least 10 documents in at least 2 formats). Write a golden set
   of 15 or more questions, including two unanswerable and two that need two documents.
3. Evaluate it with Lab 35: report correct, faithful, retrieval hit, input tokens and seconds for the naive and the
   advanced pipeline, and read ten judge verdicts by hand. Where did the judge get it wrong?
4. Fine-tuning: run Lab 38 with `--quick`, then the full run, and Lab 39. Which kind of ticket does the tuned model
   still get wrong, and what would you add to the training set?
5. Project teams: one slide that says what your project needs — a prompt, RAG, fine-tuning, or a combination — and
   the number you will measure to know that it worked.
