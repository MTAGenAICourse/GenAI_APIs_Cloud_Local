# Workshop live demo guide (PAGA-5: Customizing LLMs with RAG and Fine-Tuning)

A run sheet for demoing Labs 31–40 live, in the order of the PAGA-5 deck
([PAGA-5_Custom_LLM_RAG_FineTuning.pptx](PAGA-5_Custom_LLM_RAG_FineTuning.pptx), in this folder; slide numbers
below refer to it). Each step gives the command, what to show, what students should see, how long it takes and
the talking points.

Every command and timing here was run on the instructor laptop on 2026-12-05: Foundry deployment `gpt-5.4`,
reasoning effort `low`; embedding, reranking and the small local models on the CPU. The retrieval tables
(Labs 32, 33 and the local rows of Lab 40) come out the same on every run. Everything a cloud model writes
changes from run to run: answers, token counts, seconds, and the judge's scores in Lab 35 by a question or two.

What each lab teaches and the full result tables: [README.md](README.md).

---

## Reproduce every lab

Run from the repo root.

| Lab | Command | Expected | Measured |
| --- | --- | --- | --- |
| 31 | `python CustomLLM/Custom_lab31_rag_from_scratch.py` | 67 chunks, matrix (67, 768); without retrieval "I don't have Zefira's PTO policy"; with retrieval **20 PTO days** `[1]`, 668 input tokens | 11 s |
| 32 | `python CustomLLM/Custom_lab32_chunking_lab.py` | 8 rows; `markdown 500 +header` 0.91 / 0.85 / 0.86 | 26 s, no cloud call |
| 33 | `python CustomLLM/Custom_lab33_hybrid_rerank.py` | 4 rows; `hybrid+rerank` hit 0.93 at 678 ms per query; q23 and q26 still missing | 42 s, no cloud call |
| 34 | `python CustomLLM/Custom_lab34_agentic_rag.py --compare` | single-shot: "The knowledge base does not say"; agentic: Omer Katz, **20 PTO days** | 25 s |
| 35 | `python CustomLLM/Custom_lab35_rag_eval.py --limit 1` | 6 questions × 4 systems, two tables | 41 s |
| 35 | `python CustomLLM/Custom_lab35_rag_eval.py` | 30 questions; correct 0.13 / 0.70 / 0.90 / 1.00 | 147 s |
| 36 | `streamlit run CustomLLM/Custom_lab36_rag_app.py` | "118 chunks indexed"; answers with a `Sources (3)` expander | first load 9 s; 3–5 s per answer |
| 37 | `python CustomLLM/Custom_lab37_finetune_dataset.py --scale 0.1 --out-dir output/tickets_trial` | 54 tickets written, about 52 kept | 31 s |
| 38 | `python CustomLLM/Custom_lab38_finetune_lora.py --quick` | loss 2.168 → about 0.5; all three correct 0% → 50% on 16 tickets | 9.8 min (measured 2026-12-04) |
| 39 | `python CustomLLM/Custom_lab39_finetune_openvino.py --limit 15` | adapter OFF / ON on one ticket; table 0% / 40% / 87% | 120 s |
| 39 | `python CustomLLM/Custom_lab39_finetune_openvino.py` | 75 tickets; all three correct 0% / 33% / 83% | 8.4 min |
| 40 | `python CustomLLM/Custom_lab40_embedders.py` | 5 embedders, one table; cloud model hit 0.89, OpenVINO and PyTorch bge 0.81 | 42 s |

Labs 32, 33 and 39 run entirely on the laptop. Lab 38 downloads `Qwen/Qwen3-0.6B` (about 1.4 GB) on its first run.

---

## Time plan

| Part | Slides | Labs | Minutes |
| --- | --- | --- | --- |
| RAG in one file | 5–7 | 31 | 7 |
| Chunking | 8–9 | 32 | 6 |
| Other embedders (add-on, no slide) | after 9 | 40 | 5 |
| Hybrid search and a reranker | 10–11 | 33 | 7 |
| Agentic RAG | 12–13 | 34 | 6 |
| Evaluation | 14–16 | 35 | 8 |
| The app | 17 | 36 | 8 |
| Fine-tuning | 18–26 | 37, 38, 39 | 15 |
| **Total** | | | **about 62** |

**Short version (25 minutes):** steps 1, 4, 8, 10, 13 and 19.

Two things do not fit in a class and are prepared before it: the full evaluation (2.5 minutes, step 12 shows
its saved report) and the LoRA training (10 to 26 minutes, step 18 starts it and step 19 uses the adapter you
trained earlier).

---

## Before class (15 minutes, plus the training run)

1. **Proxy — in every demo terminal, nowhere else.** Labs 31, 34–37 and the cloud rows of Lab 40 call Foundry.
   A private Foundry resource answers `403 Public access is disabled` to requests that go through the corporate
   proxy. In each **PowerShell** terminal you will demo from:

   ```powershell
   $env:NO_PROXY += ",.openai.azure.com"     # set (this terminal only)
   ```

   Closing the terminal is the undo. Do not use `setx` and do not delete `NO_PROXY`. Details:
   [Proxy: set, check, unset](../README_Reproduce_Demo.md#proxy-set-check-unset). Students on their own Azure
   for Students resources do not need this.
2. **Open two terminals** at the repo root with the environment active (`.venv\Scripts\activate`): **A** for the
   labs, **B** for the Streamlit app and, later, the training run. Do step 1 in both.
3. **Check the models and the adapter:**

   ```powershell
   dir bge-base-en-v1.5-int8-ov, bge-reranker-base-int8-ov, Qwen3-0.6B-fp16-ov, Qwen3-1.7B-int4-ov | Select-Object Name
   dir CustomLLM\finetune_out\triage_lora\adapter_model.safetensors      # 18 MB, written by Lab 38
   ```

   If the adapter is missing, train it now: `python CustomLLM/Custom_lab38_finetune_lora.py` (26 minutes; with
   `--quick` about 10, and then Lab 39 shows about 50% instead of 83%).
4. **Dry-run the two ends of the session:**

   ```powershell
   python CustomLLM/Custom_lab31_rag_from_scratch.py           # expect "20 PTO days" with [1]
   python CustomLLM/Custom_lab39_finetune_openvino.py --limit 5 # expect adapter ON: one line of JSON with "P1"
   ```

5. **Run the full evaluation once**, so its report is on disk for step 12 (2.5 minutes):

   ```powershell
   python CustomLLM/Custom_lab35_rag_eval.py --show-failures
   ```

6. **Lab 40 only:** `pip install sentence-transformers`, and run `python CustomLLM/Custom_lab40_embedders.py`
   once so that the two PyTorch models are downloaded (about 600 MB). The cloud rows need an embeddings
   deployment on your Foundry resource; the lab uses `text-embedding-3-large` unless you pass `--cloud-model`.
7. **Start the app in terminal B** and leave it open in a browser tab:
   `streamlit run CustomLLM/Custom_lab36_rag_app.py`.
8. **Open in the editor:** `CustomLLM/documents/hr_time_off_policy.md`, `Custom_lab31_rag_from_scratch.py` and
   `rag_core.py`. Make the terminal wide (150 columns): the tables of Labs 32, 33 and 40 are wide.

---

## Part 1: RAG from scratch (slides 4–7)

### Step 1. Six steps, one file (slides 5–6)

```powershell
python CustomLLM/Custom_lab31_rag_from_scratch.py
```

- **Expect, in 11 s:**

  ```text
  1. load      12 documents, 30,794 characters
  2. chunk     67 chunks of up to 600 characters, overlap 100
  3. embed     matrix (67, 768) in 2.6s on CPU - this matrix is the 'vector database'
  4. retrieve  "How many PTO days do employees get after 3 years?"
       [1] 0.722  hr_time_off_policy.md   | # Time Off Policy *Document owner: People team ...
  5. augment   prompt = 4 numbered sources + the question (2,499 characters)
  6. generate
  --- WITHOUT retrieval (38 input tokens) ---
  I don't have Zefira's PTO policy in the information provided. ...
  --- WITH retrieval (668 input tokens) ---
  Employees with **3 to 5 completed years of service** on January 1 receive **20 PTO days per year** [1].
  ```

- **Point at:**
  - Line 3. The whole vector database is a NumPy matrix of 67 rows and 768 columns.
  - The four scores. All four chunks come from the right document, with scores between 0.66 and 0.72.
    Cosine scores of a good and a mediocre chunk are close; only the order matters.
  - 38 input tokens against 668. Retrieval is paid for in tokens on every question.
- **Say:** without retrieval the model does not invent a policy. It says it does not have one. Current models
  do that, so RAG today is less about stopping hallucination and more about supplying the facts and making the
  answer checkable: the `[1]` is a chunk you can open.
- **Show in the editor** (slide 6): `retrieve` is one matrix product and an `argsort`; `augment` is string
  formatting that numbers the sources.

### Step 2. A paraphrase, and the stale document appears (slide 7)

```powershell
python CustomLLM/Custom_lab31_rag_from_scratch.py --retrieve-only --question "Can I work from my parents' home abroad for a month?"
```

- **Expect, in 4 s, no cloud call:** rank 1 is `hr_remote_work_policy.md` ("Working from abroad", 0.696), and
  rank 3 is `hr_remote_work_policy_2025_archived.md`.
- **Say:** the question shares almost no words with the policy ("parents' home abroad" against "another
  country"). The embedding matched the meaning. And an archived 2025 policy is already in the top four: an
  old document looks exactly as relevant as the current one. Keep that in mind for step 14.

### Step 3. Break it with the chunk size (slide 8)

```powershell
python CustomLLM/Custom_lab31_rag_from_scratch.py --chunk-size 150 --overlap 30 --k 2
```

- **Expect:** 263 chunks; the two retrieved chunks start in the middle of a sentence; the answer is
  **"The knowledge base does not say how many PTO days employees get after 3 years"**.
- **Say:** the answer is in the documents. The table row "3 to 5 years | 20 days" was cut away from the
  sentence that says what the table is about, and it ranked fourth. With the default `--k 4` the model still
  finds it; with two chunks it does not.
- **The other direction:** `--chunk-size 2000 --overlap 200` gives 23 chunks and the right answer for
  **1,379 input tokens** instead of 668. Large chunks buy recall with tokens.

---

## Part 2: better retrieval (slides 8–11)

### Step 4. Chunking, measured (slides 8–9)

```powershell
python CustomLLM/Custom_lab32_chunking_lab.py
```

- **Expect, in 26 s:** eight rows. Read three of them aloud:

  ```text
  configuration           chunks avg chars  recall    hit    MRR
  fixed 500                   74       458    0.78   0.74   0.68
  recursive 500               83       369    0.91   0.85   0.85
  markdown 500 +header       118       237    0.91   0.85   0.86
  ```

- **Say:**
  - Explain the columns once: recall, the share of evidence passages found in the top 5; hit, the share of
    questions with all their evidence found; MRR, how high the first right chunk ranks.
  - `fixed 500` to `recursive 500`: the same size, and MRR goes from 0.68 to 0.85. Keeping paragraphs and
    tables whole matters more than the size.
  - Look at the `multi_hop` column: 0.40 to 0.60 in every row. No chunker fixes a question that needs two
    documents.
  - One question is about 4 points. 0.85 and 0.89 are the same result.
- **Then show what a header does:**

  ```powershell
  python CustomLLM/Custom_lab32_chunking_lab.py --show q06
  ```

  The question is "What is the pricing for CloudManager Pro?". Scroll to `markdown 500`: the top chunk is the
  "What it does" paragraph, no prices. Then `markdown 500 +header`: the top chunk is the pricing table
  (`Starter | $99 per month ...`), labelled `product_cloudmanager_pro.md > Plans and pricing`.
- **Say:** the table alone never says which product it prices. The header, document title plus heading path,
  puts that back in front of the chunk before it is embedded. It costs a few tokens.

### Step 5 (add-on, no slide). The same index with other embedders

Use this when a student asks "do I need OpenVINO for the embeddings?".

```powershell
python CustomLLM/Custom_lab40_embedders.py
```

- **Expect, in 42 s:**

  ```text
  embedder                                              d  index s  ms/query  recall    hit    MRR
  bge-base-en-v1.5 int8 (OpenVINO GenAI)              768      2.8         9    0.85   0.81   0.85
  BAAI/bge-base-en-v1.5 (sentence-transformers)       768      4.0        19    0.85   0.81   0.85
  all-MiniLM-L6-v2 (sentence-transformers)            384      0.6         6    0.80   0.74   0.72
  text-embedding-3-large (embeddings API)            3072      3.7       319    0.93   0.89   0.88
  text-embedding-3-large, dimensions=256              256      1.9       280    0.93   0.89   0.87
  ```

  and under the table, for the cloud rows: `8,123 tokens sent to the API (chunks + questions)`.
- **Show in the editor:** `SentenceTransformerEmbedder` and `CloudEmbedder` in `Custom_lab40_embedders.py`.
  Each is two methods, `embed_documents` and `embed_query`, about 15 lines. The `Retriever` of `rag_core.py`
  is unchanged.
- **Say:**
  - Rows 1 and 2 are the same model: once as an int8 OpenVINO file, once as the original PyTorch weights.
    The scores are identical and OpenVINO answers a query in half the time. Quantization cost nothing here.
  - Row 3 is a much smaller model: faster, and it loses two questions.
  - The cloud model finds one or two more questions, at 300 ms per query (network time) and with every chunk
    and every question sent to the API. Cut to 256 numbers per vector it scores the same; the index is a
    twelfth of the size.
  - Three things to check for any new embedder: does the query side need a prefix (bge does), how many tokens
    does it read (256 for MiniLM, 512 for bge, about 8,000 for the cloud model; longer text is cut off without
    an error), and where does the text go.
  - Change the embedder and you re-index everything. Vectors of two models cannot be compared.
- **Without a cloud embeddings deployment:** `--embedders openvino st-bge st-minilm st` stays on the laptop
  (22 s). The `st` row is `BAAI/bge-small-en-v1.5`, or any Hugging Face model you pass with `--st-model`.
  A row whose model or deployment is missing prints `skipped:` with the reason, and the lab goes on.
- **One query, all embedders:** add `--query "Do students get a cheaper price?"`. Every embedder puts
  "Is there an academic discount?" first, although the question has none of those words.

### Step 6. Hybrid search and a reranker (slides 10–11)

```powershell
python CustomLLM/Custom_lab33_hybrid_rerank.py
```

- **Expect, in 42 s:**

  ```text
  retriever        recall    hit    MRR  ms/query
  vector             0.85   0.81   0.85         9
  bm25               0.81   0.78   0.72         0
  hybrid             0.83   0.78   0.83         8
  hybrid+rerank      0.96   0.93   0.83       678

  Still missing after hybrid+rerank (one search per question cannot gather two separate facts):
    q23 [multi_hop] How many PTO days does the engineering manager who owns DataSync get in 2026?
    q26 [multi_hop] Who manages the team that handles tickets about schema drift, and in which office ...
  ```

- **Say:** this is not the textbook result. Fusing keyword and vector search did not beat vector search alone
  on this corpus (0.78 against 0.81). The gain came from the reranker, 0.93, and it costs 0.7 seconds per
  query on the CPU. Measure on your own documents before you add a component.
- **Remember q23.** It is the question of step 8.

### Step 7. Look inside one query (slide 11)

```powershell
python CustomLLM/Custom_lab33_hybrid_rerank.py --query "SV-2210"
python CustomLLM/Custom_lab33_hybrid_rerank.py --query "I want to spend a month working from my parents' place in another country. Is that OK?"
```

- **Expect, first query (7 s):** `bm25` returns exactly two chunks, the two that contain the token `SV-2210`.
  `vector` puts a chunk about **SV-2301**, a different error, in second place.
- **Say:** an embedding is vague about exact strings: SV-2301 looks like SV-2210 to it. Keyword search knows
  one thing, the token, and knows it exactly. In a corpus with hundreds of part numbers and error codes that
  is why BM25 earns its place.
- **Expect, second query (5 s):** `vector` puts the current policy first (0.674); `bm25` puts the **archived
  2025 policy** first (18.4 against 16.3); and `hybrid+rerank` also puts the archived policy first.
- **Say:** be honest about this one. The reranker scores relevance, not dates. Both policies reach the model,
  and the instruction "use the current one and say the other is outdated" does the rest. A retriever cannot
  tell which document is in force unless you give it metadata to filter on.

---

## Part 3: retrieval as a tool (slides 12–13)

### Step 8. One search is not enough for two facts

```powershell
python CustomLLM/Custom_lab34_agentic_rag.py --compare
```

- **Expect, in 25 s:**

  ```text
  --- SINGLE-SHOT RAG: one search with the user's words, then answer ---
  The knowledge base does not say. It says DataSync is owned by the **Data team** [1], and PTO in 2026
  depends on an employee's **completed years of service on January 1** [2]. ...
      1 search | 339 input tokens | 5.8s

  --- AGENTIC RAG: the model searches until it has what it needs ---
    turn 1: search("team that owns DataSync engineering manager")
    turn 2: search("2026 PTO days engineering manager Omer Katz")
    turn 3: search("PTO policy 2026 days by tenure employee handbook")
  The engineering manager who owns DataSync is **Omer Katz** [1]. ...
  **Arithmetic:** Aug 2022 → Jan 1, 2026 = **3 completed years** → **20 PTO days** [6]
      3 searches in 4 model turns | 2695 input tokens | 13.0s | gpt-5.4
  ```

- **Point at:** the second search query. It contains "Omer Katz", a name that is not in the user's question.
  The model read the first result and used it to write the next query.
- **Say:**
  - The single-shot answer is faithful and wrong: every sentence in it is supported by its sources, and the
    user still did not get the answer. Remember that for the evaluation.
  - The price is on the last line: 2,695 input tokens against 339, 13 seconds against 6. The number of
    searches varies: two in some runs, three in this one.
  - This is the agent loop of Lab 17 with one tool, `search_knowledge_base`, capped at six turns in code.

### Step 9. A question the documents cannot answer

```powershell
python CustomLLM/Custom_lab34_agentic_rag.py --question "What is Zefira's stock ticker symbol?"
```

- **Expect, in 16 s:** two searches with different wording, then "I couldn't find any stock ticker symbol in
  the knowledge base". 1,717 input tokens.
- **Say:** it tried twice and stopped. "The knowledge base does not say" is the correct answer here, and the
  loop paid 1,700 tokens to give it. A single-shot pipeline gives the same answer for about 350.

---

## Part 4: evaluation (slides 14–16)

### Step 10. Four systems, six questions, live

```powershell
python CustomLLM/Custom_lab35_rag_eval.py --limit 1
```

- **Expect, in 41 s:** one question of each kind, four systems.

  ```text
  system     correct  faithful  retr. hit  in tokens  s/question
  no-rag        0.17         -          -         54         3.6
  naive         0.83      1.00       0.60        462         2.6
  advanced      0.83      1.00       0.80        360         3.3
  agentic       1.00      0.83       1.00       1328         7.2
  ```

- **Say:** with six questions one answer is 17 points. Never report a number from six questions. This run is
  here to show the mechanics: a golden set with reference answers, the systems, and a judge.
- **Show in the editor:** `golden_set.json`, one entry: `question`, `answer`, `evidence`, `category`.

### Step 11. The full run and its report (slides 15–16)

Open the report of the run you made before class:

```powershell
type output\lab35_rag_eval.md
```

- **Expect (the run of 2026-12-05, 147 s):**

  ```text
  system     correct  faithful  retr. hit  in tokens  s/question
  no-rag        0.13         -          -         52         2.8
  naive         0.70      1.00       0.63        469         2.9
  advanced      0.90      1.00       0.93        348         3.9
  agentic       1.00      1.00       1.00       1313         6.8

  correct, by question type        fact  paraphrase  exact_code  stale  multi_hop  unanswerable
  no-rag                           0.00        0.20        0.00   0.00       0.00          1.00
  naive                            0.80        0.60        0.75   1.00       0.20          1.00
  advanced                         1.00        1.00        1.00   1.00       0.40          1.00
  agentic                          1.00        1.00        1.00   1.00       1.00          1.00
  ```

- **Say:**
  - Read the second table by column, not by row. Better retrieval fixed facts, paraphrases and error codes.
    Only the loop fixed `multi_hop`: 0.20, 0.40, 1.00.
  - `advanced` uses fewer input tokens than `naive` (348 against 469) and is more often right: better
    chunks are shorter chunks.
  - `no-rag` scores 1.00 on unanswerable questions. A system that always says "I don't know" gets those
    right. That is why you never look at one category alone.
  - `faithful` is 1.00 for the naive system while it is correct 70% of the time. Faithful means "supported by
    the sources it was shown", and "the sources do not say" is faithful. The two columns measure different
    failures: correct is about the whole system, faithful is about the model.

### Step 12. Read the judge's verdicts

```powershell
python CustomLLM/Custom_lab35_rag_eval.py --systems advanced --show-failures
```

- **Expect, in about 100 s** (start it, and talk through slide 16 while it runs): one table row and the answers
  the judge marked wrong, each with the judge's reason.
- **Point at one verdict** (from the run of 2026-12-05):

  ```text
  [advanced] q16 (paraphrase) We are late paying. When do you cut off our service?
      answer: Zefira suspends service when an invoice is **21 days overdue**. ...
      judge:  It correctly states suspension at 21 days overdue, but it omits that data is deleted only
              after 90 days of suspension.
  ```

- **Say:**
  - Is that answer wrong? The customer asked when the service is cut off, and got it. The reference answer
    happens to include one more fact. Half of the "failures" of a good system are arguments with the
    reference answer. Read ten verdicts by hand before you trust a score.
  - This run gave `advanced` 0.83; the run an hour earlier gave 0.90. Same code, same questions. Two
    questions out of thirty moved. That is the size of the noise, and a change smaller than that is no change.
  - The judge is the same model as the system it judges.

---

## Part 5: the app (slide 17)

The app is already running in terminal B (`streamlit run CustomLLM/Custom_lab36_rag_app.py`). The caption under
the title reads `118 chunks indexed - single-shot - hybrid+rerank, top 3`.

### Step 13. An answer you can check

Click the sample question **How many days per week can employees work remotely?** in the sidebar.

- **Expect, in about 4 s:** "Employees may work remotely up to **3 days per week** [3]. The **2 days per week**
  rule in the archived 2025 policy is outdated [1]. ..." and a footer such as
  `gpt-5.4 · hybrid+rerank · 296 input tokens · 4.4s`.
- **Open `Sources (3)`.** Source [1] is `hr_remote_work_policy_2025_archived.md > Summary (2025 rules)`; the
  current policy is [2] and [3].
- **Say:** the archived document was ranked first, and the answer is still right, because the model was told
  what to do when sources disagree. And you can see that, because the sources are on the screen. An answer
  without its sources would look exactly the same if it were wrong.

### Step 14. The same question on a small local model

In the sidebar set **Model** to **Qwen3-1.7B (on this laptop)** and click the same sample question.

- **Expect, in about 13 s** (the first call loads the model): the same three sources, and an answer that picks
  the archived policy: "Employees can work remotely up to 2 days per week according to the 2025 policy [1].
  ... Therefore, the answer is 2 days per week." Footer: `Qwen3-1.7B-int4-ov · hybrid+rerank · 12.4s`.
- **Say:** nothing left the laptop this time, and the answer is wrong. Same retrieval, same sources, same
  instruction. The 1.7-billion-parameter model could not resolve the conflict between two documents.
  Retrieval gives a model the facts; reasoning over conflicting facts is still the model's job.
  The wording changes from run to run; it was wrong in the same way in the run of 2026-12-05.
- **Set Model back to the cloud model.**

### Step 15. Agentic mode, and your own document

1. Set **Answering** to **agentic** and click **How many PTO days does the engineering manager who owns
   DataSync get in 2026?** The searches appear one by one in a status box; the answer is 20 days. Footer:
   `gpt-5.4 · 2 searches · 1750 input tokens · 10.9s`. Set **Answering** back to **single-shot**.
2. Click **What is Zefira's stock ticker symbol?** Expect "The knowledge base does not say ...". Open the
   sources: the best reranker score is 0.05. Nothing relevant was found, and the scores say so.
3. Under **Add your own documents**, upload any short `.md` or `.txt` file (a page of your own notes; a
   `.pdf` needs `pip install pypdf`). The caption changes from 118 chunks to more (121 with the 500-character
   test file used on 2026-12-05). Ask a question the file answers, then one it does not. In the test, a
   question about the uploaded policy was answered with `[1] parking_policy.md > Cost` (score 0.972), and a
   question the file could not answer got "The knowledge base does not say".

- **Say:** uploaded files are indexed for this browser session next to the Zefira documents, with the same
  chunker and the same retriever. This is homework item 2 in one click.

---

## Part 6: fine-tuning (slides 18–26)

Slides 18–19 first: RAG gave the model knowledge; fine-tuning changes behaviour. The task is support-ticket
triage: a free-text ticket in, one JSON record out.

### Step 16. The training data (slides 20–21)

```powershell
Get-Content CustomLLM\finetune_data\tickets_train.jsonl -TotalCount 2
(Get-Content CustomLLM\finetune_data\tickets_train.jsonl).Count      # 359
```

- **Show:** one line: a `ticket`, then `product`, `severity`, `team`, `summary`. Then open
  `CustomLLM/documents/support_runbook.md` at the severity rules: the labels follow this document.
- **Say:** nobody has a thousand labelled tickets on the first day. A large model wrote these and labelled
  them; a small model will learn from them. That is distillation.

### Step 17. Distil a small set, live (slide 20)

```powershell
python CustomLLM/Custom_lab37_finetune_dataset.py --scale 0.1 --out-dir output/tickets_trial
```

- **Expect, in 31 s:**

  ```text
  Teacher: gpt-5.4. Writing 54 tickets in 22 calls...
    got 54 tickets, 54 unique  (19 s)
  Labelling in 6 calls...
    labelled 54, kept 52, rejected 2: {'ticket length': 1, 'label disagrees with the situation': 1}
  Wrote 38 train -> output\tickets_trial\tickets_train.jsonl
        14 test  -> output\tickets_trial\tickets_test.jsonl
  ```

  and a class-balance table. The counts of kept and rejected tickets change from run to run.
- **Point at:** `rejected 2`. The tickets were written for a planned situation and labelled in a separate call
  that saw only the ticket and the runbook. When the two disagree, the ticket is thrown away.
- **Say:** that check is the quality control of the dataset. In the full run it rejected 22 of 456 tickets.
- The `--out-dir` matters: without it the lab refuses to overwrite the dataset that Labs 38–39 were measured on.

### Step 18. Start the training, do not wait for it (slides 22–23)

Terminal **B** (stop the app with Ctrl+C first, or open a third terminal):

```powershell
python CustomLLM/Custom_lab38_finetune_lora.py --quick --out-dir output/lab38_demo
```

- **Expect:** after about 40 s the "before" line, then a loss line every 10 steps, about two minutes apart:

  ```text
  Before training:
    base model     valid JSON  75% | product  31% | severity   0% | team   0% | all three   0%   (25 s for 16 tickets)
  LoRA rank 16: training 4,587,520 of 600,637,440 parameters (0.76%)
  Training: 1 epoch(s) x 45 steps, batch 8, lr 0.0005
    epoch 1  step   1  loss 2.168      10 s
    epoch 1  step  10  loss 1.183     123 s
  ```

- **Say:**
  - Before training: severity 0%, team 0%. The base model writes "high" and "IT Support". It has never seen
    Zefira's severity scale or team names.
  - 4.6 million numbers are trained, 0.76% of the model. The other 596 million are frozen. That is slide 22.
  - The loss falls from 2.17 to 1.18 in ten steps, on a laptop CPU.
- **Leave it running** (it takes 9.8 minutes in all and ends with "All three fields correct: 0% -> 50%"), or
  stop it with Ctrl+C. `--out-dir output/lab38_demo` keeps it away from the adapter of step 19.
- The complete `--quick` run was measured on 2026-12-04; on 2026-12-05 it was checked up to step 10, with the
  same loss values.

### Step 19. The adapter in OpenVINO: off, then on (slides 24–25)

Terminal **A**. This uses the adapter you trained before class:

```powershell
python CustomLLM/Custom_lab39_finetune_openvino.py --limit 15
```

- **Expect first, after about 10 s:**

  ```text
  One ticket, adapter off then on:
    ticket     : Nobody in our office can open CloudManager Pro, and the API our reports use is unreachable too. ...
    adapter OFF: ```json { "product": "CloudManager Pro", "severity": "high", "team": "IT Support", ... } ```
    adapter ON : {"product": "CloudManager Pro", "severity": "P1", "team": "Platform", "summary": "..."}
    truth      : {"product": "CloudManager Pro", "severity": "P1", "team": "Platform"}
  ```

- **Stop here and read the two lines aloud.** Off: a Markdown code fence, severity "high", a team called
  "IT Support" that does not exist. On: one line of JSON, `P1`, `Platform`. Same model file, same two-line
  prompt, one 18 MB file of difference.
- **Then, after about two minutes in all:**

  ```text
  system                         valid JSON  product  severity   team  all three  prompt tok  s/ticket
  (a) base, short prompt                73%      33%        0%     0%         0%         117      3.13
  (b) base, runbook in prompt          100%      73%       60%    87%        40%         917      2.44
  (c) LoRA-tuned, short prompt         100%      93%       93%    93%        87%         117      1.67
  ```

- **Say:**
  - Row (b) is the alternative to fine-tuning: paste the whole runbook into every prompt. 917 tokens per
    ticket instead of 117, and the small model still gets 40%.
  - Row (c) has the rules in the weights: the short prompt, 87%, and valid JSON every time.
  - These are 15 tickets, one ticket is 7 points. On all 75 the numbers are 0%, 33% and 83% (slide 25); that
    run takes 8.4 minutes: `python CustomLLM/Custom_lab39_finetune_openvino.py`.
- **Show the mistakes** at the end of the output:

  ```text
  The tuned model is wrong on 2 of 15 tickets. The first 2:
    truth ['DataSync', 'P3', 'Data']   model ['DataSync', 'P2', 'Data']
    truth ['DataSync', 'P4', 'Data']   model ['CloudManager Pro', 'P4', 'Platform']
  ```

- **Say:** the tuned model fails without warning. The output is well-formed JSON with a wrong severity, and
  nothing in it says "I am not sure". Then slide 26: the test tickets come from the same generator as the
  training tickets, so real tickets will be harder than this.
- **Show in the editor** (slide 24): the three lines `ov_genai.Adapter(...)`, `AdapterConfig(adapter)`, and
  `adapters=` in the `generate` call. The adapter is chosen per call: one pipeline, base model and tuned model.

---

## After class

1. Stop the Streamlit app and any training run (Ctrl+C in their terminals).
2. Close the demo terminals: that undoes the session-only `NO_PROXY` setting.
3. The session wrote `output/tickets_trial/`, `output/lab38_demo/` (if the training finished),
   `output/lab35_rag_eval.json` and `.md`, and `output/lab39_finetune_*`. The `output/` folder is not committed.
4. **Run the full Lab 39 again before you quote its files.** `--limit 15` overwrote
   `output/lab39_finetune_comparison.txt` and `output/lab39_finetune_outputs.jsonl` with 15 tickets:
   `python CustomLLM/Custom_lab39_finetune_openvino.py` (8.4 minutes) restores the 75-ticket version.
   The same holds for Lab 35: `--limit 1` and `--systems advanced` overwrite `output/lab35_rag_eval.*`.

---

## If something goes wrong

| Symptom | Fix |
| --- | --- |
| `403 Public access is disabled` | This terminal still uses the corporate proxy: `$env:NO_PROXY += ",.openai.azure.com"`, then re-run |
| "Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY ..." | The Lab 01 keys are missing from `.env` in the repo root |
| `Model folder not found: ...bge-base-en-v1.5-int8-ov` (or the reranker) | Run the two `hf download` commands of [README.md](README.md#setup) from the repo root |
| A model folder exists but the lab fails while loading it | A download stopped part-way: the folder must hold `openvino_model.bin` and no `.incomplete` file. See Tips in [README.md](README.md#tips) |
| Lab 31 answers "The knowledge base does not say" for the PTO question | You left `--chunk-size 150 --k 2` from step 3 in the command. Run it without options |
| Labs 32, 33, 40: the table wraps and is unreadable | Make the terminal 150 columns wide, or reduce the font |
| Lab 35 scores differ from this guide by 0.03 to 0.07 | Expected: one or two of 30 answers were judged differently. See step 12 |
| Lab 36: "Could not answer: ..." in the chat | The message says what is missing: the `.env` keys for the cloud model, or `Qwen3-1.7B-int4-ov` for the local one |
| Lab 36: port already in use | `streamlit run CustomLLM/Custom_lab36_rag_app.py --server.port 8502` |
| Lab 37: "tickets_train.jsonl exists ... pass --overwrite" | Intended. Add `--out-dir output/tickets_trial`; do not pass `--overwrite` in class |
| Lab 38 prints nothing for a minute | It is loading the model and measuring 16 tickets first. The first run also downloads 1.4 GB |
| Lab 39: adapter file not found | Train it: `python CustomLLM/Custom_lab38_finetune_lora.py` (26 minutes), or pass `--adapter` with the path of a `--quick` adapter |
| Lab 39: adapter ON still writes "high" and a code fence | The prompt differs from the training prompt. `SYSTEM` and `enable_thinking=False` must be identical in Labs 38 and 39 |
| Lab 40: a row says `skipped: NotFoundError ... deployment ... does not exist` | No embeddings deployment of that name on your resource. Pass yours with `--cloud-model`, or leave the cloud rows out with `--embedders openvino st-bge st-minilm` |
| Lab 40: `pip install sentence-transformers` | Do that; it uses the PyTorch that Lab 38 installed |
| Lab 40: the first run of an `st-*` row is slow | It downloads the model from Hugging Face. Run it once before class |
