# PAGA-6 live demo guide (Customizing LLMs: RAG step by step, and fine-tuning with images)

A run sheet for reproducing and demoing everything shown in [PAGA-6-Custom.pptx](PAGA-6-Custom.pptx) (41 slides;
slide numbers below refer to it). Each step gives the command, what students should see, how long it takes and
what to point at.

- **What to say on each slide:** [PAGA-6_Speaker_Notes.md](PAGA-6_Speaker_Notes.md).
- **Key points per slide, with the slide pictures, for students:** [PAGA-6_Lecture.html](PAGA-6_Lecture.html).
- **The numbers that the example scripts do not print themselves** (slides 13, 15, 16, 17, 26) come from one
  helper in this repository: [paga6_demo_checks.py](paga6_demo_checks.py).

Every command here was run on the instructor laptop on 2026-12-06, in PowerShell, from a fresh clone: Windows 11,
Python 3.14, `gpt-5.4` and `text-embedding-3-large` on Microsoft Foundry, Stable Diffusion 1.5 on the CPU.
The chunk counts, the retrieval scores, the similarity numbers and the pictures come out the same on every run.
Everything a chat model writes changes from run to run: the wording of answers and the seconds.

---

## Where the code is

PAGA-6 uses two other repositories of the course, not the labs of this one.

| What | Repository | Branch to use on 2026-12-06 |
| --- | --- | --- |
| The six RAG scripts (slides 6–27) | [MTAGenAICourse/CustomLLM](https://github.com/MTAGenAICourse/CustomLLM) | `fix/run-on-current-packages` ([pull request 1](https://github.com/MTAGenAICourse/CustomLLM/pull/1)) |
| The image script (slides 33–38) | [MTAGenAICourse/OPENVINO-GENAI-SAMPLES](https://github.com/MTAGenAICourse/OPENVINO-GENAI-SAMPLES) | `fix/openvino-2026-imports` ([pull request 1](https://github.com/MTAGenAICourse/OPENVINO-GENAI-SAMPLES/pull/1)) |
| Labs 35, 39 and 40 (slides 20, 27, 37) and the helper | this repository | `main` |

The two branches hold the fixes that slides 8 and 33 describe. On `main` of CustomLLM, five of the six scripts stop
with a 404 on a Foundry resource, the Gradio chat shows "Error", and Streamlit is not installed; on `main` of the
samples, the image script stops at `import openvino.runtime`. **Once the two pull requests are merged, clone `main`
(leave out `-b ...`) and everything below stays the same.** Students who work on `main` before the merge make the
changes by hand, as slides 8 and 33 show.

---

## Reproduce everything

Terminal **A** is in the CustomLLM clone with its own virtual environment. Terminal **B** is at the root of this
repository with `.venv`. `$R` is the path of this repository. Setup for both is in [Set up once](#set-up-once).

| Step | Slides | Terminal | Command | Expected | Measured |
| --- | --- | --- | --- | --- | --- |
| 1 | 7–8 | A, in `techcorp\` | `python ..\rag_chatbot.py` with `OPENAI_EMBEDDING_MODEL=text-embedding-3-small` | `openai.NotFoundError: Error code: 404 - The API deployment for this resource does not exist.` | 5 s |
| 2 | 9–11, 15, 18, 19, 21 | A | `python rag_educational.py` | 3 files, 7 chunks, 3072 dimensions, model `gpt-5.4`, "20 days of PTO" | 8 s without pauses |
| 3 | 13 | A | `python -c "from rag_educational import RAGEducational; RAGEducational().experiment_chunk_sizes()"` | 19 / 7 / 4 chunks, 132 / 360 / 668 characters | 2 s, no model call |
| 3 | 13 | A | `python $R\paga6_demo_checks.py chunks` | precision@3 0.87 / 0.73 / 0.53, complete 5 of 5, 480 / 1135 / 1809 characters | 9 s |
| 4 | 15 | A | `python $R\paga6_demo_checks.py embed` | 3072 numbers, length 1.0004 | 4 s |
| 4 | 16 | A | `python $R\paga6_demo_checks.py similarity` | 0.696 … 0.064 and 0.927 … 0.685 | 6 s |
| 5 | 17, 19 | A | `python $R\paga6_demo_checks.py faiss-score` | 1.1023 / 1.4838 / 1.5539 next to cosine 0.449 / 0.259 / 0.224 | 6 s |
| 6 | 22 | A, in `techcorp\` | `python ..\rag_chatbot.py` | 5 chunks; four answers; the fallback sentence for the stock ticker | 15 s without typing |
| 7 | 23 | A | `python rag_chatbot_advanced.py` | `Answer: Employees may work remotely up to 3 days per week. ...` | 7 s |
| 7 | 23 | A | the Azure one-liner of step 7 | `AzureChatOpenAI \| The company core hours are 10 AM to 3 PM.` | 6 s |
| 8 | 24 | A | `streamlit run rag_streamlit.py` | a chat page; answers with a `Sources:` line | page in 6 s; 3–5 s per answer |
| 9 | 24 | A | `python rag_web_interface.py` | `Initialized! Loaded 3 documents, created 7 chunks`; answer with the retrieved chunks beside it | page in 6 s |
| 10 | 25–26 | A | `python $R\paga6_demo_checks.py evaluate` | `Passed: 2 (40.0%)`, relevance 0.30, source accuracy 1.00; five correct answers | 13 s |
| 11 | 20 | B | `python CustomLLM/Custom_lab40_embedders.py --embedders st-minilm st openvino cloud cloud-256` | five rows; hit 0.74 / 0.85 / 0.81 / 0.89 / 0.89 | 49 s |
| 11 | 27 | B | `python CustomLLM/Custom_lab35_rag_eval.py --limit 1` | 6 questions × 4 systems | 41 s (measured 2026-12-05) |
| 12–15 | 33–36 | B | the picture script of [Before class](#before-class-about-35-minutes-most-of-it-waiting), item 5 | 12 pictures in `output\paga6`, the same pixels as on the slides | 19 min in total |
| 16 | 37 | B | `python CustomLLM/Custom_lab39_finetune_openvino.py --limit 15` | adapter OFF / ON on one ticket; 0% / 40% / 87% | 120 s (measured 2026-12-05) |

---

## Time plan

| Part | Slides | Steps | Minutes |
| --- | --- | --- | --- |
| Setup check and the 404 | 7–8 | 1 | 5 |
| The pipeline, one step at a time | 9–21 | 2–5 | 20 |
| The chatbot, the providers, two web pages | 22–24 | 6–9 | 12 |
| Evaluation | 25–27 | 10–11 | 8 |
| Fine-tuning with images | 30–37 | 12–16 | 15 |
| **Total demo time** | | | **about 60** |

**Short version (25 minutes):** steps 2, 4, 5, 6, 10 and 14.

Three things do not fit in a class and are prepared before it: the installation (4 minutes), the twelve pictures
(19 minutes; in class you generate one and show the rest), and the Lab 38 adapter that step 16 uses (it is already
on this laptop).

---

## Set up once

About 6 minutes, most of it `pip install`. This puts both clones in a new folder, `%USERPROFILE%\paga6`, so nothing
in an older copy of the examples is touched.

```powershell
mkdir $HOME\paga6; cd $HOME\paga6
git clone -b fix/run-on-current-packages https://github.com/MTAGenAICourse/CustomLLM.git
git clone --depth 1 -b fix/openvino-2026-imports https://github.com/MTAGenAICourse/OPENVINO-GENAI-SAMPLES.git
cd CustomLLM
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt          # measured: 225 s
```

It installed langchain 1.5.2, langchain-openai 1.8.7, openai 3.65.0, faiss-cpu 1.16.1, gradio 6.33.0 and
streamlit 1.68.0. If PowerShell refuses to run `Activate.ps1`, allow scripts for this terminal only:
`Set-ExecutionPolicy -Scope Process Bypass`.

**The `.env` file of the clone.** Students copy `.env.example` to `.env` and fill in their values. On the
instructor laptop, this builds it from the keys already in this repository's `.env`, without showing them:

```powershell
$R = "$HOME\GenAI_APIs_Cloud_Local"          # this repository; change it if your clone is elsewhere
$v = @{}
Get-Content "$R\.env" | ForEach-Object { if ($_ -match '^\s*([A-Z_]+)\s*=\s*"?([^"]*)"?\s*$') { $v[$Matches[1]] = $Matches[2] } }
@"
OPENAI_API_KEY=$($v.AZURE_OPENAI_API_KEY)
OPENAI_BASE_URL=$($v.AZURE_OPENAI_ENDPOINT.TrimEnd('/'))/openai/v1/
OPENAI_CHAT_MODEL=gpt-5.4
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
AZURE_OPENAI_API_KEY=$($v.AZURE_OPENAI_API_KEY)
AZURE_OPENAI_ENDPOINT=$($v.AZURE_OPENAI_ENDPOINT)
AZURE_DEPLOYMENT_NAME=gpt-5.4
"@ | Set-Content -Encoding ascii .env
git status --short                           # prints nothing: .env is ignored by the clone's .gitignore
```

The first four lines are what every script needs. The three `AZURE_` lines are only for the Azure provider in
step 7. Use the names of your own deployments if they differ.

---

## Before class (about 35 minutes, most of it waiting)

1. **Open terminal A** (PowerShell) and prepare it. Do this in every terminal you use for the CustomLLM clone:

   ```powershell
   cd $HOME\paga6\CustomLLM
   .\venv\Scripts\Activate.ps1
   $R = "$HOME\GenAI_APIs_Cloud_Local"
   $env:PYTHONUTF8 = "1"
   $env:NO_PROXY += ",.openai.azure.com,localhost,127.0.0.1"     # this terminal only
   Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue  # this terminal only; see below
   ```

   - **`OPENAI_API_KEY` in the terminal wins over `.env`.** If Windows or the terminal already has an
     `OPENAI_API_KEY` for another service, `load_dotenv()` does not replace it, and every call goes to Foundry
     with the wrong key: `401 - Access denied due to invalid subscription key`. The last line removes the
     variable from this terminal only; a Windows setting is not changed. With no such variable it does nothing.
   - **Proxy.** A private Foundry resource answers `403 Public access is disabled` through the corporate proxy,
     and the browser pages run on `localhost`. Closing the terminal is the undo. Details:
     [Proxy: set, check, unset](README_Reproduce_Demo.md#proxy-set-check-unset).

2. **Check the settings** (2 s):

   ```powershell
   python -W ignore -c "import os, rag_chatbot as r; print('chat model:', r.Config.MODEL_NAME, '| embedding model:', r.Config.EMBEDDING_MODEL, '| key set:', bool(os.getenv('OPENAI_API_KEY')), '| base URL set:', bool(os.getenv('OPENAI_BASE_URL')))"
   ```

   Expect `chat model: gpt-5.4 | embedding model: text-embedding-3-large | key set: True | base URL set: True`.

3. **Start from a clean state** (also between two rehearsals):

   ```powershell
   Remove-Item -Recurse -Force documents, vectorstore, vectorstore_faiss, vectorstore_azure, vectorstore_streamlit, techcorp -ErrorAction SilentlyContinue
   mkdir techcorp | Out-Null
   ```

4. **Dry-run step 2** once: `python rag_educational.py`, Enter four times, then `quit`. It writes the three
   TechStart sample files into `documents\`, which steps 3, 4, 5, 7, 8, 9 and 10 use.

5. **Generate the pictures of slides 33–36** in terminal B (19 minutes; run it while you prepare the rest):

   ```powershell
   cd $HOME\GenAI_APIs_Cloud_Local
   .venv\Scripts\Activate.ps1
   $S = "$HOME\paga6\OPENVINO-GENAI-SAMPLES\image_gen_ov_finetuned.py"
   $M = ".\stable-diffusion-v1-5-int8-ov"          # the model of Lab 09
   $O = "output\paga6"
   mkdir "$O\photo", "$O\wc" -Force | Out-Null

   # slide 34: one photo as the start image
   python paga6_demo_checks.py robot Data\Robot.jpg "$O\photo"
   $P = "a watercolor painting of a lighthouse on a cliff"
   python $S $M $P --num-steps 20 --output "$O\wc\lighthouse.png"
   foreach ($st in 0.3, 0.6, 0.9) { python $S $M $P --training-dir "$O\photo" --strength $st --num-steps 20 --output "$O\robot_s$st.png" }

   # slides 33 and 35: a folder of three watercolours, and its pixel average
   python $S $M "a watercolor painting of a sailing boat on a lake" --num-steps 20 --output "$O\wc\boat.png"
   python $S $M "a watercolor painting of a mountain village" --num-steps 20 --output "$O\wc\village.png"
   python paga6_demo_checks.py blend "$O\wc" "$O\blend.png"
   foreach ($st in 0.3, 0.6, 0.9) { python $S $M "a red sports car" --training-dir "$O\wc" --strength $st --num-steps 20 --output "$O\car_s$st.png" }
   python $S $M "a red sports car" --num-steps 20 --output "$O\car_text.png"

   # slide 36: guidance scale (7.5 is car_text.png)
   foreach ($g in 2, 12) { python $S $M "a red sports car" --guidance-scale $g --num-steps 20 --output "$O\car_g$g.png" }
   ```

   Each picture takes 67 to 135 s (measured 2026-12-06 with other programs running; 42 to 82 s on 2026-12-05 on
   an idle laptop). The script uses the same starting noise every time, so the files are the same, pixel for pixel,
   as the pictures on the slides. `output\` is not committed.

6. **Check the adapter for step 16:** `dir CustomLLM\finetune_out\triage_lora\adapter_model.safetensors` (18 MB,
   written by Lab 38). Without it, see [CustomLLM/README_Custom_Demo.md](CustomLLM/README_Custom_Demo.md).

7. **Open in the editor:** `rag_chatbot.py`, `rag_educational.py`, `rag_evaluation.py`, `test_cases.json` and
   `documents\hr_policy.txt` from the clone, and `image_gen_ov_finetuned.py` from the samples clone.

---

## Part 1: setup and the 404 (slides 6–8)

### Step 1. What the 2025 code does on today's resource (slide 8)

The branch reads the model names from `.env`. One variable in the terminal puts back the name that `main` has in
the code, and shows the error of slide 8:

```powershell
cd techcorp
$env:OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
python ..\rag_chatbot.py
Remove-Item Env:OPENAI_EMBEDDING_MODEL
cd ..
```

- **Expect, in 5 s:**

  ```text
  📁 No documents found. Creating sample documents...
  ✓ Loaded: company_policy.txt
  ✓ Loaded: employee_benefits.txt
  ✓ Loaded: product_catalog.txt
  Split into 5 chunks
  Creating vector store with embeddings...
  openai.NotFoundError: Error code: 404 - The API deployment for this resource does not exist. ...
  ```

- **Point at:**
  - Loading and splitting work: they need no model. The first model call is the embedding of the chunks.
  - The message says *deployment*. On Foundry a model is reached under the name you deployed it with.
  - The fix on slide 8, rows 1 and 2, and where the branch puts it: `Config` in `rag_chatbot.py` reads
    `OPENAI_CHAT_MODEL` and `OPENAI_EMBEDDING_MODEL`.
- **On your own resource** the old name may exist, and then there is no error to show. Skip the step.
- The run leaves `techcorp\documents\` with the chatbot's own sample files. Step 6 uses them.

---

## Part 2: the pipeline, one step at a time (slides 9–21)

### Step 2. The teaching demo (slides 9–11, 15, 18, 19, 21)

```powershell
python rag_educational.py
```

Press Enter to start, and Enter after each of the first three steps. Then type, one line at a time:

```text
How many PTO days do employees get after 3 years?
retrieval
remote work
stats
quit
```

- **Expect** (condensed; 8 s when nothing waits for you):

  ```text
  STEP 1: DOCUMENT LOADING      Found 3 TXT files   Found 0 PDF files
     Loaded: company_info.txt  Characters: 694      hr_policy.txt  804      product_docs.txt  1038
  STEP 2: TEXT CHUNKING         Input: 3 documents   Output: 7 chunks
  STEP 3: EMBEDDING CREATION    Vector dimensions: 3072
  Chain ready!   Model: gpt-5.4   Retrieval k: 3
  Answer:  Employees with 3 years of service get **20 days of PTO**.
  STEP 4: RETRIEVAL DEMONSTRATION   Query: "remote work"
     Result 1: Similarity Score: 1.1023 (lower = more similar)   Source: hr_policy.txt
     Result 2: Similarity Score: 1.4838 (lower = more similar)   Source: hr_policy.txt
     Result 3: Similarity Score: 1.5539 (lower = more similar)   Source: company_info.txt
  ```

- **Point at:**
  - Slide 10: three small files, each under 1,100 characters. Everything later is easy to follow, and the
    numbers say little about a real knowledge base.
  - Slide 11: 7 chunks from 3 files at 500 characters with 100 overlap.
  - Slide 19: result 1 is the right chunk, and it starts with the working hours. The remote-work rule is a few
    lines further down in the same chunk.
  - Slide 19: type `retrieval`, then `stock ticker symbol`. Three chunks come back for a question no document
    answers. There is no score threshold.
- **The chat commands are `retrieval`, `stats` and `quit`.** There is no command for the chunk-size comparison;
  that is step 3.

### Step 3. Chunk size 200, 500, 1000 (slide 13)

```powershell
python -c "from rag_educational import RAGEducational; RAGEducational().experiment_chunk_sizes()"
python $R\paga6_demo_checks.py chunks
```

- **Expect** from the first command (2 s, no model call): `Chunk Size: 200 → Number of chunks: 19 → Average chunk
  length: 132 chars`, then 7 and 360, then 4 and 668.
- **Expect** from the second (9 s):

  ```text
  3 documents, 5 questions, the 3 closest chunks per question, model text-embedding-3-large
     size  overlap  chunks  average  precision@3  complete  text per question
      200       40      19      132         0.87  5 of 5       480 characters
      500      100       7      360         0.73  5 of 5      1135 characters
     1000      200       4      668         0.53  5 of 5      1809 characters
  ```

- **Point at:** the script counts chunks and does not measure retrieval; the helper builds a FAISS index at each
  size with the same splitter call and asks the five questions of `test_cases.json`. All three sizes find every
  fact; the large chunks send 3.8 times as much text. At size 1000 there are four chunks and three are retrieved.
- **Do not generalise:** three files and five questions.

### Step 4. Embeddings and "automobile accident" (slides 15–16)

```powershell
python $R\paga6_demo_checks.py embed
python $R\paga6_demo_checks.py similarity
```

- **Expect** (4 s and 6 s):

  ```text
  model text-embedding-3-large   text "What is remote work?"
  numbers per text: 3072
  first five: [-0.0262, -0.0358, -0.0166, 0.018, 0.0111]
  length of the vector: 1.0004

  text-embedding-3-large  (3072 numbers per text)   cosine similarity to "automobile accident"
     0.696  car crash
     0.683  vehicle collision
     0.481  the driver hit a tree
     0.439  auto insurance claim form
     0.064  recipe for chocolate cookies

  text-embedding-ada-002  (1536 numbers per text)   cosine similarity to "automobile accident"
     0.927  car crash
     0.937  vehicle collision
     0.857  the driver hit a tree
     0.848  auto insurance claim form
     0.685  recipe for chocolate cookies
  ```

- **Point at:**
  - No word of "car crash" is in "automobile accident", and it scores highest.
  - The two models put the five texts in nearly the same order. Only the first two swap, 0.01 apart.
  - The scale differs: the cookie recipe is 0.064 with one model and 0.685 with the other. A threshold such as
    "ignore everything below 0.5" belongs to one model.
- **"So text-embedding-3-large is better?"** Not shown by this slide. Search uses only the order of the scores.
  The wider spread of the newer model makes the picture easier to read; it does not make retrieval more
  accurate. Measured on the Lab 40 test set (118 chunks, 27 questions, top 3) on 2026-12-06: hit@3 0.89 for
  both models, recall 0.93 for both, mean reciprocal rank 0.88 for `text-embedding-3-large` and 0.90 for
  `text-embedding-ada-002`. To show it, in terminal B:
  `python CustomLLM/Custom_lab40_embedders.py --embedders cloud --cloud-model text-embedding-ada-002`.
- If the second model is not deployed on your resource, the helper prints `skipped` for it. Compare with other
  models with `--also <name> <name>`.

### Step 5. The FAISS score is a distance (slides 17, 19)

```powershell
python $R\paga6_demo_checks.py faiss-score
```

- **Expect** (6 s):

  ```text
  query "remote work"   7 chunks of up to 500 characters   model text-embedding-3-large
     FAISS score   cosine   2 - 2*cosine   chunk
          1.1023    0.449         1.1018   hr_policy.txt: TechStart Inc. - Employee Handbook (2024)
          1.4838    0.259         1.4828   hr_policy.txt: PAID TIME OFF
          1.5539    0.224         1.5528   company_info.txt: TechStart Inc. - Company Overview
  ```

- **Point at:** the first column is what step 2 printed as "Similarity Score". It equals 2 − 2 × cosine: a
  squared distance, where 0 is an identical text and smaller is better. The small difference in the last digits
  is rounding: the vectors have length 1.0003, not exactly 1.

---

## Part 3: the chatbot (slides 22–24)

### Step 6. The chatbot in the terminal (slide 22)

```powershell
cd techcorp
python ..\rag_chatbot.py
```

Type:

```text
What is the remote work policy?
Who has to approve it?
sources
How many PTO days do employees get after 3 years?
What is the company stock ticker symbol?
quit
```

Then `cd ..`.

- **Expect** (`Split into 5 chunks`; 15 s for the index and all answers when nothing waits for typing):
  - A list from `company_policy.txt`: eligible after a 90-day probationary period, core hours 9:00 AM to 3:00 PM,
    internet of at least 25 Mbps.
  - "**manager approval** is required for flexibility outside the core hours."
  - `sources`: four chunks, from `company_policy.txt`, `product_catalog.txt`, `company_policy.txt`,
    `employee_benefits.txt`.
  - "**15 days PTO** for years 1–3, **20 days PTO** for years 4–7. So after 3 years, meaning starting in year 4,
    employees get **20 days of PTO**."
  - "I don't have enough information in the provided documents to answer this question."
- **Point at:**
  - `sources` lists four of the five chunks: k is 4. Nearly the whole knowledge base is in every prompt.
  - The last answer is the exact sentence of the prompt (slide 21). Show it in `rag_chatbot.py`.
  - The follow-up "Who has to approve it?" is searched as typed, without "remote work". It works here only
    because four of five chunks are always retrieved.
- **Why a subfolder:** `rag_chatbot.py` writes its own sample company (TechCorp Solutions) when `documents\` is
  empty. The clone's root holds the TechStart files of step 2, which the evaluation needs.

### Step 7. Other providers (slide 23)

```powershell
python rag_chatbot_advanced.py
python -W ignore -c "from rag_chatbot_advanced import RAGChatbotAdvanced, LLMProvider; bot = RAGChatbotAdvanced(llm_provider=LLMProvider.AZURE_OPENAI, vectorstore_path='./vectorstore_azure'); bot.initialize(); print(type(bot.llm).__name__, '|', bot.ask('What are the company core hours?')['answer'])"
```

- **Expect** (7 s and 6 s): `Created 4 chunks from 3 documents`, `Vector store saved to ./vectorstore_faiss`,
  `Answer: Employees may work remotely up to 3 days per week. Full remote arrangements require VP approval, ...`;
  then `AzureChatOpenAI | The company core hours are 10 AM to 3 PM.`
- **Point at:**
  - One argument, `llm_provider`, changes the provider. The pipeline is the same.
  - The Azure path needs `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` and `AZURE_DEPLOYMENT_NAME`, and it still
    needs `OPENAI_API_KEY`: its embeddings are created with the plain OpenAI class. Without it:
    `Missing credentials`.
  - The second command uses its own index folder. The Azure path embeds with another model, and vectors of two
    models cannot be mixed in one index.
- **Not run:** Gemini (no key) and Ollama (not installed). The table on slide 23 says so.

### Step 8. The Streamlit page (slide 24)

```powershell
streamlit run rag_streamlit.py
```

- The browser opens `http://localhost:8501`. The page builds its index on the first load.
- **Ask:** `How many PTO days do employees get after 3 years?`, then `And how many paid holidays?`
- **Expect:** "Employees with 3–5 years at TechStart get 20 days of PTO per year." and "Employees get 10 paid
  holidays annually.", each with a line `📚 Sources: documents\hr_policy.txt, ...`.
- **Point at:** the sidebar: *Initialize / Refresh*, the upload box for TXT and PDF, *Clear Chat History*.
- Stop it with Ctrl+C before step 9, or keep it and use a second terminal A.

### Step 9. The Gradio page (slide 24)

```powershell
python rag_web_interface.py
```

- Open the address it prints (`http://127.0.0.1:7860`). **Setup** tab: leave the key box empty (the key comes from
  `.env`) and press **Initialize System**. Expect `✅ Initialized! Loaded 3 documents, created 7 chunks`.
- **Chat** tab: ask `How many PTO days do employees get after 3 years?`
- **Expect:** an answer with 20 days, and beside it the retrieved chunks, the first from `hr_policy.txt`
  ("PAID TIME OFF - Years 1-2: 15 days PTO - Years 3-5: 20 days PTO ...").
- **Point at:** the retrieved chunks next to the answer. This is the habit of slide 19 built into the page.
- On `main` before the merge, the answer box shows "Error": slide 8, row 4.

---

## Part 4: evaluation (slides 25–27)

### Step 10. The report says 40% (slides 25–26)

```powershell
python $R\paga6_demo_checks.py evaluate
```

It runs the snippet of the README ("Evaluating Your RAG System") and then prints every answer on one line.
Running `python rag_evaluation.py` by itself prints only how to use it.

- **Expect** (13 s):

  ```text
     Total Tests:      5
     Passed:           2 (40.0%)
     Failed:           3
     Avg Relevance:    0.30 / 1.00
     Avg Source Acc:   1.00 / 1.00
     Avg Response:     2057 ms

  0.57  1.00  PASS  What is the company's remote work policy?
  0.57  1.00  PASS  How many PTO days do employees get after 3 years?
  0.00  1.00  FAIL  What products does the company offer?
        ... offers these products: 1. **CloudManager Pro** ... 2. **DataSync** ... 3. **SecureVault** ...
  0.14  1.00  FAIL  What is the pricing for CloudManager Pro?
  0.20  1.00  FAIL  What are the company core hours?
        ... the company's **core hours** are **10 AM to 3 PM**.
  ```

- **Point at:**
  - Read the three failed answers aloud. All three are correct.
  - The 0.00: the expected text has "Pro," and "DataSync,"; the answer has "**CloudManager Pro**". The metric
    splits at spaces, so no word matches. Show `calculate_relevance` in `rag_evaluation.py`.
  - Source accuracy 1.00 in every row: the index has four chunks and the chatbot retrieves four.
- **The pass rate and the two averages were the same in three runs** (5 and 6 December). The response time and
  the wording change.
- It must run in the clone's root, on the TechStart files. In `techcorp\` the same test cases give 1 of 5 and a
  source accuracy of 0.00, because the expected file names do not exist there (measured 2026-12-05).

### Step 11. An evaluation you can trust (slides 20, 27)

Terminal B, at the root of this repository with `.venv` active and `$env:NO_PROXY += ",.openai.azure.com"`:

```powershell
python CustomLLM/Custom_lab40_embedders.py --embedders st-minilm st openvino cloud cloud-256   # slide 20; 49 s
type output\lab35_rag_eval.md                         # slide 27; the saved report of the full run
```

- **Expect:** the five rows of slide 20, hit 0.74 / 0.85 / 0.81 / 0.89 / 0.89 (measured again 2026-12-06; the
  milliseconds per query vary with the load of the laptop); the four systems of slide 27 (correct 0.13 / 0.73 /
  0.90 / 1.00).
- Keep the `--embedders` list. Without it the script prints its default rows, which have
  `BAAI/bge-base-en-v1.5` through sentence-transformers (hit 0.81) where the slide has `BAAI/bge-small-en-v1.5`
  (hit 0.85).
- If the Lab 35 report is not on disk, `python CustomLLM/Custom_lab35_rag_eval.py` writes it in 2.5 minutes.
  Run sheet for these labs: [CustomLLM/README_Custom_Demo.md](CustomLLM/README_Custom_Demo.md).

---

## Part 5: fine-tuning with images (slides 30–37)

All commands in terminal B, with `$S`, `$M` and `$O` set as in [Before class](#before-class-about-35-minutes-most-of-it-waiting),
item 5. Open the folder of prepared pictures once: `ii output\paga6`.

### Step 12. What the "training set" becomes (slide 33)

```powershell
python paga6_demo_checks.py blend "$O\wc" "$O\blend.png"; ii "$O\blend.png"
```

- **Expect:** `pixel average of 3 images (boat.png, lighthouse.png, village.png) -> output\paga6\blend.png`, and
  one picture with the three scenes on top of each other.
- **Show in the editor:** `get_style_reference` in `image_gen_ov_finetuned.py` (the average) and the
  `self.img2img_pipe.generate(...)` call (prompt, image, strength, guidance scale). No training loop, no loss,
  nothing saved.
- **Point at:** this picture is all the folder contributes.

### Step 13. Strength, with one photo (slide 34)

Show `photo\robot.png`, then `robot_s0.3.png`, `robot_s0.6.png`, `robot_s0.9.png`, then `wc\lighthouse.png`.

- **Point at:** 0.3 is the robot, nearly unchanged. 0.6 is the robot, painted. 0.9 is a lighthouse. Strength is
  the distance from the start image; a higher value means less of the reference.

### Step 14. Predict, then run: "a red sports car" (slide 35)

Ask the class what strength 0.3, 0.6 and 0.9 will give. Then generate one live, 60 to 100 s:

```powershell
python $S $M "a red sports car" --training-dir "$O\wc" --strength 0.6 --num-steps 20 --output "$O\live_car.png"; ii "$O\live_car.png"
```

- **Expect:** `Loaded 3 training images`, `Using blended style reference from training set`, and a red car inside
  the blended scene. It is the same picture as `car_s0.6.png`.
- While it runs, show `car_s0.3.png` (the blend with a red smear) and `car_s0.9.png` (a photo-like car; the pink
  sky and the green hill remain).
- **Point at:** the folder gave colours and layout, not the watercolour style.

### Step 15. Guidance scale (slide 36)

Show `car_g2.png`, `car_text.png` (7.5, the default) and `car_g12.png`.

- **Point at:** the same starting noise in all three. At 2, a darker coupe in a street; at 7.5, a bright red
  sports car; at 12, nearly the same picture with stronger colour.
- Guidance 15 and above was not run.

### Step 16. Real fine-tuning: an adapter (slide 37)

```powershell
python CustomLLM/Custom_lab39_finetune_openvino.py --limit 15
```

- **Expect** (120 s, measured 2026-12-05): one ticket with the adapter off and on, then a table with all fields
  correct 0% / 40% / 87% on 15 tickets. The slide shows the full run on 75 tickets: 0% / 33% / 83%.
- **Point at:** the middle row is conditioning (the whole rulebook in the prompt); the last row is the trained
  adapter with the short prompt. The image case works the same way, and it was not run: the code on slide 37 is
  labelled "not run for this deck".
- `--limit 15` overwrites `output\lab39_finetune_*`. Run the lab without options afterwards (8.4 minutes) before
  you quote those files.

---

## After class

1. Stop the Streamlit and Gradio pages (Ctrl+C in their terminals).
2. Close the demo terminals. That undoes the `NO_PROXY` change and brings `OPENAI_API_KEY` back.
3. The session wrote `documents\`, `techcorp\` and four `vectorstore*` folders in the CustomLLM clone, and
   `output\paga6\` here. None of them is committed. Item 3 of *Before class* removes the first group.

---

## If something goes wrong

| Symptom | Fix |
| --- | --- |
| `401 - Access denied due to invalid subscription key` | An `OPENAI_API_KEY` set in the terminal or in Windows is used instead of the one in `.env`: `Remove-Item Env:OPENAI_API_KEY` in this terminal |
| `404 - The API deployment for this resource does not exist` | `OPENAI_CHAT_MODEL` or `OPENAI_EMBEDDING_MODEL` in `.env` is not the name of a deployment on your resource. On `main`: slide 8 |
| `403 Public access is disabled` | The terminal still uses the corporate proxy: `$env:NO_PROXY += ",.openai.azure.com"` |
| "Enter your OpenAI API key:" | No `.env` in the clone, or you removed `OPENAI_API_KEY` and `.env` has none. See *Set up once* |
| Answers come from the wrong company, or the evaluation shows source accuracy 0.00 | The folder holds the other sample set. Root of the clone: TechStart (written by `rag_educational.py`). `techcorp\`: TechCorp. Delete `documents` and the `vectorstore*` folders and run the right script first |
| The chatbot still answers from old documents | It loaded a saved index. Delete `vectorstore`, `vectorstore_faiss`, `vectorstore_streamlit` |
| An error about vector dimensions after changing the embedding model | Same fix: an index belongs to one embedding model |
| `paga6_demo_checks.py`: "No .txt files in documents" | Run `python rag_educational.py` once in that folder |
| `paga6_demo_checks.py`: `ModuleNotFoundError: langchain_openai` | You are in this repository's `.venv`. The first five commands need the CustomLLM environment (terminal A) |
| Gradio chat shows "Error" | You are on `main` before the merge: slide 8, row 4 |
| The Gradio or Streamlit page does not open behind the proxy | Add `localhost,127.0.0.1` to `NO_PROXY` in that terminal; for Streamlit, open the printed address by hand |
| Streamlit: port already in use | `streamlit run rag_streamlit.py --server.port 8502` |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | `Set-ExecutionPolicy -Scope Process Bypass` |
| Image script: `ModuleNotFoundError: No module named 'openvino.runtime'` | You are on `main` of the samples before the merge. Change that line to `import openvino as ov` (slide 33) |
| Image script: the model folder is not found | Run it from the root of this repository; the model is `stable-diffusion-v1-5-int8-ov` of Lab 09 |
| A picture takes several minutes | Other programs are using the CPU. Close the browser tabs with the Streamlit and Gradio pages and stop any other lab |

---

## What was not verified

- **api.openai.com.** Everything ran against a Foundry resource. The default model names of the scripts
  (`gpt-3.5-turbo`, `text-embedding-3-small`) were not tried against OpenAI's own service.
- **Gemini and Ollama** in `rag_chatbot_advanced.py`.
- **The browser pages by hand.** Both were driven by an automated browser without a window. The upload box of the
  Streamlit page and the *How It Works* and *Experiments* tabs of the Gradio page were not used. One of two
  automated attempts on the Streamlit page timed out in the test script; the cause was not determined, and the
  second attempt showed both answers.
- **`python -m venv venv` with the Python that is first on your PATH.** The test used Python 3.14 by its full path.
- **Lab 35, Lab 39 and the full Lab 40 table** were not run again on 2026-12-06; their numbers are from
  2026-12-05. The two single-model Lab 40 rows in step 4 were run on 2026-12-06.
- **`--variations`, `--interpolate` and guidance 15 and above** of the image script.
- **Timings** are single runs. The image timings changed by a factor of about 1.5 between an idle and a busy
  laptop.
