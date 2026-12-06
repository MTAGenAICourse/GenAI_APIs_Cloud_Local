# PAGA-6: speaker notes (Customizing LLMs: RAG step by step, and fine-tuning with images)

Notes for presenting [PAGA-6-Custom.pptx](PAGA-6-Custom.pptx) (41 slides) with the examples in
<https://github.com/MTAGenAICourse/CustomLLM> and <https://github.com/MTAGenAICourse/OPENVINO-GENAI-SAMPLES>.
Each slide below lists the concepts to stress, what to say, what to run, a question for the class, and the
bridge to the next slide.

How this file relates to the others:

- **This file:** what to *say* and which *concept* each slide carries.
- **[README_PAGA6_Reproduce_Demo.md](README_PAGA6_Reproduce_Demo.md):** what to *run*, the expected output,
  timings, and fixes when something breaks. Keep it open in a second window during the demos. In these notes it
  is called the run sheet, and **Show:** points to its steps ("run sheet, step N"). `$R` in a command is the
  path of the course repository, as the run sheet sets it.
- **[PAGA-6_Lecture.html](PAGA-6_Lecture.html):** the key points of every slide with the slide pictures, for
  students.
- **The notes inside the .pptx:** the same content as continuous prose, for the presenter view.

Which code these notes describe. Slides 7 and 8 describe the `main` branch of `MTAGenAICourse/CustomLLM`. On
6 December 2026 a pull request with the four changes of slide 8 is open there (branch
`fix/run-on-current-packages`, pull request #1). Demo from that branch. The one-line import fix for the image
script (slides 33 and 38) is on branch `fix/openvino-2026-imports` of `MTAGenAICourse/OPENVINO-GENAI-SAMPLES`
(pull request #1, also open on 6 December 2026). Until the pull requests are merged, students on `main` make the
changes by hand, as the slides show.

---

## The five threads

Every slide adds to one of these five ideas. Name the thread out loud when a slide illustrates it, and come back
to all five on slide 40 (Key takeaways). At the end, students should be able to explain each one in a sentence.

| # | Thread | One sentence to repeat | Where it shows up |
| --- | --- | --- | --- |
| T1 | **The model does not change, its context does** | RAG gives a model knowledge at question time; the files change, the model does not. | Slides 3, 4, 21, 29, 31 |
| T2 | **Every step is a choice you can measure** | Loader, chunk size, embedder, k, prompt: change one, measure, keep what helps. | Slides 5, 12–14, 20, 27 |
| T3 | **Look at what was retrieved** | Before you judge an answer, read the chunks it was written from. | Slides 19, 22, 24, 26 |
| T4 | **Know what a number measures** | A score means something only once you know the metric, its direction and its scale. | Slides 13, 16, 17, 20, 26 |
| T5 | **Steering is not learning** | A reference image, like a retrieved passage, steers one output; only fine-tuning changes the weights. | Slides 30–37 |

The six takeaways on slide 40 are these threads again: takeaway 1 is T1, 2 is T2, 3 is T3, 4 is T4, and
takeaways 5 and 6 are the two halves of T5.

---

## Suggested timing (about 3 hours with a break)

These times are a suggestion. Adjust them to your slot. The demo steps are the steps of the run sheet.

| Block | Slides | Demo steps | Minutes |
| --- | --- | --- | --- |
| Opening, why RAG, setup | 1–8 | step 1 | 20 |
| The pipeline, step by step | 9–21 | steps 2–5 | 50 |
| The chatbot, providers, web pages | 22–24 | steps 6–9 | 20 |
| *Break* | | | 10 |
| Evaluation | 25–27 | steps 10–11 | 20 |
| Project and FAQ | 28–29 | — | 10 |
| Fine-tuning concepts and the script | 30–33 | step 12 | 15 |
| Strength, guidance, LoRA | 34–37 | steps 13–16 | 20 |
| Exercises, homework, takeaways | 38–41 | — | 15 |

If you are short of time, cut steps 7 and 9 and slide 14. Never cut slides 26 and 35: they carry the two main
results of the session.

---

## Slide 1: Title: How to customize LLMs: (1) RAG (2) Fine-Tuning

**Concepts:** one question for the whole session: a general model knows nothing about your documents and nothing
about your style, so how do you customize it? Two answers: retrieval-augmented generation (RAG) and fine-tuning.

**Say:**

- "A general model knows nothing about your documents and nothing about your style. Today is about how to
  change that."
- Part one is RAG: we build a chatbot over our own documents with the LangChain library and FAISS, one step at
  a time, and then we measure it.
- Part two is fine-tuning, with image generation as the example: what it means to give a model examples, and
  the difference between steering a model with a reference image and changing its weights.
- Every output, number and picture on the slides comes from running the course examples, with gpt-5.4 and
  text-embedding-3-large on Microsoft Foundry and Stable Diffusion 1.5 on a laptop CPU.

**Before you speak** (run sheet, "Before class"): the demo terminal is on branch `fix/run-on-current-packages` of
CustomLLM, the setup check has run, and the terminal has no stray `OPENAI_API_KEY` variable (see slide 7).

**Bridge:** "Here is the path through the session, and where the code is."

---

## Slide 2: Session map and code samples

**Concepts:** five parts (why RAG, the pipeline, the chatbot, evaluation, fine-tuning) and three places where
the code lives. Introduce the five threads here in one breath.

**Say:**

- First, what RAG is and the problem it solves. Second, the pipeline one step at a time: load, chunk, embed,
  store, retrieve, generate. For each step you see the LangChain code and the real output.
- Third, the finished chatbot: in the terminal, with four model providers, and in two web pages. Fourth,
  evaluation: test cases, two metrics, and a careful look at what those metrics really measure. Fifth,
  fine-tuning, with images.
- The RAG examples are six Python scripts in `MTAGenAICourse/CustomLLM`. The image examples are in
  `OPENVINO-GENAI-SAMPLES`.
- The third card is for after class: Labs 31–40 in the main course repository take both topics further, with
  hybrid search (keyword search and vector search combined), a reranker (a second model that reorders the
  retrieved chunks), an LLM judge and LoRA training on the CPU. These terms come back on slides 27 and 37.
- "Keep five sentences in mind all session: the model does not change, its context does. Every step is a choice
  you can measure. Look at what was retrieved. Know what a number measures. Steering is not learning."

**Ask:** "Who has the CustomLLM repository cloned already?" Ask the others to open the link and clone it now.

**Bridge:** "Three letters, three actions. What do they stand for?"

---

## Slide 3: What is RAG? (T1)

**Concepts:** **T1.** RAG means Retrieval-Augmented Generation: search first, then let the model answer from
what the search found. The model does not change; its knowledge comes from files you can read, update and
delete.

**Say:**

- Retrieval: when a question arrives, we search our own documents for the passages that are closest in meaning
  to it.
- Augmented: we put those passages into the prompt, next to the question.
- Generation: the model writes the answer from that text, and can say which document it used.
- Key sentence: "The model does not change. Its knowledge does."
- The five learning objectives of part one, on the right: explain what RAG is and why it is needed, implement
  the complete pipeline, evaluate a RAG system with metrics, compare configuration options such as the chunk
  size, and deploy an application that people can use.
- "Keep the last objective in mind: the homework is your own RAG application."

**Ask:** "Which of the three letters changes the model?" *None. The knowledge is in the files.*

**Bridge:** "Why is this needed at all? Because every general model has three gaps."

---

## Slide 4: Why a model needs your documents (T1)

**Concepts:** three gaps of every general model (knowledge cutoff, no private data, confident guesses) and three
ways to close them (all documents in every prompt, RAG, fine-tuning). **T1:** with RAG, a changed fact means a
changed file, not a changed model.

**Say:**

- Knowledge cutoff: a model was trained up to a date and knows nothing after it.
- No private data: your company handbook, your course material and your project notes were never in the
  training data.
- Confident guesses: when the model does not know, it often answers anyway, fluently and wrongly.
- Read the table by columns. Pasting all documents into every prompt works while they are small; you pay for
  every token on every question, and models attend less well to very long prompts.
- RAG: only the relevant passages go into the prompt, so the cost per question stays small, and when a fact
  changes you update a file and re-index it.
- Fine-tuning: train the model on your data. "Fine-tuning is the right tool for behaviour, style and format. It
  is a poor tool for facts, because every change of a fact means another training run."
- So this session uses RAG for knowledge (part 1) and comes back to fine-tuning for style and behaviour (part 2).

**Ask:** "The student handbook changes every semester. Which column do you choose, and what do you do when a
rule changes?" *RAG: update the file and re-index it.*

**Bridge:** "Here is the whole system on one slide."

---

## Slide 5: The RAG pipeline (T2)

**Concepts:** eight steps in two rows. The top row runs once, to build the index; the bottom row runs for every
question. **T2:** each circle is a choice. Two different models are involved.

**Say:**

- Top row, when the documents change. Load: read the files into text. Chunk: cut the text into pieces of a few
  hundred characters (a piece is called a chunk). Embed: turn every chunk into a vector, a list of numbers that
  captures its meaning. Store: keep the vectors in an index, here FAISS, saved to disk.
- Bottom row, for every question. Embed the question with the same embedding model. Retrieve: find the k stored
  vectors closest to it (k is the number of chunks we ask for). Build the prompt: the retrieved chunks, the
  conversation so far, and the question. Generate: the chat model writes the answer.
- Under each step is the LangChain class that does it in the course examples: `TextLoader` and `PyPDFLoader`,
  `RecursiveCharacterTextSplitter`, `OpenAIEmbeddings`, `FAISS`, `ChatOpenAI`.
- "The rest of part one follows these eight circles from left to right."

**Ask:** "How many models are on this slide?" *Two: an embedding model for the search, and a chat model for the
answer.*

**Bridge:** "The repository holds this pipeline six times, each for a purpose."

---

## Slide 6: The samples in the CustomLLM repository

**Concepts:** one pipeline, six scripts: learn it, use it, switch the model, show it, test it. One practical
trap: the scripts write different sample documents.

**Say:**

- `rag_educational.py` is the teaching version: it prints every stage, pauses between steps, and shows chunks
  and scores. Start with it.
- `rag_chatbot.py` is the main implementation: a chatbot in the terminal with memory and sources.
- `rag_chatbot_advanced.py` runs the same pipeline with four providers: OpenAI, Azure OpenAI, Google Gemini and
  a local Ollama server.
- `rag_streamlit.py` and `rag_web_interface.py` put a browser page in front of it, with Streamlit and with
  Gradio.
- `rag_evaluation.py` is a module, not a program: you import it and run the test cases in `test_cases.json`.
- The amber box: each script writes its own small sample documents when `./documents` is empty, and they are
  not the same documents. `test_cases.json` expects the ones that `rag_educational.py` writes.
- "Run `rag_educational.py` first, in an empty folder."

**Ask:** "Which script do you run first, and why?" *`rag_educational.py`, because the test cases expect its
sample documents.*

**Bridge:** "Let us install it. This takes about five minutes."

---

## Slide 7: Set up the development environment

**Concepts:** clone, virtual environment, install, key in `.env`. The same code talks to api.openai.com or to a
Microsoft Foundry resource; `OPENAI_BASE_URL` decides which. The slide shows the `main` branch.

**Say:**

- Do this now: clone the repository, create a virtual environment, activate it, and
  `pip install -r requirements.txt`.
- The key goes into a file named `.env` in the project folder; the scripts read it with `load_dotenv()`. Never
  commit `.env`. Add it to `.gitignore` before the first commit: a key pushed to GitHub must be replaced.
- With a key from api.openai.com, the line `OPENAI_API_KEY=<your key>` is enough. With Microsoft Foundry, which
  is what the course uses, add `OPENAI_BASE_URL` with the address of your resource followed by `openai/v1/`.
- What the slide says about `main`: Streamlit is not in `requirements.txt`, so `pip install streamlit` is a
  separate line, and the README names a `.env.example` file that is not in the repository, so you create `.env`
  yourself.
- What is different on branch `fix/run-on-current-packages` (pull request #1, open on 6 December 2026):
  Streamlit is in `requirements.txt`, `.env.example` exists, and the model names are read from `.env`
  (`OPENAI_CHAT_MODEL`, `OPENAI_EMBEDDING_MODEL`; the defaults are the old names). "I demo from that branch.
  Until it is merged, on `main` you make the four changes of the next slide by hand."
- Checked on 5 December 2026 with Python 3.14, langchain 1.5.2, langchain-openai 1.8.7, faiss-cpu 1.16.1 and
  gradio 6.33: the installation is clean and all six scripts import. On `main` they do not yet run to the end
  as written; the next slide shows why.
- Behind a corporate proxy, add `.openai.azure.com` to `NO_PROXY`, and `localhost` for the Gradio page.

**Watch out:** if the terminal already has an `OPENAI_API_KEY` environment variable, it wins over the one in
`.env`, because `load_dotenv()` does not override. With a Foundry address in `OPENAI_BASE_URL`, every call then
fails with `401 Access denied due to invalid subscription key`. Fix for the demo terminal:
`Remove-Item Env:OPENAI_API_KEY` (PowerShell, this terminal only).

**Show:** run sheet, "Before class" (the settings check of terminal A).

**Bridge:** "It installs and it imports. Now see what happens when a script calls a model."

---

## Slide 8: The 2025 examples on today's packages

**Concepts:** importing is not running. On `main`, all six scripts import, five stop at the first model call,
and four small changes make them run.

**Say:**

- The examples were written in December 2025. Run unchanged on today's packages, they import without errors.
  Then every script that calls a model stops with the 404 at the top of the slide: "The API deployment for this
  resource does not exist."
- The reason: the code asks for `gpt-3.5-turbo` and for `text-embedding-3-small` by name, and neither is deployed
  on the course's Foundry resource.
- Change 1: replace the chat model name (`MODEL_NAME` / `model_name`, in five scripts) with the name of your own
  chat deployment. Here that is gpt-5.4.
- Change 2: replace the embedding model name (in `rag_chatbot.py`, `rag_educational.py` and
  `rag_web_interface.py`) with your embeddings deployment. Here that is text-embedding-3-large. The scripts that
  create `OpenAIEmbeddings` without a name use text-embedding-ada-002, which is deployed, so they need no change.
- Change 3: `pip install streamlit`, once, in the virtual environment.
- Change 4, only for the Gradio page: Gradio 6 wants the chat history as messages with a role and a content, so
  the three lines at the bottom replace one line in `ask_question()` of `rag_web_interface.py`. Without that
  edit the page starts, but the chat shows the word "Error".
- The four changes are on branch `fix/run-on-current-packages` (pull request #1, open on 6 December 2026). On
  that branch the two model names come from `.env` (`OPENAI_CHAT_MODEL`, `OPENAI_EMBEDDING_MODEL`), Streamlit is
  in `requirements.txt`, the Gradio chat-history edit is in the file, and `.env.example` exists. "I demo from
  that branch. Until it is merged, students on `main` make the four changes by hand as this slide shows."
- What was tested: the fixes were tested on that branch by running the edited files directly: the educational
  demo, the terminal chatbot, the evaluation, the OpenAI and Azure providers, the Streamlit page and the Gradio
  page.
- What is still not tested: api.openai.com (where the old model names may still exist), the Gradio 4/5 code
  path, Gemini and Ollama.

**Show:** run sheet, step 1 (the 404).

**Ask:** "The scripts import without errors. Why is that not proof that they run?" *The model names are checked
only at the first model call: five scripts stop there.*

**Bridge:** "With the setup done, we follow the pipeline one step at a time."

---

## Slide 9: RAG, one step at a time

Section slide for the step-by-step part: load, chunk, embed, answer.

**Say:**

- "Start `rag_educational.py` and keep it open next to the slides." It stops after each step and waits for
  Enter, so the class can read the output together.
- For each step, the slide shows the LangChain code on one side and the output of the run on the other.
- After the pipeline has run, the script takes questions and three commands: `retrieval` shows the chunks and
  scores for a query, `stats` shows the counters, and `quit` ends the session.
- The script has no `experiment` command. The chunk-size comparison of slide 13 is a method of its class; run it
  with one line:
  `python -c "from rag_educational import RAGEducational; RAGEducational().experiment_chunk_sizes()"`

**Show:** run sheet, step 2 (`python rag_educational.py`, the pipeline with pauses). Leave it at the first pause.

**Bridge:** "Step one: read the files."

---

## Slide 10: Document loading

**Concepts:** a loader reads a file and returns `Document` objects: the text (`page_content`) plus metadata such
as the source file. The metadata travels with every chunk to the end of the pipeline.

**Say:**

- The code reads every `.txt` file with `TextLoader` and every `.pdf` file with `PyPDFLoader`, which returns one
  `Document` per page.
- "The metadata is how the chatbot can tell you which file an answer came from."
- The real output on the right: three text files, no PDF: `company_info.txt` 694 characters, `hr_policy.txt` 804,
  `product_docs.txt` 1,038.
- These are tiny documents. That makes every later step easy to follow, and it limits what the numbers can tell
  us, as the evaluation will show.
- The table is the trap from slide 6. `rag_educational.py` writes `company_info.txt`, `hr_policy.txt` and
  `product_docs.txt` about TechStart Inc., the set that `test_cases.json` uses. `rag_chatbot.py` writes
  `company_policy.txt`, `employee_benefits.txt` and `product_catalog.txt` about TechCorp Solutions, with other
  rules and prices.
- Example of the difference: the paid time off (PTO) rules. In the TechStart set the expected answer is 20 days
  for 3–5 years of service; the TechCorp set has 15 days in years 1–3 and 20 from year 4.
- Each script writes its samples only when the documents folder is empty. For your own project, put your files
  in `./documents` and delete the vector store folder, so the index is rebuilt.

**Show:** run sheet, step 2 (the STEP 1 output of `rag_educational.py`).

**Ask:** "How does the chatbot know which file an answer came from?" *The source path is in the metadata of
every chunk.*

**Bridge:** "We have text. Why not embed each file as a whole?"

---

## Slide 11: Text chunking: why, and how

**Concepts:** chunking cuts every document into pieces small enough to match one question well. Four reasons,
one splitter, two parameters (`chunk_size`, `chunk_overlap`) and an ordered list of separators.

**Say:**

- Four reasons not to embed whole documents. Model limits: an embedding model reads a fixed number of tokens,
  and longer text is cut off without an error. Precise retrieval: a short chunk about one topic gets a vector
  that matches a question about that topic; a long text about five topics gets a vector that is an average of
  them. Cost and speed: only the retrieved chunks go into the prompt. Focused answers: less unrelated text in
  the prompt means fewer wrong details in the answer.
- `RecursiveCharacterTextSplitter` is LangChain's general-purpose splitter.
- `chunk_size` is measured in characters, not tokens; 500 characters is roughly 100 to 125 tokens of English.
- `chunk_overlap` repeats the last 100 characters of a chunk at the start of the next one.
- The separators are tried in order: paragraph break, line break, sentence end, space. "A chunk ends at the
  largest natural boundary that still fits in `chunk_size`."
- The output: 3 documents in, 7 chunks out, each with its source file and its length (435, 255 and 383
  characters for the first three).

**Show:** run sheet, step 2 (the STEP 2 output).

**Ask:** "`chunk_size=500`: 500 what?" *Characters, not tokens.*

**Bridge:** "Two questions remain: where to cut, and how big."

---

## Slide 12: Chunking strategies and chunk size (T2)

**Concepts:** **T2.** How to cut and how big both decide what retrieval can find. Four strategies; the
small-versus-large trade-off; overlap and its price.

**Say:**

- Fixed size: every N characters or tokens. Simple, and it cuts sentences in half.
- Recursive, the one this repository uses: at paragraph, line, sentence, then word boundaries, up to N
  characters.
- By structure: at headings, sections, question-and-answer pairs. It gives one topic per chunk, and it needs
  documents that have structure.
- Hierarchical: search over small chunks for precision, then give the model the larger parent section that the
  small chunk belongs to.
- Small chunks: one topic per vector, so matches are precise. The risk is that the sentence which completes the
  answer is in the next chunk.
- Large chunks: more context per chunk. The vector averages several topics, so matches are less precise, and
  each question costs more tokens.
- Overlap is the usual remedy for sentences cut at a boundary. The price: more chunks and more embedding calls.

**Ask:** "The sentence that completes the answer sits in the next chunk. Which two remedies are on this slide?"
*Overlap, and the hierarchical strategy.*

**Bridge:** "That is the theory. Here is the measurement on our three files."

---

## Slide 13: Experiment: chunk size 200, 500, 1000 (T2, T4)

**Concepts:** **T2:** change one setting, measure, compare. **T4:** two metrics defined on the slide.
Precision@3 is the share of the three retrieved chunks that come from an expected file. Complete context means
the retrieved text holds every fact of the expected answer.

**Say:**

- The first columns come from the one-line call of slide 9. It splits the documents at 200, 500 and 1,000
  characters with an overlap of one fifth (40, 100, 200) and prints 19, 7 and 4 chunks with an average length of
  132, 360 and 668 characters.
- "The script counts chunks. It does not measure retrieval."
- The last three columns come from `python $R\paga6_demo_checks.py chunks`, a helper script in the course
  repository. It runs the five questions of `test_cases.json` against a FAISS index at each size, with the same
  splitter call, and keeps the three closest chunks.
- Precision@3 falls from 0.87 to 0.73 to 0.53 as the chunks grow.
- Complete context is 5 of 5 at every size.
- Text per question: 480, 1,135 and 1,809 characters. That is 3.8 times more text in the prompt for the same
  five answers.
- "On this corpus small chunks are cheaper and equally complete. Read the direction, not the numbers." Three
  files of under a thousand characters each and five questions are not a basis for a rule.

**Show:** run sheet, step 3: the one-line call, then `python $R\paga6_demo_checks.py chunks`.

**Ask:** "At size 1,000, how many chunks are in the index and how many do we retrieve?" *Four and three. With
numbers that small, precision@3 says little.*

**Bridge:** "Students always ask for a number. Here are first guesses, and how to check them."

---

## Slide 14: Starting points by document type (T2)

**Concepts:** **T2.** The table is a first guess to test on your own questions, not a rule. Sizes are in
characters.

**Say:**

- Technical documentation: 600–800 with an overlap of 100–150, so that a complete procedure or explanation
  fits and the steps of a sequence stay together.
- Legal documents: 400–600 with 50–100: one complete clause or paragraph per chunk.
- Research papers: 800–1,200 with 200–300, because an argument runs over several sentences.
- FAQ or knowledge base: 200–400 with 50: one question-and-answer pair per chunk.
- "The previous slide is the real lesson: the right size depends on your documents and on your questions, so
  measure."
- Write 10–20 questions with known answers before you tune anything, try two or three sizes, and keep the one
  that retrieves the evidence at the lowest cost.
- If your documents have headings, split at the headings first, then by size. Lab 32 in the course repository
  runs that comparison on twelve documents.

**Ask:** "Before you choose a row of this table, what do you write first?" *The questions with known answers.*

**Bridge:** "We have chunks. Now each chunk becomes a list of numbers."

---

## Slide 15: Embeddings: from text to numbers

**Concepts:** an embedding is a list of numbers (a vector) that stands for the meaning of a text. Similar
meaning gives a similar direction. One model must embed both the chunks and the questions.

**Say:**

- text-embedding-3-large returns 3,072 numbers for any input, whether it is two words or a full chunk. The older
  text-embedding-ada-002 returns 1,536.
- The key property: texts with a similar meaning get vectors that point in nearly the same direction, even when
  they share no word. The next slide shows that with real numbers.
- How the models learn this: they are trained on very many pairs of texts that belong together, such as a
  question and its answer. Training pulls the vectors of such pairs close and pushes unrelated texts apart.
- The code on the right: embed "What is remote work?", print the length (3072) and the first five values.
- "One vector alone means nothing. Only the comparison of two vectors from the same model carries meaning, and
  that comparison is the search."
- One fact for slide 17: OpenAI embeddings have length 1, so the dot product of two of them is their cosine
  similarity.

**Show:** run sheet, step 2 (the embedding step of the pipeline), then step 4:
`python $R\paga6_demo_checks.py embed`.

**Ask:** "Can a question embedded with text-embedding-3-large search an index built with ada-002?" *No. A
question must be embedded by the model that embedded the chunks.*

**Bridge:** "Now a worked example of 'similar meaning, similar direction', with real numbers."

---

## Slide 16: Walk-through: "automobile accident" (T4)

**Concepts:** keyword search needs the same words; embedding search needs the same meaning. **T4:** a score
belongs to one model. Cosine similarity here: 1 means the same direction, 0 means unrelated.

**Say:**

- The query is "automobile accident". A keyword search finds only documents that contain those two words. It
  misses "car crash" and "vehicle collision", which mean the same thing.
- The bars show cosine similarity with text-embedding-3-large: car crash 0.70, vehicle collision 0.68, the driver
  hit a tree 0.48 (it describes an accident without naming one), auto insurance claim form 0.44 (related, but a
  different thing), recipe for chocolate cookies 0.06.
- "The order is exactly what a person would say."
- The right-hand column is the same five texts with ada-002: 0.93, 0.94, 0.86, 0.85 and 0.69 from top to bottom.
  The order is nearly the same, but the scale is completely different: the cookie recipe scores 0.69.
- "A score has no meaning across models. Never carry a similarity threshold from one embedding model to
  another." A rule such as "ignore chunks below 0.5" must be measured again when the model changes.
- The four steps at the bottom left are the whole retrieval algorithm: embed the query, compare it with every
  stored vector, sort by similarity, return the top k chunks.
- Students ask why text-embedding-3-large "looks better". Its wider spread is not higher accuracy. Retrieval
  uses only the order of the scores, and the order is nearly the same for both models.
- The measurement behind that: on the Lab 40 test set (118 chunks, 27 questions, top 3) both models have hit@3
  0.89 and recall 0.93; MRR is 0.88 for text-embedding-3-large and 0.90 for text-embedding-ada-002 (recall: the
  share of the evidence chunks that were retrieved; MRR, mean reciprocal rank: 1 divided by the position of the
  first evidence chunk, averaged over the questions). "On that
  test the two retrieve equally well. What differs is the scale of the scores, which matters only if you set a
  threshold."
- The live run prints three decimals: 0.685 for the cookie recipe with ada-002, where the slide shows 0.69, and
  0.696 and 0.683 for the first two bars, where the slide shows 0.70 and 0.68.

**Show:** run sheet, step 4: `python $R\paga6_demo_checks.py similarity`.

**Ask:** before you reveal the bars: "Put the five texts in order of closeness to 'automobile accident'." Then
compare the class order with the bars.

**Bridge:** "We said cosine similarity. The script prints something else, and it confuses everyone."

---

## Slide 17: Similarity metrics and the FAISS score (T4)

**Concepts:** **T4.** Three ways to compare two vectors: cosine similarity, inner product (dot product) and
Euclidean (L2) distance. On vectors of length 1 they rank the same way. The score that FAISS prints is a
distance, not a similarity.

**Say:**

- Cosine similarity is the angle between the vectors: 1 for the same direction, 0 for unrelated. The inner
  product multiplies and sums. The L2 distance is the straight-line distance between the two points; here
  smaller means more similar.
- OpenAI embeddings have length 1, so the dot product equals the cosine, and the squared L2 distance equals
  2 minus 2 times the cosine.
- `rag_educational.py` prints "Similarity Score: 1.1023 (lower = more similar)". That number comes from FAISS,
  and it is a squared L2 distance. Zero would be an identical text; 2 would be unrelated.
- The check in the table, for the query "remote work": the three retrieved chunks have FAISS scores 1.1023,
  1.4838 and 1.5539, and cosines 0.449, 0.259 and 0.224 computed separately from the same vectors.
  2 − 2 × 0.449 ≈ 1.10.
- "Before you read a score, find out which metric the store reports and which direction is better."

**Show:** run sheet, step 5: `python $R\paga6_demo_checks.py faiss-score`.

**Ask:** "The script prints 1.1023 for the first result and 1.5539 for the third. Which is the better match?"
*The first: lower is closer.*

**Bridge:** "The vectors need a home between runs."

---

## Slide 18: The vector store: FAISS

**Concepts:** FAISS is a library for similarity search; LangChain wraps it as a vector store. Embed every chunk
once, keep the vectors on disk, load them at the next start.

**Say:**

- `FAISS.from_documents` does two things in one call: it sends every chunk to the embedding model and it builds
  the index.
- `save_local` writes two files: `index.faiss` with the vectors, and `index.pkl` with the texts and metadata.
  At the next start `load_local` reads them back, and no embedding call is needed.
- Built once, then loaded: the chatbot loads the index if the folder exists. After you add documents, or change
  the chunk size or the embedding model, delete the folder or pass `force_rebuild`.
- Small: the test index has four chunks of 3,072 numbers at four bytes each, an index file of 49 KB.
- Exact search: a flat index compares the question with every stored vector, which is fine up to many thousands
  of chunks.
- Security: `index.pkl` is a pickle file, and loading a pickle can run code. That is why LangChain makes you
  write `allow_dangerous_deserialization=True`. "Load only an index that you built yourself."
- The last line of the code creates the retriever that the chatbot uses: similarity search, the four closest
  chunks (`k` is 4).
- "New embedding model, new index. Vectors of two models cannot be compared."

**Show:** run sheet, step 2 (the vector store step of the pipeline).

**Ask:** "You added two documents and the chatbot does not find them. Why?" *It loaded the existing index.
Delete the folder so it is rebuilt.*

**Bridge:** "The index is ready. Before any model answers, look at what the search returns."

---

## Slide 19: Retrieval by similarity search (T3)

**Concepts:** **T3, the most useful habit in RAG work:** look at what was retrieved before you look at the
answer. The retriever always returns k chunks; there is no score threshold.

**Say:**

- In `rag_educational.py`, type `retrieval`, then a query. The code is three lines:
  `similarity_search_with_score` returns the k closest chunks and their scores.
- For the query "remote work": result 1 (score 1.1023) is the chunk of `hr_policy.txt` that starts with the
  working hours; the remote-work rule is in the same 500-character chunk, a few lines down. Result 2 (1.4838) is
  the paid time off chunk. Result 3 (1.5539) is the company overview.
- Always k chunks: ask for the stock ticker symbol, which is in no document, and you still get three chunks. "It
  is the prompt's job to tell the model what to do when the context does not help."
- Compare k with the size of the index: `rag_chatbot.py` makes five chunks from its sample documents and
  retrieves four, so four fifths of the knowledge base reaches every prompt. "That is not retrieval any more.
  With real documents it will be."
- Right, but not clean: the relevant rule sits inside a chunk that starts with another topic. Smaller chunks
  would have separated them.

**Show:** run sheet, step 2: the STEP 4 output, then the `retrieval` command with "remote work" and with the
stock ticker question.

**Ask:** "What will the retriever return for 'What is the company stock ticker symbol?'" *Three chunks, as for
any question.*

**Bridge:** "The embedding model decided that ranking. It is a choice too."

---

## Slide 20: Which embedding model? Measure it (T2, T4)

**Concepts:** **T2:** the embedder is one more choice to measure. **T4:** hit@3 is the share of questions for
which at least one evidence chunk is among the three retrieved, and with 27 questions one question is worth
about 4 points.

**Say:**

- The table is from Lab 40 in the main course repository (`CustomLLM/Custom_lab40_embedders.py`). It swaps the
  embedder and changes nothing else: 118 chunks, 27 questions, vector search, the three closest chunks.
- all-MiniLM-L6-v2 (sentence-transformers, on the laptop, 384 numbers per vector): hit@3 0.74, 6 ms per query.
- BAAI/bge-small-en-v1.5 (sentence-transformers, on the laptop, 384): 0.85, 10 ms.
- bge-base-en-v1.5 int8 (OpenVINO GenAI, on the laptop, 768): 0.81, 9 ms.
- text-embedding-3-large (embeddings API, in the cloud, 3,072): 0.89, 319 ms. With `dimensions=256` it keeps
  0.89, at 280 ms.
- Lesson one: the local models answer in 6 to 10 ms per query and send nothing out. The cloud model is the most
  accurate here and takes about 300 ms, mostly network.
- Lesson two: "27 questions means one question is worth about four points, so 0.85 and 0.81 are one question
  apart."
- What decides the quality, in the three boxes. Domain: a general model can miss the vocabulary of your field,
  so test on your own questions. Token limit: 256, 512 or about 8,000 tokens, and longer text is cut off
  without an error. Where the text goes: a cloud API receives every chunk and every question; a local model
  sends nothing.
- Whenever you change the embedder, rebuild the index.

**Show:** run sheet, step 11 (Lab 40 in the course repository).

**Ask:** "bge-small scores 0.85 and bge-base 0.81. How many questions apart are they?" *One.*

**Bridge:** "Search is done. The last step hands the chunks to the chat model."

---

## Slide 21: Generation: the prompt and the chain (T1)

**Concepts:** **T1:** the model's knowledge is whatever the prompt holds: the retrieved chunks and the
conversation. Also on this slide: LangChain's pipe syntax, and the fact that retrieval sees only the new
question.

**Say:**

- This is the prompt of `rag_chatbot.py`, shortened. The system message tells the model to answer from the
  context, and gives it an exact sentence to say when the answer is not there: "I don't have enough information
  in the provided documents to answer this question."
- `{context}` receives the k retrieved chunks, each under a `[Source: file]` line.
- `{chat_history}` receives the last 6 messages as plain text. "That is the chatbot's whole memory."
- `prompt | self.llm | StrOutputParser()` is LangChain's pipe: each part's output is the next part's input. The
  parser returns the answer as a string.
- The teal box is worth a minute of discussion. Retrieval uses only the new question. The history reaches the
  model, not the search. A follow-up such as "Who has to approve it?" is searched exactly as it was typed, with
  no mention of remote work.
- In this demo it still works, because four of the five chunks are retrieved for every question. With a real
  index it would retrieve the wrong chunks.
- The usual fix: let the model rewrite the follow-up into a complete question before searching. That is a good
  exercise.

**Show:** run sheet, step 2 (the generation step: ask one question in `rag_educational.py`).

**Ask:** "The follow-up 'Who has to approve it?' goes to the search as typed. What does the search not know?"
*What "it" refers to.*

**Bridge:** "Those are the eight steps. Here is the finished chatbot in a real session."

---

## Slide 22: The chatbot in the terminal (T3)

**Concepts:** **T3:** the `sources` command shows the chunks behind the last answer. The session shows grounded
answers, a careful follow-up, and the way out for a question that has no answer.

**Say:**

- This session is `rag_chatbot.py` on its own sample documents, the TechCorp Solutions set, with answers from
  gpt-5.4, shortened. The script writes that set only when `./documents` is empty.
- "What is the remote work policy?" returns a list from `company_policy.txt`: eligible after the 90-day
  probation, core hours 9:00–3:00, 25 Mbps internet, VPN.
- "Who has to approve it?" is the follow-up. The model answers from the history and the context, and it is
  careful: the policy "does not explicitly say who approves the arrangement". "That is the behaviour we want: no
  invented approver."
- `sources` lists four chunks, from all three files, because k is 4 and the index has five chunks.
- The PTO question shows the model reasoning over the text: 15 days in years 1–3, 20 in years 4–7, so after
  three years means year four and 20 days. This is the TechCorp set; the TechStart set has a different rule.
- The stock ticker question has no answer in the documents, and the model says the exact sentence from the
  prompt.
- The other commands are `reset`, which clears the memory, and `quit`.
- Measured: 20 s for the index and five questions, 1.5–3.4 s per question. The wording changes between runs,
  because the temperature, the setting that controls the randomness, is 0.7.

**Show:** run sheet, step 6 (`python rag_chatbot.py` on its own sample documents).

**Ask:** "`sources` lists four chunks from all three files. Does that show good retrieval?" *No. With five
chunks and k = 4, nearly everything is retrieved every time.*

**Bridge:** "Same pipeline, another provider: one argument."

---

## Slide 23: Four providers, one pipeline

**Concepts:** `rag_chatbot_advanced.py` keeps the pipeline and lets you choose where the chat model and the
embeddings run. The last column of the table says what was actually run.

**Say:**

- OpenAI: run, through the Foundry endpoint, with the chat model changed to gpt-5.4. The embeddings are created
  without a model name, which means text-embedding-ada-002. Answers in 1.7–3.4 s.
- Azure OpenAI: run. The chat model takes its deployment name from `AZURE_DEPLOYMENT_NAME`; it needs
  `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT`. Answers in 2.2–3.8 s.
- The amber box: on the Azure path the embeddings are still created with the plain OpenAI class, so
  `OPENAI_API_KEY` must be set as well, or the script stops with "Missing credentials".
- Google Gemini and Ollama were not run for this deck: there was no Google key and no Ollama server on the
  machine. "I can tell you what the code asks for": `gemini-1.5-flash` and `models/embedding-001` with
  `GOOGLE_API_KEY` for Gemini, and `llama2` with `OllamaEmbeddings` for Ollama.
- Those names date from 2025, so check that the models still exist before you rely on them. The Ollama classes
  print a deprecation warning that points to the langchain-ollama package.
- Ollama is the interesting one for privacy: both models run on your machine and nothing is sent out. Trying it
  is an exercise.

**Show:** run sheet, step 7 (`rag_chatbot_advanced.py`, OpenAI and Azure providers). Cut this step first if you
are short of time.

**Ask:** "Which of the four providers sends nothing out of your machine?" *Ollama.*

**Bridge:** "People who are not programmers will not use a terminal."

---

## Slide 24: Two web pages for the same chatbot (T3)

**Concepts:** Streamlit and Gradio each give a chat page in about 400 lines of Python. **T3:** the Gradio Chat
tab shows the retrieved chunks next to the answer.

**Say:**

- Streamlit, on the left: a chat page with a sidebar. Initialize builds the index, the upload box adds TXT and
  PDF files to the knowledge base, and under each answer you see the source files.
- The Streamlit screenshot shows two real questions: PTO after three years (20 days), and the follow-up "and how
  many paid holidays" (10).
- Gradio, on the right: four tabs. Chat shows the retrieved chunks next to the answer. "That is exactly the
  habit I asked for: look at what was retrieved." Setup sets the chunk size and builds the index. How It Works
  and Experiments explain the pipeline.
- Both screenshots were taken on 5 December 2026 with the TechStart documents.
- The Gradio page needs the three-line edit of slide 8 (it is already in the file on the fix branch). Without
  it the chat shows "Error".
- Both pages start a local server. The Gradio page keeps `share=False`, so nothing is published to the internet.
- For the project, either framework is fine. Choose one and add what your users need.

**Show:** run sheet, step 8 (`streamlit run rag_streamlit.py`) and step 9 (`python rag_web_interface.py`). Step 9
can be cut if you are short of time.

**Ask:** "Which of the two pages lets you check the retrieval, not only the source file names?" *The Gradio
Chat tab.*

**Bridge:** "The answers look right. After the break we find out whether 'looks right' is a measurement."

---

## Slide 25: Evaluation: test cases and two metrics

**Concepts:** a test case is a question with the answer you expect and the source it should come from. Two
metrics and a timing. Both metrics compare strings.

**Say:**

- "'It looks right' is not a measurement." A RAG system has many knobs: chunk size, k, the embedding model, the
  prompt, the chat model. You cannot tune them by reading a few answers.
- `test_cases.json` holds five test cases; one is on the left, with its `expected_answer`, `expected_sources` and
  `category`.
- The code is the snippet from the README: create the chatbot, initialize it, give it to the evaluator, load the
  test cases, run, print the report. Running `rag_evaluation.py` by itself only prints usage text.
- Relevance: take the words of the expected answer, remove 18 common words (stop words), and count what share of
  them also appears in the model's answer. A test passes at 0.5 or more.
- Source accuracy: the share of the expected file names that appear among the files of the retrieved chunks.
- Response time: milliseconds for retrieval and generation together.
- The amber box is the important sentence: "Both scores compare strings. No model and no person reads the
  answer." The docstring also names "faithfulness", but that metric is not implemented.

**Show:** run sheet, step 10: `python $R\paga6_demo_checks.py evaluate`. Start it here and read the report on the
next slide.

**Ask:** "Both scores compare strings. Describe a correct answer that this metric would fail." Collect one or
two ideas; the next slide has three real ones.

**Bridge:** "Here is the real report."

---

## Slide 26: The report says 40%. All five are right (T3, T4)

This slide carries the main result of part one. Do not cut it.

**Concepts:** **T4:** know what your metric measures. **T3:** read the answers and the retrieved chunks
yourself. The run is `rag_chatbot.py` on the TechStart documents with `test_cases.json`, gpt-5.4 and
text-embedding-3-large.

**Say:**

- The report: 5 tests, 2 passed (40.0%), 3 failed, average relevance 0.30, average source accuracy 1.00, average
  response 2165 ms.
- "If you stopped here you would conclude that the chatbot is poor and the retrieval is perfect. Both
  conclusions are wrong."
- Read by a person, all five answers are correct. Remote work policy: relevance 0.57, PASS. PTO days after 3
  years: 0.57, PASS. Which products: 0.00, FAIL, although all three are named. Pricing of CloudManager Pro:
  0.14, FAIL, although all three plans are given. Core hours: 0.20, FAIL, although the answer is 10 AM to 3 PM.
- Why 0.00 on test three: the expected answer is "CloudManager Pro, DataSync, and SecureVault". The chatbot
  lists exactly those three, in Markdown bold. The metric splits at spaces, so the expected words carry commas
  and the answer's words carry asterisks: "pro," and "pro**" never match.
- The perfect source accuracy means nothing: the index has 4 chunks and k is 4, so every file is always
  retrieved.
- One more run, in the notes only: on the documents that `rag_chatbot.py` writes for itself, the same test cases
  give 20% and a source accuracy of zero, because the expected file names do not exist there.
- "The lesson is not that evaluation is useless. It is that you must know what your metric measures, and read
  some of the answers yourself."

**Show:** run sheet, step 10: the report from `python $R\paga6_demo_checks.py evaluate`.

**Ask:** "Source accuracy is 1.00. What would it be if the retriever picked its four chunks at random?" *Also
1.00: there are only four chunks.*

**Bridge:** "So how do you get from this report to one you can trust?"

---

## Slide 27: An evaluation you can trust (T2)

**Concepts:** **T2:** four improvements to the evaluation, and what measuring showed on a larger knowledge base
(Lab 35: 12 documents, 30 questions, judged by a model).

**Say:**

- One: compare meanings, not strings. Give a model the question, the reference answer and the chatbot's answer,
  and ask it to judge whether they agree. That is an LLM judge. "It is what a person does, at scale."
- Two: test retrieval on its own, with k smaller than the index, and record for each question whether the
  evidence was among the retrieved chunks (hit@k). Then you know whether a wrong answer is a retrieval problem
  or a generation problem.
- Three: more and harder questions: paraphrases that share no word with the document, exact codes, documents
  that are out of date, and questions with no answer, where the right behaviour is to say so.
- Four: control the randomness. Use temperature 0 for evaluation runs, and report how much the result moves
  between runs.
- Lab 35, the table on the right. The model alone: 0.13 correct, 52 tokens. Simple RAG with fixed chunks and
  vector search, the kind we built today: 0.73 correct, retrieval hit 0.63, 469 tokens. Better chunks, hybrid
  search and a reranker: 0.90 correct, retrieval hit 0.93, 348 tokens. Agentic, with retrieval as a tool the
  model can call again: 1.00 and 1.00, at 1,306 tokens.
- Labs 31–40 build each of these, with the measured numbers. The slides for them are PAGA-5.

**Show:** run sheet, step 11 (Lab 35 in the course repository).

**Ask:** "An answer is wrong. How do you find out whether retrieval or generation failed?" *Check whether the
evidence chunk was among the retrieved ones.*

**Bridge:** "Now it is your turn: the project."

---

## Slide 28: Project ideas

**Concepts:** build a RAG application on documents you care about. Five ideas, four requirements, one piece of
advice.

**Say:**

- The ideas, from easy to hard: a university FAQ bot on the student handbook; a recipe assistant; question
  answering over public contracts, where exact wording matters; a research paper helper on arXiv papers, where
  PDF loading and long documents are the challenge; a documentation bot for a GitHub repository, where code and
  prose mix.
- The requirements: at least 10 documents; at least 2 file formats, so that you meet a second loader; an
  evaluation with 10 or more test cases; a 5-minute demo that shows a failure too.
- "Write the test cases first, before you tune anything. Then every change you make has a number attached to
  it." Include two questions that your documents cannot answer.
- After today: read some of the answers yourself; do not trust a pass rate alone.

**Ask:** "Which documents will you use, and what is one question they cannot answer?" Take two or three
answers.

**Bridge:** "Four questions come up in every RAG class."

---

## Slide 29: Frequently asked questions (T1)

**Concepts:** **T1** as a rule of thumb: facts that change go to RAG; a behaviour that must be consistent goes
to fine-tuning; live data goes to a tool.

**Say:**

- Why not give the model all the documents? Three reasons: the context window has a limit, you pay for every
  token on every question, and a prompt full of unrelated text gives worse answers. RAG is selective.
- How is this different from fine-tuning? RAG keeps the knowledge outside the model, in files you can update.
  Fine-tuning changes the model's weights; it is for behaviour, not for facts. Part two looks at it.
- Can RAG work with images? Yes. Multimodal RAG embeds images, or descriptions of them, and retrieves them like
  text. It is an advanced topic and a possible project.
- What about data that keeps changing? Re-index what changed, on a schedule or when a file changes. For data
  that changes by the minute, such as a stock price, do not index it at all; give the model a tool that looks
  it up. That is the agents session.

**Ask:** "A stock price: RAG, fine-tuning or a tool?" *A tool.*

**Bridge:** "RAG gave a model knowledge without changing it. Now the other kind of customizing."

---

## Slide 30: Teaching a model your style (T5)

Section slide for part two.

**Concepts:** **T5.** Three ways to try for a style: describe it in the prompt, start from a reference image, or
fine-tune. Only the third changes the model.

**Say:**

- The example is image generation, because you can see the result.
- The opening question: "What if you could teach an AI to paint like Van Gogh, or to draw in your company's
  brand style?"
- Prompt: describe the style in words. Reference image: give the model an example to start from. Fine-tune:
  continue the training on your examples so that the weights change.
- "People often call all three fine-tuning. Only the third one is."
- The plan: use the image sample from the course repository, look at what it really does, run it, and then see
  what real fine-tuning adds.

**Ask:** "Which of the three changes the model?" *Only fine-tuning.*

**Bridge:** "First the vocabulary."

---

## Slide 31: What is fine-tuning? (T1, T5)

**Concepts:** a pre-trained model plus your data gives a custom model. **T5:** the difference between
fine-tuning (the weights change) and conditioning (examples given at generation time; the weights do not
change). **T1:** RAG is conditioning for a language model.

**Say:**

- The artist analogy: the pre-trained model is a professional artist who already knows how to paint anything.
  Fine-tuning is showing that artist ten or twenty examples and saying "paint like this", until the habit stays.
- Pre-trained model: trained on millions of images; Stable Diffusion can draw almost anything.
- Fine-tuning: training continues on your examples, and the weights change. After it the style is in the model;
  you do not need to show the examples again. Example: a LoRA adapter trained on 20 pictures in one style (LoRA
  is explained on slide 37).
- Training set: the examples that define the target, for example 10–50 images in the style you want.
- Conditioning is the row that is new compared with last year's version of this slide: you give the examples at
  generation time, as extra input. The weights do not change, and the effect lasts for that one picture. A
  reference image for image-to-image generation is conditioning.
- "So is RAG, by the way: retrieved text is conditioning for a language model."
- Inference: using the model to produce new content.
- Keep the difference between rows two and four in mind. It is the subject of the next four slides.

**Ask:** "Is RAG fine-tuning or conditioning?" *Conditioning: the retrieved text is extra input, and the weights
stay the same.*

**Bridge:** "Here are the three ways side by side."

---

## Slide 32: Three ways to get your style (T5)

**Concepts:** **T5.** Read the table by rows: what you give, whether the weights change, what the result keeps,
the cost, and where each way appears in the course.

**Say:**

- You give: words; or one start image (or a blend of several) plus words; or 10–50 images and a training run.
- Model weights: unchanged, unchanged, changed. With fine-tuning the result is usually a small adapter file that
  you load next to the unchanged model.
- The result keeps: what the words describe; or the layout and colours of the start image; or the style or
  subject itself, in any composition: a new scene, a new angle, still your style.
- Cost: seconds for the first two; minutes to hours for training, usually on a GPU.
- In this course: Lab 09 for the prompt; `image_gen_ov_finetuned.py` for the reference image; PAGA-5, Labs 37–39
  for fine-tuning (for text).
- The amber box: "The sample is named 'finetuned' and its folder is called a 'training set', but nothing is
  trained." It is the middle column: the model is steered by a reference image for one picture.
- That does not make it a bad sample. It is a good way to learn two important parameters, and it makes the
  difference to real fine-tuning very visible.

**Ask:** "I generate one picture with a reference image, then a second one without it. Is anything of the
reference left in the model?" *No. The weights did not change.*

**Bridge:** "Open the script and see what the folder becomes."

---

## Slide 33: Inside image_gen_ov_finetuned.py (T5)

**Concepts:** **T5.** The "training set" becomes one picture, the pixel average of the folder, and generation
starts from it. Four parameters: prompt, image, strength, guidance scale.

**Say:**

- The class `ImageTrainingSet` loads every picture of a folder, and `get_style_reference` blends them: the
  average of the pixels, each image with the same weight.
- On the right: a folder of three watercolours (a lighthouse, a sailing boat and a village) gives one ghostly
  picture with all three scenes on top of each other. "That picture is the whole influence of the folder."
- The blend goes to OpenVINO GenAI's `Image2ImagePipeline` as the start image, together with the prompt.
- The prompt says what to draw. The image is where the generation starts. Strength says how far the model may
  move away from the start image. Guidance scale says how literally to follow the prompt.
- "No training loop, no loss, no weights saved: the model that draws picture two is exactly the model that drew
  picture one."
- Without the `--training-dir` argument, the script is plain text-to-image.
- Practical note: with OpenVINO 2026 the original script stops at the import with `ModuleNotFoundError`, because
  the module `openvino.runtime` no longer exists. Change `import openvino.runtime as ov` to
  `import openvino as ov`.
- That one-line fix is on branch `fix/openvino-2026-imports` of `MTAGenAICourse/OPENVINO-GENAI-SAMPLES` (pull
  request #1, open on 6 December 2026). Until it is merged, students make the change by hand.

**Show:** run sheet, step 12 (the script and the pixel average of the folder).

**Ask:** "Where is the training loop in this script?" *There is none.*

**Bridge:** "Two of the four parameters need a closer look. First strength, with one photo."

---

## Slide 34: Strength: how far from the start image (T5)

**Concepts:** **T5.** Read strength as distance from the start image. A higher strength means less of the
reference, not more.

**Say:**

- One start image, so that the effect is easy to see: a photo of a robot, the one from Lab 04. The prompt is "a
  watercolor painting of a lighthouse on a cliff", 20 steps on the CPU.
- Strength 0.3 (45 s): the robot photo comes back almost unchanged, slightly softened. The prompt has hardly any
  say. Use this range for variations of one picture.
- Strength 0.6 (58 s): still the robot, same pose, same place in the frame, but now it looks painted, in
  watercolour tones. Use this range to restyle a picture.
- Strength 0.9 (79 s): a lighthouse on a cliff. Nothing of the robot is left that you could point at. Use this
  range for new content.
- The last picture is plain text-to-image, with no start image at all (82 s), for comparison.
- How it works: strength decides how much noise is added to the start image and how many of the denoising steps
  are run. Low strength means little noise and few steps, so the result stays close to the start and it is
  faster: 45 s at 0.3 against 79 s at 0.9, model loading included.
- "Last year's slide called it 'how much style to apply'. That is the wrong way round."

**Show:** run sheet, step 13 (strength with one photo).

**Ask:** "Higher strength: more of the reference image, or less?" *Less.*

**Bridge:** "Now the folder of three watercolours, and a prompt that has nothing to do with them. Predict
first."

---

## Slide 35: Predict, then run: "a red sports car" (T5)

This slide carries the main result of part two. Do not cut it.

**Concepts:** **T5.** The folder contributes colours and layout, not the style. A style is not the average of
the pixels.

**Say:**

- Ask the class before you show the pictures. The folder holds three watercolours; the start image is their
  blend; the prompt is "a red sports car". What comes out at strength 0.3, 0.6 and 0.9?
- Strength 0.3 (42 s). Last year's slide predicted "Car that looks like a watercolor painting". What came out:
  the blend of the three paintings with a red smear where the boat was. It is hardly a car. At 0.3 the model may
  barely move away from the start image, and the start image is a lighthouse, a boat and a village on top of
  each other.
- Strength 0.6 (60 s): a red car inside the blended scene, with a painted look. This is the nearest thing to the
  intended result.
- Strength 0.9 (75 s). Last year's slide predicted "Realistic car with slight watercolor hints". What came out:
  a photo-like car. What remains of the folder is the pink sky and the green hill: colours and layout. The
  watercolour look itself is gone.
- Text only (80 s), for comparison: a red car against a wall.
- "So what did the folder contribute? Colours, and where things are. Not the style. That is exactly the thing
  fine-tuning learns and this method cannot."

**Show:** run sheet, step 14 (predict, then run "a red sports car").

**Ask:** the prediction itself. Write the class's answers for 0.3 and 0.9 on the board before you advance the
pictures, then compare them with the right-hand column of the table.

**Bridge:** "That was the first parameter. The second one works with and without a start image."

---

## Slide 36: Guidance scale: how literal (T5)

**Concepts:** **T5.** Guidance scale is how strongly each denoising step is pulled toward the prompt. It is a
second way to steer; it also changes no weights. Strength works only with a start image (`--training-dir`);
guidance scale works with and without one.

**Say:**

- The three pictures use the same prompt, "a red sports car", text only, and the same starting noise, 80 s each.
  Only the guidance scale changes.
- Guidance 2: a car in a darker red, more of an ordinary coupe than a sports car, in a street with buildings and
  a palm tree. More variety; the prompt is followed less closely.
- Guidance 7.5, the default: a bright red sports car, simple background.
- Guidance 12: nearly the same picture as 7.5, with stronger colour and contrast and a plainer wall.
- The table: 2–5 for looser, more varied results; 7.5 as the balanced default; 10–12 when the picture must match
  the words.
- 15 and above: colours burn out and artefacts appear. That value was not run for this deck; it is the commonly
  reported behaviour. Say so.
- Exercise: run the three values with your own prompt, and then with a prompt such as "abstract shapes", where a
  low value has more room to surprise you.

**Show:** run sheet, step 15 (guidance scale). The command is on the slide:
`python image_gen_ov_finetuned.py ./stable-diffusion-v1-5-int8-ov "a red sports car" --guidance-scale 12 --num-steps 20`

**Ask:** "Which of the two parameters does nothing without `--training-dir`?" *Strength.*

**Bridge:** "Both parameters steer one picture. What does it look like when the model really learns?"

---

## Slide 37: Real fine-tuning: a LoRA adapter (T5)

**Concepts:** **T5, the other half:** fine-tuning changes the weights. LoRA (low-rank adaptation) trains a
small add-on: two small matrices next to each chosen layer, while the original weights stay frozen. The result
is an adapter file that you load at generation time.

**Say:**

- Today, real fine-tuning almost always means LoRA. Only the small matrices are trained. The adapter file is
  typically megabytes next to a model of gigabytes.
- For images: train the adapter on 10–50 pictures of one style or subject, usually with the diffusers library
  on a GPU. The method is known as DreamBooth with LoRA. Or download an adapter that someone published.
- What you get: the style is in the weights. You can ask for any scene, with no start image, and the style comes
  along.
- The code shows how OpenVINO GenAI loads an adapter: create an `Adapter` from the safetensors file, add it to an
  `AdapterConfig` with a weight (0.8 here), and pass it to the `Text2ImagePipeline`.
- Be precise about what was run: no image adapter was trained or run for this deck, so there is no picture
  here. The code follows the OpenVINO GenAI adapter interface, and the same interface runs the text adapter in
  Lab 39.
- What is measured is the text case, from PAGA-5, Lab 39: a 0.6-billion-parameter model had to turn support
  tickets into a strict JSON record. All fields correct: 0% with a short prompt; 33% with the whole rulebook in
  the prompt, which is conditioning; 83% after LoRA training on the laptop's CPU, with the short prompt again.
- "That is the difference between telling a model and teaching it."

**Show:** run sheet, step 16 (Lab 39, the LoRA adapter on text).

**Ask:** "33% with the rulebook in the prompt, 83% after LoRA with the short prompt. Which of the two is
conditioning?" *The rulebook in the prompt.*

**Bridge:** "Now you run the image script yourselves."

---

## Slide 38: Hands-on exercises

**Concepts:** four exercises with the reference-image script. One question for every result: what did the folder
contribute, the style, or the colours and the layout?

**Say:**

- Each picture takes about 45–80 s on a laptop CPU at 20 steps. The model is the Stable Diffusion 1.5 folder
  downloaded for Lab 09; any Stable Diffusion model in OpenVINO format works the same way, including the anime
  model named in last year's slides.
- First apply the one-line import fix of slide 33, or use branch `fix/openvino-2026-imports` of
  `MTAGenAICourse/OPENVINO-GENAI-SAMPLES` (pull request #1, open on 6 December 2026), where it is already made.
- Exercise 1: plain generation, text only, no folder.
- Exercise 2: add a folder of reference images with `--training-dir` and `--strength 0.6`. Start with one image
  in the folder; then put three in and see what the blend does.
- Exercise 3: the same prompt at strength 0.3, 0.6 and 0.9, saved to three files, then `--guidance-scale` 2, 7.5
  and 12. Put the pictures side by side and describe what the start image contributed in each.
- Exercise 4: your own style. Make a folder with 5–10 pictures in one consistent style and generate three
  variations (`--variations 3`).
- "Then answer honestly: did the model learn the style, or did it copy colours and layout?"
- Pictures with the same composition blend into something useful; pictures with different compositions blend
  into fog. That observation is the bridge to the homework.

**Ask:** the question in the box on the slide: "What did the folder contribute: the style, or the colours and
the layout?" Have students try a folder with one composition, then one with different compositions.

**Bridge:** "The homework asks for the same honesty, in writing."

---

## Slide 39: Homework assignment

**Concepts:** one RAG application and one image study, each with an honest report.

**Say:**

- Assignment 1 is the RAG project of slide 28: your own documents, at least 10, at least 2 file formats, 10 or
  more test cases, some with no answer in the documents, and a 5-minute demo.
- In the report, give the pass rate of the word-overlap metric and, next to it, the number of answers that are
  correct when you read them, and explain the difference (T4).
- Assignment 2 is the brand style generator from last year, with one change in the wording. Invent a company.
  Collect 10 images that represent its look. Generate 5 new marketing images with the reference-image method,
  with at least 3 strength values.
- Write one page: how the parameters changed the results, with the pictures side by side; what the folder
  contributed and what it did not (T5); and the ethical questions of your use case.
- Ethics to address: whose images you used as references, whether a result could be mistaken for a real brand's
  material, and whether a generated image should be labelled.
- Stretch goal, for those with a GPU or patience: find or train a LoRA adapter for a style, load it with the
  code of slide 37, and compare it with your reference-image results.

**Bridge:** "Six things to take home."

---

## Slide 40: Key takeaways (recap of the threads)

**Concepts:** two ways to customize a model, and one habit. Use this slide to tie the session together: for each
takeaway, name the slide where the class saw it.

| Takeaway | Thread | Where students saw it |
| --- | --- | --- |
| RAG is knowledge at question time: the model does not change, the files do | T1 | Slides 3, 4 and 21 |
| Eight small steps, each a choice: loader, chunk size, embedder, k, prompt | T2 | Slide 5; the measurements on slides 13, 20 and 27 |
| Look at what was retrieved, before you judge the answer | T3 | The `retrieval` command (slide 19), `sources` (slide 22), the Gradio Chat tab (slide 24) |
| Know what your metric measures | T4 | 40% on the report for five correct answers (slide 26); the FAISS score (slide 17) |
| A reference image steers one picture: colours and layout, nothing is learned | T5 | The red sports car (slide 35) |
| Fine-tuning changes the weights: a LoRA adapter, for style and behaviour, not for facts | T5 | 0%, 33%, 83% (slide 37) |

**Say:**

- "Most wrong answers start at retrieval."
- "Today a report said 40 percent for five correct answers. Read some of the outputs yourself."
- The habit behind all six: "Run it, measure it, and report what you saw, including what did not work."

**Ask (quick recap round):** ask one student per thread for its one sentence (T1–T5 in the table at the top).

**Bridge:** "The last slide has every link used today."

---

## Slide 41: Code, reading material and further reading

**Say:**

- Code, on the left: the CustomLLM repository with the six RAG scripts, the OPENVINO-GENAI-SAMPLES repository
  with the image scripts, and the main course repository with Labs 31–40, which continue both topics. The
  repositories of the course are under github.com/MTAGenAICourse.
- Reading on RAG, in the middle: the AWS introduction, the LangChain tutorial, the Anyscale guide to building
  RAG applications, and the original RAG paper (Lewis et al., 2020).
- Reading on fine-tuning, on the right: the LoRA paper (Hu et al., 2021), the DreamBooth paper (Ruiz et al.,
  2022), the textual inversion paper (Gal et al., 2022), and the OpenVINO GenAI repository, which contains the
  adapter samples.
- All links were checked on 5 December 2026.
- On ethics in creative applications, which was on last year's list: there is no single best source, and that
  is on purpose. For the homework, find one current article on generated images and copyright or labelling, and
  cite it in your report.

---

## Questions students ask, with short answers

| Question | Answer |
| --- | --- |
| "The report says 40%. Is the chatbot bad?" | No. All five answers are correct when a person reads them. Relevance counts shared words, split at spaces, so "pro," in the expected text and "pro**" in a Markdown answer never match. Three correct answers failed for that reason (slide 26, T4). |
| "Why is the 'similarity score' smaller for a better match?" | The number that FAISS returns is a squared L2 distance, not a similarity: 0 is an identical text, 2 is unrelated. For vectors of length 1 it equals 2 − 2 × cosine: 1.1023 corresponds to a cosine of 0.449 (slide 17). |
| "Why does the cookie recipe score 0.69 with ada-002?" | That is the scale of that model, not a sign that cookies are related to accidents. With text-embedding-3-large the same text scores 0.06. The order of the five texts is nearly the same in both models. A score belongs to one model (slide 16). |
| "So which embedding model is better?" | On the Lab 40 test set (118 chunks, 27 questions, top 3) both have hit@3 0.89 and recall 0.93; MRR is 0.88 for text-embedding-3-large and 0.90 for ada-002. They retrieve equally well there. The wider spread of text-embedding-3-large is a different scale, not higher accuracy; it matters only if you set a threshold. |
| "Why is the script called 'finetuned' if nothing is trained?" | The name and the "training set" folder are misleading. The script averages the pixels of the folder and starts image-to-image generation from that blend. No training loop, no loss, no weights saved (slides 32–33, T5). |
| "What chunk size should I use?" | Start from the table on slide 14 for your document type, then measure: write 10–20 questions with known answers, try two or three sizes, keep the one that finds the evidence at the lowest cost. On the three sample files, small chunks were cheaper and equally complete, but that corpus is too small to generalise from (slide 13). |
| "Why did the follow-up question still work, if the search does not see the history?" | Because `rag_chatbot.py` retrieves four of its five chunks for every question, so the right chunk was there anyway. With a real index the follow-up would retrieve the wrong chunks. The usual fix is to let the model rewrite it into a complete question before searching (slide 21). |
| "Why does the chatbot list sources even for a question it cannot answer?" | The retriever always returns k chunks; there is no score threshold. The prompt handles the case: it gives the model an exact sentence to say when the context holds no answer (slides 19, 21, 22). |
| "RAG or fine-tuning?" | Facts that change: RAG. A behaviour or style that must be consistent: fine-tuning. Live data: a tool. Fine-tuning is a poor tool for facts, because every change of a fact means another training run (slides 4, 29). |
| "Why not put all the documents into the prompt?" | It works while they are small. Beyond that: the context window has a limit, you pay for every token on every question, and a prompt full of unrelated text gives worse answers (slides 4, 29). |

---

*Measured on 5 and 6 December 2026 on the instructor laptop with gpt-5.4 and text-embedding-3-large on Microsoft
Foundry and Stable Diffusion 1.5 on the CPU; answers and timings are single runs and change between runs.*
