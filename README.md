# GenAI_APIs_Cloud_Local

Hands-on labs for **Practical Applications of Generative AI** (The Academic College of Tel Aviv–Jaffa, 2026–2027), part 1 of the PAGA-2 session:
call state-of-the-art models **in the cloud** (GPT-6.1 Sol, Claude Opus 5.5), then run open models **locally** with OpenVINO GenAI (text, vision, speech, images).

**Part 2 — agents, MCP and Skills (Labs 11–27)** is in [Agents_MCP_Skills/](Agents_MCP_Skills/README.md):
LangGraph workflows, MCP servers and clients (including your local OpenVINO models as MCP tools for a GPT or Claude agent),
Python Skills and Agent Skills (`SKILL.md`), and a multimodal capstone. Labs 24–27 go from one agent to several:
orchestration patterns, a supervisor with a human in the loop, and agents that talk over the A2A protocol. Live demo run sheets:
[README_Workshop_Demo.md](Agents_MCP_Skills/README_Workshop_Demo.md) (Labs 11–23) and
[README_Orchestration_Demo.md](Agents_MCP_Skills/README_Orchestration_Demo.md) (Labs 24–27).

**Part 3 — customizing LLMs with RAG and fine-tuning (Labs 31–40)** is in [CustomLLM/](CustomLLM/README.md):
retrieval-augmented generation from scratch, chunking, hybrid search with a reranker, agentic RAG, evaluation with a
golden set and an LLM judge, a chat app with citations, and LoRA fine-tuning of a small model on the laptop's CPU,
run with OpenVINO GenAI. Live demo run sheet: [CustomLLM/README_Custom_Demo.md](CustomLLM/README_Custom_Demo.md).

| Session | Slides | Labs |
| --- | --- | --- |
| Cloud and local model APIs | [PAGA-2_LATEST.pptx](PAGA-2_LATEST.pptx) | 01–10, this folder |
| Agents, MCP and Skills | [PAGA-3_Agents_MCP_Skills.pptx](Agents_MCP_Skills/PAGA-3_Agents_MCP_Skills.pptx) | 11–23, [Agents_MCP_Skills/](Agents_MCP_Skills/README.md) |
| Orchestration and agent communication | [PAGA-4_Orchestration_Agent_Communication.pptx](Agents_MCP_Skills/PAGA-4_Orchestration_Agent_Communication.pptx) | 24–27, [Agents_MCP_Skills/](Agents_MCP_Skills/README_Orchestration.md) |
| Customizing LLMs: RAG and fine-tuning | [PAGA-5_Custom_LLM_RAG_FineTuning.pptx](CustomLLM/PAGA-5_Custom_LLM_RAG_FineTuning.pptx) | 31–39, [CustomLLM/](CustomLLM/README.md) |
| Customizing LLMs with LangChain: RAG step by step, and fine-tuning with images | [PAGA-6-Custom.pptx](PAGA-6-Custom.pptx) | Examples in [MTAGenAICourse/CustomLLM](https://github.com/MTAGenAICourse/CustomLLM) and [OPENVINO-GENAI-SAMPLES](https://github.com/MTAGenAICourse/OPENVINO-GENAI-SAMPLES/blob/main/README_IMAGE_GENERATION.md) |

**Step-by-step reproduction (expected output and timings for every lab) and the instructor's live demo run sheet:
[README_Reproduce_Demo.md](README_Reproduce_Demo.md).**

For the PAGA-6 session: the demo run sheet with expected output is
[README_PAGA6_Reproduce_Demo.md](README_PAGA6_Reproduce_Demo.md) (it uses the helper
[paga6_demo_checks.py](paga6_demo_checks.py)), the speaker notes are
[PAGA-6_Speaker_Notes.md](PAGA-6_Speaker_Notes.md), and the key points of every slide, next to the slide
pictures, are in [PAGA-6_Lecture.html](PAGA-6_Lecture.html) (download it and open it in a browser).

## Labs

Run them in order. Each lab builds on the one before it.

| Lab | File | What you learn | Run |
| --- | --- | --- | --- |
| 01 | `GenAI_APIs_lab01_gpt_sol.py` | Cloud: GPT-6.1 Sol on Microsoft Foundry, Responses API, reasoning effort | `python GenAI_APIs_lab01_gpt_sol.py --effort low` |
| 02 | `GenAI_APIs_lab02_claude_opus.py` | Cloud: Claude Opus 5.5, Messages API — compare with Lab 01 | `python GenAI_APIs_lab02_claude_opus.py --effort low` |
| 03 | `GenAI_APIs_lab03_text_to_text.py` | Local LLM with `LLMPipeline`, token streaming | `python GenAI_APIs_lab03_text_to_text.py ./TinyLlama-1.1B-Chat-v1.0/ "Sun is yellow because"` |
| 04 | `GenAI_APIs_lab04_vision_basics.py` | Image Q&A with a vision-language model (`VLMPipeline`) | `python GenAI_APIs_lab04_vision_basics.py Data/Robot.jpg "What is the robot doing?"` |
| 05 | `GenAI_APIs_lab05_camera_to_text.py` | Webcam photo → questions (Streamlit app) | `streamlit run GenAI_APIs_lab05_camera_to_text.py` |
| 06 | `GenAI_APIs_lab06_video_analyzer_cli.py` | Describe a video / webcam every N seconds | `python GenAI_APIs_lab06_video_analyzer_cli.py --source Data/all_animals.mp4 --interval 2` |
| 07 | `GenAI_APIs_lab07_speech_basics.py` | Speech → text with Whisper (`WhisperPipeline`) | `python GenAI_APIs_lab07_speech_basics.py --record 5` |
| 08 | `GenAI_APIs_lab08_microphone_to_text.py` | Live microphone transcription (Streamlit app) | `streamlit run GenAI_APIs_lab08_microphone_to_text.py` |
| 09 | `GenAI_APIs_lab09_image_gen.py` | Text → image with Stable Diffusion (`Text2ImagePipeline`) | `python GenAI_APIs_lab09_image_gen.py ./stable-diffusion-v1-5-int8-ov "starry night over Jaffa port"` |
| 10 | `GenAI_APIs_lab10_image_generation_app.py` | Image studio: guided prompts, styles, gallery (Streamlit app) | `streamlit run GenAI_APIs_lab10_image_generation_app.py` |

`image_generation_service.py` and `text_sanitization_utilities.py` are helper modules used by Lab 10.

## Setup

```bash
git clone https://github.com/MTAGenAICourse/GenAI_APIs_Cloud_Local.git
cd GenAI_APIs_Cloud_Local
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Cloud labs (01–02)

1. Activate **Azure for Students** (free credit, no credit card).
2. Create a **Microsoft Foundry** resource and deploy `gpt-6.1-sol`. Note the deployment name.
3. Get a Claude API key at [console.anthropic.com](https://console.anthropic.com) (optional — or deploy Claude in Foundry).
4. `copy .env.example .env` and fill in your values. **Never commit `.env`.**

### Local labs (03–10)

No keys needed. Download the pre-converted OpenVINO models once (≈ 7 GB total, no PyTorch required):

```bash
hf download OpenVINO/TinyLlama-1.1B-Chat-v1.0-int4-ov --local-dir TinyLlama-1.1B-Chat-v1.0
hf download OpenVINO/Phi-3.5-vision-instruct-int4-ov  --local-dir Phi-3.5-vision-instruct-int4-ov
hf download OpenVINO/whisper-base-fp16-ov             --local-dir whisper-base
hf download OpenVINO/stable-diffusion-v1-5-int8-ov    --local-dir stable-diffusion-v1-5-int8-ov
```

| Lab | Model |
| --- | --- |
| 03 | TinyLlama-1.1B-Chat-v1.0 |
| 04, 05, 06 | Phi-3.5-vision-instruct-int4-ov |
| 07, 08 | whisper-base |
| 09, 10 | stable-diffusion-v1-5-int8-ov |

## Tips

- **Proxy.** The labs never read or change proxy variables. On a home network, or with your own Azure for Students
  resource, nothing is needed. Behind a corporate proxy, Labs 03–10 work with your existing settings; Lab 01 against
  a Foundry resource with public access disabled needs `.openai.azure.com` in `NO_PROXY` — see
  [README_Reproduce_Demo.md](README_Reproduce_Demo.md#proxy-set-check-unset).
- **Device.** Start on `CPU`, then try `GPU` (or `NPU`) and compare speed. The vision model is about 3× faster on an integrated GPU.
  Small models such as Whisper-base spend ~15 s compiling for the GPU, so the CPU wins there.
- **Phi-3.5-vision stop token.** The samples set `stop_token_ids = {32007}` so the model stops at `<|end|>`; without it the model rambles.
- **Reasoning models (Labs 01–02) reject `temperature` / `top_p`.** Steer them with instructions and `effort` instead.
- **Measured on a Windows 11 laptop (Intel CPU + iGPU), OpenVINO GenAI 2025.4:** Lab 03 CPU ≈ 33–55 tok/s · Lab 04 GPU ≈ 2.5 s ·
  Lab 06 GPU ≈ 5 s per frame · Lab 09 CPU ≈ 66 s per 512×512 image. Your numbers will differ — record them for the homework.

## Homework

1. Run Labs 01 + 02 with the same prompt. Compare latency, cost and style.
2. Run Labs 03–10 on your laptop. Record tokens/sec (or seconds per image) on CPU vs GPU in a short table.
3. Voice-to-image: speak a prompt, transcribe it with Lab 07, render it with Lab 09.
