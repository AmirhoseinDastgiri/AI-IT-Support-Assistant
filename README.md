# IT Support Assistant

A German and English service desk prototype for answering IT questions, checking tickets and calculating response deadlines. Built with Python, Streamlit, LangChain, ChromaDB and SQLite. All tickets, documents and policies in this repository are synthetic.

**An example from the demo.** A VPN incident arrives on Friday at 16:45 in Berlin. A P2 response is due on Monday at 08:45 because the policy counts two working hours. A P1 incident at the same time is due on Friday at 17:15 because that clock runs continuously. Python applies the calendar rules, so the language model never has to guess the deadline.

![Animated offline output showing a VPN ticket, two response deadlines and a missing ticket](docs/walkthrough.gif)

[Still image](docs/tool-output.png) · [Run the example](offline_demo.py) · [Deadline logic](main/sla.py) · [Test suite](tests/)

## Try it without an API key

Use Python 3.12. From the repository root on Windows, run the following in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-demo.txt
python offline_demo.py
python -m main.ingest
```

On Linux or macOS, create the environment with `python3.12 -m venv .venv` and activate it with `source .venv/bin/activate`. The remaining Python commands are the same.

The offline demo calls the ticket lookup tool, checks an unknown ID and compares two deadlines. The ingestion command reads the six file formats locally. Neither command needs an LLM or a live help desk.

## How a message is handled

```mermaid
flowchart LR
    U[Employee] --> S[Streamlit]
    S --> R{LangChain router}
    R -->|Documentation| Q[Rewrite and retrieve]
    Q --> C[(ChromaDB)]
    C --> A[Cited answer or abstention]
    R -->|Ticket| T[Read ticket status]
    T --> D[(Fixtures or SQLite)]
    R -->|Priority| P[Policy rules P1 to P4]
    R -->|SLA| B[Berlin calendar]
    S -->|New ticket| F[Review and save]
    F --> D
```

| Example | Implementation |
| --- | --- |
| Was kann ich bei einer WLAN-Störung prüfen? | [Document retrieval](main/search_chunks.py) and [source attribution](main/answer_question.py) |
| What is the status of TEST-1001? | [Read-only lookup](tickets/ticket_tool.py) |
| A printer is down. How urgent is it? | [Priority rules](main/priority_tool.py) ask for missing context. Ambiguous tickets can wait for IT review. |
| When is the first response due? | [Deadline calculation](main/sla.py) with timezone-aware timestamps |

The [router](main/assistant.py) handles one request at a time. The chat history is for display. The ticket form is a separate, explicit write path. The employee can inspect OCR text before using it. The IT view includes queue filtering, evidence checks and usage reporting.

## Run the interactive app

Install the application and test dependencies in the same environment. The ML packages are large.

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m streamlit run app/demo_app.py --server.address 127.0.0.1 --server.port 8603
```

Create `.env` only once. For live chat, set `OPENROUTER_API_KEY` in that local file and select a supported tool-calling model with `OPENROUTER_CHAT_MODEL`. Restart after changing configuration. Open [localhost:8603](http://127.0.0.1:8603). The employee view is the default.

- **Document index.** Without a promoted index, chat can build an in-memory index using the local parsers and remote embeddings. For the optional Docling pipeline run `python -m pip install -r requirements-docling.txt` and `python -m main.build_index`. This downloads model files on first use and runs checks before promoting an index. Only `data/corpus` goes into retrieval.
- **Voice.** Run `python -m tickets.voice_search --download` once to cache the Whisper model if you want voice input. Speech recognition and screenshot OCR run locally.
- **IT view.** Run `python -m app.demo_auth` to generate a local password hash. Set the environment variable `IT_DEMO_PASSWORD_HASH` in the same shell before starting Streamlit. The shared demo gate is for local testing only.

## Prompt management

Versioned UTF-8 prompt files live in [`prompts/`](prompts/), separate from
the Python routing, tool logic, policy rules and schemas. The loader resolves
them relative to its own module, not the current directory. Static
configuration markers (`[[NAME]]`) are filled once when loading; the existing
question/context and quoted OCR/voice values are still supplied separately
at runtime. The frozen IT hint evaluation variants are stored alongside the
current prompt. Edit the appropriate text file to change an instruction and
run the offline fingerprint and message-rendering tests when intentional
prompt changes are made. Tool schemas and their descriptions remain with
the tool definitions.

## Verification

On Windows with Python 3.12, the offline test run for this portfolio version produced **303 passed, 7 skipped, 0 failed** (offline `unittest` discovery on 2026-12-30). Five cases need a live OpenRouter API key. Two depend on a recorded usage export which is excluded from this repository.

The local ingestion check processed **39 documents into 144 chunks** with no file errors. The fixtures include PDF, DOCX, Markdown, HTML, XLSX and EML. This check covers the built-in parsers. Live answer quality, the optional Docling build and live model calls were outside this run.

```sh
python -m pytest tests -q -rs
python it_hint_eval.py
python it_hint_prompt_eval.py
```

The last two commands inspect frozen prompt fingerprints and exercise citation validation with synthetic OCR text. They check whether a fabricated quotation is rejected. They do not score a live model.

## Privacy and limits

Use invented examples only. Live chat and embedding requests send text to OpenRouter and its providers and may cost money. Depending on the feature, the text can include document excerpts, transcribed speech, OCR results and ticket details. The local database, uploaded screenshots, usage logs, generated reports, model indexes and secrets stay outside version control. Keep the service bound to localhost. The demo uses a synthetic working calendar with no public holidays by default.
