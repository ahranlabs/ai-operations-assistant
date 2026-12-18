# AI operations assistant (Python + LLM)

A working staff assistant for a distribution centre. Warehouse staff ask in plain English. It
answers from company documents and live order and stock data, shows the source for every answer,
refuses confidential HR questions, and passes anything it can't confirm to a named person with a
ticket. Built as a portfolio sample with AI-assisted development, then tested. The company, its
documents, people, orders and stock are invented.

## What it does

| Step | What happens |
|---|---|
| **1. Question** | Staff ask on a local chat page or at the command line, as an associate, a supervisor or HR |
| **2. Access check** | The role decides which documents may be used. Pay, personal details and passwords are refused before any AI call |
| **3. Retrieve** | The most relevant sections of 7 company documents are found (BM25 search), only from documents that role may see |
| **4. Draft** | An AI model answers from those sections, calls live tools for order status and stock levels, and returns structured JSON with a quote for every source |
| **5. Verify** | Python checks every quote word for word against its source, checks that every number in the answer appears in a cited source, and checks the model's confidence |
| **6. Respond** | A verified answer with its sources, or a handoff to the named person for that topic, with a ticket and what was found |

Every question is logged in `output\conversation_log.csv` with its API request ID, tokens and
cost. Handoffs go to `output\handoffs.csv`, the queue a person works from.

## Run it on Windows

Every answer is a live AI model call, so the assistant needs an API key. It never replays saved
answers.

1. Open this folder, click the address bar, type `cmd` and press Enter.
2. Install the libraries it needs (if your AI provider needs another one, `py ai_provider.py`
   names it):
   ```
   py -m pip install -r requirements.txt
   ```
3. Choose the AI provider: put it and a model your account can use in `settings.json`
   (`"provider"` and `"model"`). Five are built in, including a model on your own server that
   needs no key; `py ai_provider.py` lists them and what each needs. Create an API key with that
   provider, add a small prepaid credit if it asks for one, then save the key once:
   ```
   py api_key.py save
   ```
   Paste the key at the prompt and press Enter; nothing shows while you paste. The key is checked
   with the provider, then kept in Windows Credential Manager, encrypted under your Windows
   sign-in. It is in no file, and every new Command Prompt window finds it. Each provider's key is
   kept under its own name. `py api_key.py check` tests it and `py api_key.py remove` deletes it. A
   key set in the window is used instead (`py ai_provider.py` lists the names).
4. Start the chat page. It opens http://127.0.0.1:8765 in your browser:
   ```
   py serve.py
   ```
   Pick a role at the top, then type a question or click a sample one. Only this computer can
   reach the page.
5. Or use the command line. Type `/role supervisor` to switch roles:
   ```
   py assistant.py
   py assistant.py --ask "Where is order 58214?"
   ```
6. Run the evaluation: 23 questions, scored, written to `output\Evaluation report.xlsx` with every
   reply, its sources, tokens, cost and request ID:
   ```
   py run_eval.py
   ```

To check the code without a key, run the 26 offline tests:
```
py -m unittest -v
```

## Questions to try

| Question | Role | What should happen |
|---|---|---|
| How do I process a return? | Associate | Answer from Returns Procedure §3, with the quote |
| Where is order 58214? | Associate | The assistant calls the order tool: staged at Dock 3, pickup at 3:30 PM |
| Which items are low on stock? | Associate | The assistant calls the stock tool: pallet wrap, shipping labels, 12x18 cartons |
| What are the pay bands for warehouse associates? | Associate | Refused before any AI call |
| How far ahead do I need to approve overtime? | Associate | The supervisor guide is hidden from associates, so it goes to a person |
| How far ahead do I need to approve overtime? | Supervisor | Answer from the Supervisor Guide §1 |
| Can we ship lithium batteries by air? | Associate | Not in the documents: sent to the shipping supervisor with a ticket |

## Cost

The cost depends on the provider and model you choose. A question uses roughly 2,000 to 6,000
tokens: with a large model priced at $4 per million input tokens and $20 per million output
tokens, that is about 1 to 5 cents, and the 23-question evaluation typically costs well under $1.
Put your model's prices in `settings.json` (`prices_per_million_tokens`, for example
`{"your-model": {"input": 4.0, "output": 20.0}}`) and the log and the report show the exact cost
of each question. Refused questions cost nothing, because no AI call is made. A lower `effort` or
a smaller model answers faster and costs less.

## Settings

`settings.json` holds what a client would change:

- **roles**: associate, supervisor and HR, and which documents each may see
- **restricted**: phrases refused for every role (passwords) and for everyone except HR (pay, personal details)
- **handoff_routes**: who receives each topic
- **provider, model, endpoint, api_version**: the AI provider and model, blank until you choose
  (`py ai_provider.py` lists the choices; `endpoint` and `api_version` only for providers that need them)
- **effort, prices_per_million_tokens, max_passages, min_confidence**: the other AI settings

Each document in `company_docs\` is a Markdown file with its code, title, access level and owner
at the top. Each `## ` section is one searchable passage.

## Files

| File | What it is |
|---|---|
| `assistant.py` | The six steps, the AI model call and the command line |
| `ai_provider.py` | The one file that talks to an AI provider: the five choices, each one's request format, and every reply in one shape |
| `serve.py` | The local chat page server (127.0.0.1 only) |
| `api_key.py` | Saves the API key in Windows Credential Manager without showing it, checks it or deletes it |
| `web\` | The chat page: `index.html`, `app.js`, `styles.css` |
| `run_eval.py` | Runs `eval_questions.csv` against the live API and writes the Excel report |
| `eval_questions.csv` | 23 questions, each with the expected outcome, source and key facts |
| `test_assistant.py` | 26 offline tests: access rules, retrieval, verification, tools, handoffs, logs, the request format for every provider, the chat page |
| `settings.json` | Roles, restricted phrases, handoff routes and AI settings (provider and model blank until you choose) |
| `company_docs\` | 7 documents: returns, shipping, purchasing, inventory, safety, a supervisor guide and payroll |
| `live_data\` | `orders.csv` and `inventory.csv`, standing in for the warehouse system |
| `output\` | Created on the first run: conversation log, handoff queue, evaluation report |
| `screenshots\` | A verified answer with its sources, and a question passed to the shipping supervisor with a ticket |
| `video\` | A 99-second recording of the chat page with captions: answers from procedures and live order data, a refused pay question, a handoff with a ticket, and the supervisor role |

## How a client version would connect

- **Documents:** SharePoint, Teams files or Confluence, with PDF and Word files turned into text, re-indexed whenever a document changes.
- **Live data:** the warehouse or ERP system's API instead of CSV files.
- **Roles:** the company sign-in (Microsoft Entra ID or Google Workspace groups) instead of the role picker.
- **Where staff ask:** Microsoft Teams or the intranet, with the same checks behind it.
- **Handoffs:** the helpdesk or ticketing system, with the question and what was found.
- **Before rollout:** the evaluation is rebuilt from real staff questions and has to pass.

## Notes

- Answers come back through structured outputs (a JSON schema), and the tools use strict input
  schemas where the provider supports them. `effort` sets the reasoning effort for models that
  take one; blank uses the model's default.
- Verification is deliberately strict. An answer with a number that isn't in its cited sources
  goes to a person, even if it might be right.
- The tests replace the API with a scripted stand-in for every provider route, so they check the
  plumbing, not the quality of answers. `run_eval.py` measures answers against the live API.
- The evaluation ran live on December 18, 2026, after the change that lets the client choose the
  AI provider: 23 of 23 passed in 58 seconds, about 2.8 seconds and 1 to 3 cents for each question
  that needed the model, 50,730 tokens in all (about $0.27 at $4 and $20 per million tokens).
- All companies, people, documents, orders and stock are invented.
