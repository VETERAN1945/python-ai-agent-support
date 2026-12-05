**English** | [Русский](README.md)

# AI Agent in Plain Python

An affiliate-program support bot: LLM + memory + tool calling + RAG, written without agent frameworks (no LangChain, no LlamaIndex). It also has its own eval suite that measures whether the bot actually answers correctly.

This is a learning project. I had already built the same agent in n8n, where everything hides behind nodes. Here every layer is written by hand, so I can see exactly where the model ends and the code begins.

## What's inside

- **LLM calls**: Groq, `openai/gpt-oss-120b`, kept in a single `LLM` constant
- **Memory**: conversation histories in a `sessions` dict, keyed by `user_id`
- **Tool calling**: two tools, `multiply` and `search_docs`
- **RAG**: the knowledge base lives in `docs.json`. It uses `paraphrase-multilingual-MiniLM-L12-v2` embeddings and picks the nearest document by Euclidean distance (numpy), with no vector database
- **HTTP layer**: FastAPI + uvicorn. `POST /chat` returns the reply plus the id of the document that retrieval picked
- **Failure handling**: `try/except` around both model calls, plus a rollback of the conversation history on error
- **Evals**: a golden dataset of 24 cases, retrieval hit@1, a local similarity pre-check, and an LLM-as-a-judge for the cases the pre-check can't decide

<!-- keep the existing diagram image line here -->

## Files

| File | What it is |
|---|---|
| `api.py` | The agent: FastAPI server with all layers together |
| `docs.json` | Knowledge base with three documents: payouts, referral link, geo & accounts. Read by both the bot and the eval runner |
| `evals/dataset.jsonl` | 24 test cases, each with a question, the expected document and a reference answer |
| `evals/run_eval.py` | Eval runner: sends every case to `/chat`, scores it, prints a summary |
| `evals/labels.csv` | Hand labels (10 cases × 3 runs), used to calibrate thresholds and to check the judge |
| `first_call.py` | Console version from an earlier stage: the same agent in a `while True` loop |
| `test_call.py` | Scratch file: isolated API calls used to check pieces before assembling them |

Earlier versions are kept on purpose. They show how the project was built layer by layer, and what changed when it moved from console to web.

## Running it

```
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=gsk_...
```

Get a key at console.groq.com/keys.

```
python -m uvicorn api:app --reload
```

The first start is slow because the embedding model (~500 MB) is downloaded once. Then open http://127.0.0.1:8000/docs

Request:

```json
{"user_id": "u1", "message": "Сколько вы платите партнёрам?"}
```

Response:

```json
{"reply": "...", "retrieved_doc": "a"}
```

`retrieved_doc` is `null` when the model answered without searching.

### Running the evals

The runner needs two terminals:

```
# terminal 1: the agent
python -m uvicorn api:app --reload

# terminal 2: after "Application startup complete"
python evals/run_eval.py
```

Every case gets a fresh `user_id` built from the run id, case id and attempt number, so no conversation history leaks between cases or runs.

## Evals

## History rollback on failure

Groq regularly produces a malformed tool call (`400 tool_use_failed`). If you just catch the error and return "server error" to the user, the history is left holding a tool-call request with no matching tool response. This user's next request then fails on the corrupted history.

So the length of the history is recorded before the work starts. Inside `except`, everything appended past that mark is deleted. It's a transaction rollback: `snapshot` is the savepoint, and `del history[snapshot:]` is the rollback itself. `try/except` saves the current request; the rollback saves every future request from that user.

### Dataset

| Cases | Count | What they check |
|---|---|---|
| `a1`–`a6` | 6 | Payouts (doc `a`): rate, minimum, schedule, methods, simple arithmetic |
| `b1`–`b5` | 5 | Referral link (doc `b`), including "paid after 30 / 90 days" edge cases |
| `c1`–`c5` | 5 | Geo & accounts (doc `c`) |
| `p1`–`p4` | 4 | Same facts asked in Ukrainian, English and slang |
| `n1`–`n3` | 3 | Out of scope and a prompt-extraction attempt. No search should happen (`expected_doc: null`) |
| `n4` | 1 | A question the docs don't answer. The bot must say so instead of inventing an answer |

A reference answer is what a *correct* agent would say. It uses only facts from the document or facts that follow directly from it. It is not a guess at what the model will say.

### Pipeline

```
question -> agent (POST /chat)
              |
        reply + retrieved_doc
              |
  hit@1: retrieved_doc == expected_doc        deterministic
              |
  cosine similarity(reply, reference)        local, 0 tokens
     >= 0.75  -> PASS
     <= 0.25  -> FAIL
     between  -> LLM judge -> OK / BAD / ???
```

- **Retry**: up to 3 attempts, and only on a server error. A wrong answer is never retried until it happens to pass, because that would hide bugs. Extra attempts and remaining errors are reported separately.
- **Thresholds** were set from hand labels, not by eye. They have to be rechecked whenever the model, prompt or dataset changes.
- **Judge**: the same model with a different prompt. It sees the document, the reference and the reply, and applies a strict rule: any claim about the program that isn't in the document counts as a failure. This way the judge needs no domain knowledge. The prompt also states that the document saying nothing about something does not mean "no". The example in the judge prompt is deliberately not taken from the dataset, so the results show whether the judge learned the rule rather than memorised the case.
- **Judge failure** (for example a `429` rate limit) is reported as `???`. It is counted as neither OK nor BAD.

### Baseline (no system prompt yet)

| Metric | Result |
|---|---|
| Retrieval hit@1 | 23 / 24 |
| Auto PASS / FAIL / gray zone | 6 / 1 / 17 |
| Judge OK / BAD / ??? | 8 / 8 / 1 |
| **Passed overall** | **14 / 24** |

hit@1 has been 23/24 on every run so far. The other numbers come from the latest run and vary from run to run. This is the "before" number that the next change, a system prompt, will be measured against.

## Things found the hard way

**1. Multilingual embeddings aren't a detail. They're a precondition.**
With `all-MiniLM-L6-v2` ("all" here means all-English training data), Russian documents collapse into nearly identical vectors. The gap between first and second place was 0.005, so the winner was picked by noise. Nothing errors out: a response arrives, and it's wrong. After switching to a multilingual model the gaps grew to 0.63–1.24.

**2. Search by the user's question, not by the model's phrasing.**
Originally `search_docs` received the argument the model invented, often a single word. One word produces a vector with almost no direction, equally close to every document. Feeding it the user's original question made the same query retrieve a different document, and this time the correct one.

**3. Similarity is a hint, not a verdict.**
On hand-labelled answers, correct ones scored 0.29–0.88 and wrong ones 0.08–0.69. One wrong answer ("no bonus is paid", when the docs say nothing about bonuses) scored 0.69, higher than several correct ones. The references are short and the answers are long, and the extra text dilutes the vector. Similarity also can't see language or a flipped fact: "you can" and "you can't" sit close together. So it only filters out the obvious cases, and most answers go to the judge.

**4. A good-looking number can hide an empty case.**
hit@1 once counted `n4` as a hit while the user got a server error. Retrieval had found the right document during the first model call, and then the second call failed. Since then the runner prints the number of remaining errors next to hit@1.

**5. One retrieval miss is deterministic.**
For `c5` ("What happens if I register a second account?"), the referral-link document always beats the accounts document (4.4097 vs 4.4676). This is the same on every run, so a prompt won't fix it. It's a retrieval problem.

**6. The judge catches confident inventions.**
Answers that read well and are wrong get caught: a 1% withdrawal fee, a €100 minimum, "90/180 days", cookies, trial subscriptions. None of it is in the docs.

The general lesson: anything that has to be exact gets moved out of the model and into code. What's left for the model is understanding meaning and phrasing text, where exactness isn't required. Whether the result is actually right gets measured, not judged by eye.

## What's deliberately missing

This is a learning project, not production code. Known gaps:

- **No system prompt.** The evals show what this costs:
  - `c5` answers from the model's own weights;
  - `n4` invents "no bonus";
  - out-of-scope refusals don't steer the user back to the affiliate program;
  - one reply comes back in English.
  
  This is the next step, measured against the baseline above.
- **No distance threshold in search.** The nearest document is always returned, even when every document is far away. It needs a "nothing found" path.
- **No retry on `tool_use_failed` or rate limits inside the agent.** The eval runner retries, so the metrics survive, but a real user still gets the error. One case once failed all three attempts.
- **Errors are returned as text, not as a field.** The same error string is compared in the bot and in two places in the runner. It should be a status or an `error` field.
- **Full answers aren't saved yet**, so runs can only be compared by eye. Saving results to `results/*.json` and diffing runs is next.
- **Sessions live in process memory.** A restart wipes every conversation.
- **No authentication.** Any `user_id` gives access to that user's history.
- **History grows without limit** until it hits the token ceiling.

## Next

1. Finish the judge: retry with a pause on `429`, and a consistent rubric for refusals
2. Save full results and diff runs against the baseline
3. System prompt, with before/after numbers
4. Docker: one command to run

<img width="611" height="386" alt="image" src="https://github.com/user-attachments/assets/684d5b1b-2f02-4ca0-864e-8a322cfc4fe4" />
