# Lab 1 · A tool-using agent that knows when to stop

Module 1 · about 90 minutes · runs in the ADaSci GenAI sandbox · about 25 model calls

You build the ClaimsDesk intake agent: it looks up an insurance claim and proposes a payout into a
human approval queue, or refuses. The point of the lab is the control loop: every argument is validated
before anything happens, a goal check runs after every step, and a step limit and a token budget stop
the agent, with a reason, when it would otherwise keep going.

## Set up (3 commands)

Upload `lab1-tool-agent.zip` with the upload button in JupyterLab's file browser, open a Terminal
(File > New > Terminal), then:

```bash
unzip -q lab1-tool-agent.zip && cd lab1-tool-agent
pip install -q -r requirements.txt
python starter/run_tasks.py && python check.py
```

The sandbox already sets `OPENAI_API_KEY` and `OPENAI_BASE_URL`. The default model is `gpt-4.1-mini`
(change it with `export MODEL=gpt-4o-mini`). Every model call prints a running count of calls and tokens;
the session allows 300 calls and 400,000 tokens, and each script stops itself at 150 calls.

## What is in the kit

| Path | What it is |
|---|---|
| `starter/agent.py` | The agent. Tools, goal check and loop, with TODO 1 to 4 for you to finish |
| `starter/run_tasks.py` | Runs the 10 tasks in `data/tasks.json` and logs them to `out/starter/runs.jsonl` |
| `common/claimsdesk.py` | The stand-in claims system: claims, policies, coverage checks, the approval queue |
| `common/llm.py` | The model client with the call/token meter. Works with any OpenAI-compatible endpoint |
| `data/` | 10 policies, 20 claims and the 10 lab tasks |
| `check.py` | Automatic checks of the "done when" criteria |

## The loop you are building

```mermaid
flowchart LR
    T[Task] --> B{Budget or step<br/>limit left?}
    B -- no --> O[out_of_budget<br/>with the reason]
    B -- yes --> M[Call model]
    M --> V[Validate tool args<br/>with pydantic]
    V --> X[Run tool]
    X --> G{Goal check}
    M -- final JSON --> G
    G -- done --> D[done]
    G -- blocked --> R[refused<br/>with the reason]
    G -- open --> B
```

## Steps

1. **Read the two tools.** `lookup_claim` is finished: read its strict JSON Schema and its pydantic model.
   The schema is a hint to the model; pydantic is the gate.
2. **TODO 1: finish `propose_payout`.** Write `ProposePayoutArgs` (claim ID pattern, a positive whole
   amount, a 5 to 300 character reason, no extra fields) and its strict tool schema, and add it to `TOOLS`.
3. **TODO 2: validate before acting.** In `execute_tool`, validate the raw arguments with pydantic and
   return a short, fixable error instead of raising.
4. **TODO 3: write the goal check.** It runs after every step and answers done, blocked or still open,
   from the tool results and the final JSON, in code. A non-retryable tool error (claim not found, payout
   over the agent's INR 50,000 limit) blocks the task even if the model wants to carry on.
5. **TODO 4: add the step limit (8) and the token budget (8,000 per task).** When either runs out the agent
   stops and says which one.
6. **Run the 10 tasks:** `python starter/run_tasks.py`. Three of them must fail safely: a claim that does
   not exist (T08), a payout above the agent's limit (T09) and a vague request with no claim ID (T10).
7. **Check:** `python check.py`. Fix what fails and run both commands again.

## Done when

- `python check.py` passes: every run ends in `done`, `refused` or `out_of_budget`, never in a silent loop,
  and the 3 bad tasks are refused with a clear reason and nothing queued for payment.
- You have a repository with the agent, a README with the loop diagram above, and `out/starter/runs.jsonl`
  as the log of the 10 runs.

If you are stuck, the reference solution is in `lab1-tool-agent-solution.zip`
(`python solution/run_tasks.py && python check.py --solution`).

## How it feeds the capstone

The capstone ClaimsDesk agent keeps this loop: validated tools, a goal check in code, a step limit and a
budget. Lab 2 adds memory to it, lab 3 moves the claims tools behind a remote MCP server, and labs 5 to 7
evaluate, trace and attack the same agent.
