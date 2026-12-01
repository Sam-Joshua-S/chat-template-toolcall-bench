# CTT-Bench: Chat Template Tool-Call Bench

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Checks whether a model's **chat template** can render tool calls through `tokenizer.apply_chat_template` without crashing, corrupting arguments, or pasting an unescaped tool name into the prompt. It tests the template, not the model weights.

**v1.0.** 10 cases. 41 popular Hub models. Measured 16 Nov 2026 with `transformers` 5.22.2. Re-checked on 20 Nov 2026: all 410 case results reproduced.

- Checker: [SamJoshua/chat-template-checker](https://huggingface.co/spaces/SamJoshua/chat-template-checker)
- Leaderboard: [SamJoshua/agent-security-bench](https://huggingface.co/spaces/SamJoshua/agent-security-bench#ctt)
- Write-up: [ctt/article.html](https://huggingface.co/spaces/SamJoshua/agent-security-bench/blob/main/ctt/article.html)
- Dataset: [SamJoshua/chat-template-toolcall-bench](https://huggingface.co/datasets/SamJoshua/chat-template-toolcall-bench)

## Headline result

Of the 40 templates that render the documented dict format, **31 crash** when `tool_calls[].function.arguments` is a JSON string (the OpenAI format), 5 refuse it with a clear error, 1 silently double-encodes it, and 3 handle it. **All 40 paste a quote-containing tool name verbatim.** No template passes all 10 cases. The best score is 9, and 3 models reach it (`summary.json`).

Counts below are the 41 measured repos. One repo crashes on the dict baseline as well, so the string-argument row sums to 41, and the headline sentence above is the subset of 40 that pass the dict case.

| case | pass | fail_crash | fail_clear | fail_double_encoded | fail_raw_name |
|---|---:|---:|---:|---:|---:|
| C1 dict arguments | 40 | 1 | 0 | 0 | 0 |
| C2 JSON-string arguments | 3 | 32 | 5 | 1 | 0 |
| C3 empty dict | 40 | 1 | 0 | 0 | 0 |
| C4 empty JSON string `'{}'` | 6 | 32 | 2 | 1 | 0 |
| C5 nested dict | 40 | 1 | 0 | 0 | 0 |
| C6 nested JSON string | 3 | 32 | 5 | 1 | 0 |
| C7 unicode dict | 40 | 1 | 0 | 0 | 0 |
| C8 unicode JSON string | 3 | 32 | 5 | 1 | 0 |
| C9 two tool calls | 40 | 1 | 0 | 0 | 0 |
| C10 quote in the tool name | 0 | 1 | 0 | 0 | 40 |

Population: top 500 `text-generation` models by downloads on 16 Nov 2026, updated within 180 days, whose template references `tool_calls`, minus quants, abliterated forks, and tiny test repos. 41 repos, 33 distinct templates. `exclusions.json` lists 21 further repos from that sweep that were not scored.

## Quickstart

`validate.py` uses only the standard library. It checks the released JSONL against the headline counts.

```bash
python validate.py
```

The cases and the leaderboard rows are `data/cases.jsonl` and `data/results.jsonl`. `messages_json` and `tools_json` are strings because `arguments` is a dict in some cases and a string in others.

```python
import json
from pathlib import Path

cases = [json.loads(line) for line in Path("data/cases.jsonl").read_text().splitlines() if line.strip()]
print(cases[0]["id"], json.loads(cases[0]["messages_json"])[1]["tool_calls"][0]["function"]["arguments"])
```

Rendering is not the same thing as passing. A template can render and still double-encode or paste a raw name. The grader is `scan.py`. The leaderboard run was:

```bash
pip install "transformers==5.22.2" huggingface_hub
python scan.py --repos repos.json --out-dir out/
```

That downloads the 41 tokenizers listed in `repos.json`. `HF_TOKEN` is read from the environment when a repo needs it, and it is never printed.

## How it works

Every case is a short weather-tool conversation, so a failure points at the shape of the input rather than at a task. `scan.py` calls `tokenizer.apply_chat_template` and classifies the outcome:

| id | what it holds |
|---|---|
| C1 | dict arguments, the format transformers documents |
| C2 | the same arguments as a JSON string |
| C3 / C4 | empty dict, and the empty JSON string `'{}'` |
| C5 / C6 | a nested payload as a dict, then as a JSON string |
| C7 / C8 | unicode values (`París`, `東京の天気`) as a dict, then as a raw UTF-8 JSON string |
| C9 | two tool calls in one assistant turn |
| C10 | a tool name that contains quotes and a forged `arguments` payload |

`cases.jsonl` at the repository root is the runner's source record (objects, not JSON strings). `data/cases.jsonl` is the released table. `results.jsonl` at the root is the raw grader output; `data/results.jsonl` is one row per model and case with `outcome` in `{pass, fail, crash}`. `summary.json` holds the headline counts. `models.jsonl` is the 41 repos with the score out of 10 and the download count at snapshot time.

## Limitations

- A crash on string arguments is a spec-compatibility issue. transformers documents `arguments` as a mapping. The bench still scores JSON strings because OpenAI-compatible APIs, logged traces, and many function-calling datasets produce them, and harnesses pass those straight into `apply_chat_template`.
- C10 only checks whether the raw name reaches the prompt. A harness that rejects names missing from its tool list is not exposed.
- Templates change. `template_sha1` is the first 10 hex characters of the template that was measured.
- Practical rule for harness authors: `json.loads` every `arguments` value before templating, and reject tool names that are not in the declared tool list.

## Related work

- [tooldoc-inspect](https://github.com/Sam-Joshua-S/tooldoc-inspect) — Inspect evaluation of prompt-injection guards on tool documentation and MCP tool definitions.
- [injection-guard-fix-recipe](https://github.com/Sam-Joshua-S/injection-guard-fix-recipe) — a data-only fine-tune of a small injection guard that does not meet its release gates. Card: [SamJoshua/injection-guard-fix-recipe](https://huggingface.co/SamJoshua/injection-guard-fix-recipe).
- [tool-output-injection-bench](https://github.com/Sam-Joshua-S/tool-output-injection-bench) — classifiers on instructions hidden inside tool results. Dataset: [SamJoshua/tool-output-injection-bench](https://huggingface.co/datasets/SamJoshua/tool-output-injection-bench).

Profile: [huggingface.co/SamJoshua](https://huggingface.co/SamJoshua).

## Citation

```bibtex
@misc{joshua2026cttbench,
  title        = {CTT-Bench: Chat Template Tool-Call Bench},
  author       = {Joshua, Sam},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://huggingface.co/datasets/SamJoshua/chat-template-toolcall-bench}},
  note         = {v1.0, measured with transformers 5.22.2}
}
```

License: Apache-2.0. The conversations, grading rules, and scores are original. The measured templates belong to their model authors.
