"""Decode speed with response_format against without, on the same answer.

The prompt asks for the JSON itself, so the unconstrained answer is usually
the constrained one token for token, and the difference is the constraint's
own cost. Requests alternate (off, on) after a warm-up pair; medians over
--runs. Needs a running omph-server with nothing else on the GPU:

    uv run python bench_json_constraint.py --url http://127.0.0.1:8080 --label mtp
"""

import argparse
import json
import statistics
import urllib.request

PARAGRAPHS = [
    "The old lighthouse had been dark for eleven years when Marta climbed its stairs again.",
    "“You shouldn’t be here,” said a voice behind her, and she almost dropped the lamp.",
    "It was only Pietro, the keeper’s son, holding a rope and looking more frightened than she was.",
    "They sat on the last step and listened to the wind pushing at the broken windows.",
    "“My father used to say that the sea forgets nothing,” he told her after a while.",
    "She thought of the letter in her pocket, written in a hand she no longer recognised.",
    "Below them the tide was turning, and the first boats were coming back to the harbour.",
    "“Then let’s ask it,” she said, and lit the lamp.",
]
KEYS = [str(i + 1) for i in range(len(PARAGRAPHS))]
SCHEMA = {"type": "object", "properties": {k: {"type": "string"} for k in KEYS}, "required": KEYS,
          "additionalProperties": False}
PROMPT = ("Translate each numbered paragraph into Italian. Answer with only a JSON object whose keys are the paragraph "
          "numbers and whose values are the translations, without code fences.\n\n"
          + "\n".join(f"{k}. {p}" for k, p in zip(KEYS, PARAGRAPHS, strict=True)))


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", default="")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--off-only", action="store_true", help="a server without response_format (a baseline build)")
    args = ap.parse_args()
    fmt = {"type": "json_schema", "json_schema": {"name": "t", "strict": True, "schema": SCHEMA}}
    for temperature in (0.0, 0.3):
        base = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 2000, "temperature": temperature,
                "seed": 7, "chat_template_kwargs": {"enable_thinking": False}}
        arms = {"off": base} if args.off_only else {"off": base, "on": {**base, "response_format": fmt}}
        ms: dict[str, list[float]] = {a: [] for a in arms}
        last: dict[str, dict] = {}
        for run in range(args.runs + 1):
            for arm, body in arms.items():
                r = post(args.url, body)
                last[arm] = r
                if run > 0:  # the first pair warms up
                    ms[arm].append(r["timings"]["predicted_per_token_ms"])
        for arm in arms:
            t = last[arm]["timings"]
            text = last[arm]["choices"][0]["message"]["content"]
            same = "" if arm == "off" else f", same text as off: {text == last['off']['choices'][0]['message']['content']}"
            print(f"{args.label:12} T={temperature} {arm:3}: {statistics.median(ms[arm]):6.3f} ms/token "
                  f"(min {min(ms[arm]):.3f}, max {max(ms[arm]):.3f}, n={len(ms[arm])}), {t['predicted_n']} tokens, "
                  f"drafts {t['draft_n_accepted']}/{t['draft_n']}{same}", flush=True)


if __name__ == "__main__":
    main()
