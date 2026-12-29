"""Short non-streaming test against a local, already running server."""
import argparse
import json
import time
import urllib.request

TASKS = (
    "Write a Python function merge_ranges(ranges) merging overlapping closed integer intervals. Include a doctest.",
    "Write a Python function stable_unique(xs) that removes duplicates while preserving order. Include a doctest.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["basalt", "llama"])
    parser.add_argument("--port", type=int, default=18212)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for task, prompt in enumerate(TASKS, start=1):
        for repeat in range(2):
            body = dict(model="qwen4", messages=[dict(role="user", content=prompt)],
                        temperature=0, stream=False, max_tokens=64)
            if args.engine == "basalt":
                body["chat_template_kwargs"] = {"enable_thinking": False}
            start = time.monotonic()
            req = urllib.request.Request(url, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with client.open(req, timeout=240) as response:
                data = json.load(response)
            seconds = time.monotonic() - start
            tokens = data["usage"]["completion_tokens"]
            print(json.dumps(dict(engine=args.engine, task=task, repeat=repeat,
                                  seconds=seconds, tokens=tokens, tokens_per_second=tokens / seconds,
                                  finish=data["choices"][0]["finish_reason"])), flush=True)


if __name__ == "__main__":
    main()
