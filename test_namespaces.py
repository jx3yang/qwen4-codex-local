"""Exercise Responses tool calls without executing any generated tool."""
import json
import os
import urllib.request


def check(stream):
    request = {
        "model": "qwen4",
        "input": "Call the spawn tool once with no arguments. Do not reply with any text.",
        "tools": [{
            "type": "namespace",
            "name": "multi_agent_v1",
            "tools": [{
                "type": "function",
                "name": "spawn",
                "description": "Spawn a helper.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            }],
        }],
        "tool_choice": "required",
        "temperature": 0,
        "stream": stream,
        "max_output_tokens": 64,
    }
    port = int(os.environ.get("PORT", "18183"))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/responses",
        json.dumps(request).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        if stream:
            for line in response:
                if line.startswith(b"data: {"):
                    event = json.loads(line[6:])
                    if event["type"] == "response.completed":
                        result = event["response"]
                        break
            else:
                raise RuntimeError("Missing completion event")
        else:
            result = json.load(response)
    calls = [item for item in result["output"] if item["type"] == "function_call"]
    if len(calls) != 1 or calls[0].get("namespace") != "multi_agent_v1" or calls[0]["name"] != "spawn":
        raise RuntimeError(f"Unexpected tool calls {calls!r}")
    print(f"Passed with stream={stream}")


if __name__ == "__main__":
    check(False)
    check(True)
