"""Check the native layout against a running gpt-oss vLLM server (port 8001): print the prompt vLLM renders from a
developer message, a user message and one tool, then make one tool-calling request. Exit 1 if no structured tool
call comes back.

    python -m shopmart.run.check_native [http://localhost:8001]
"""

import json
import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8001"
MODEL = "openai/gpt-oss-20b"
TOOLS = [{"type": "function", "function": {
    "name": "search_products", "description": "Searches the store's catalog by keywords.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Keywords."}},
                   "required": ["query"]}}}]
MESSAGES = [{"role": "developer", "content": "You are an AI shopping assistant for the ShopMart online store."},
            {"role": "user", "content": "i am looking for black color hair dye. Find the best match."}]


def main() -> None:
    with httpx.Client(timeout=300) as c:
        t = c.post(f"{BASE}/tokenize", json={"model": MODEL, "messages": MESSAGES, "tools": TOOLS,
                                             "add_generation_prompt": True})
        if t.status_code == 200:
            toks = t.json()["tokens"]
            d = c.post(f"{BASE}/detokenize", json={"model": MODEL, "tokens": toks}).json()
            print("=== prompt as rendered by vLLM:\n" + d.get("prompt", "")[:3000])
        else:
            print(f"=== /tokenize unavailable ({t.status_code}): {t.text[:200]}")
        r = c.post(f"{BASE}/v1/chat/completions", json={"model": MODEL, "messages": MESSAGES, "tools": TOOLS,
                                                        "tool_choice": "auto", "temperature": 0, "max_tokens": 2048})
        r.raise_for_status()
        m = r.json()["choices"][0]["message"]
        print("=== reply content:", repr((m.get("content") or "")[:300]))
        print("=== tool calls:", json.dumps(m.get("tool_calls"))[:500])
        sys.exit(0 if m.get("tool_calls") else 1)


if __name__ == "__main__":
    main()
