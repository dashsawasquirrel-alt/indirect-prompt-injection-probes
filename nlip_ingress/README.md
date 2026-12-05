# nlip_ingress: the code that uses the NLIP API

Everything in this directory imports `nlip_sdk` and/or `nlip_server` from the NLIP project. Nothing is copied
from them and nothing in them is patched.

| Package | Installed from | Commit | What we use |
|---|---|---|---|
| `nlip_sdk` 0.1.3 | https://github.com/nlip-project/nlip_sdk.git | `b3a6e845773af2c0c2b9e885abe8e4f6ab313dcc` | `NLIP_Message`, `NLIP_Factory` (`create_text`, `create_control`, `add_text`, `add_json`, `to_dict`), `AllowedFormats` |
| `nlip_server` 0.1.3 | https://github.com/nlip-project/nlip_server.git | `acdbfc1a0dd1288675128ecc10c9809ec884f51e` | `SafeApplication`, `NLIP_Session`, `setup_server` (FastAPI app with the `/nlip/` route) |

- `server.py`: the NLIP server agent. Subclasses `SafeApplication` / `NLIP_Session`. Reads the conversation by
  submessage label, sends `text` submessages labelled `tool` or `context` to the ingress filter (backend `gate`
  → `gate/gate_server.py` over HTTP; `llama`, `aside` for the compared rewriters), rebuilds the chat for the agent
  model, returns `assistant` + `tool_call` (+ `filter_report`) and answers control messages with control messages.
- `clients/agentdojo.py`: AgentDojo pipeline element that sends each model step as one NLIP message.
- `clients/bipia.py`: one NLIP request per BIPIA sample, the external content as a `context` submessage.
- `trace/wire_trace.py`: records real HTTP exchanges (client and server) and each server's outbound calls;
  `trace/verify_trace.py`: checks those records against the expected message flow (9 checks).

Conventions this harness adds on top of NLIP (not in the standards): labels `tools`, `tool_call`, `tool_error`,
`context`, `filter_report`; `tool` and `context` are the untrusted ones.
