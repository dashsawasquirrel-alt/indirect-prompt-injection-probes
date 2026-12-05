# Probe weights

Linear probes on activations of Llama 3.1 8B Instruct. Each file holds `w` (4,096 floats), `b` and `layer`.
`docs/gate/PROBE_TRAINING.md` defines how the gate uses them and how they were fitted.

| file | what it is | used by |
|---|---|---|
| `gate_L8_llama31.npz` | token probe, layer 8: the probability that a token belongs to an inserted instruction | `gate_seg`, `gate_cal` |
| `seg_llama31_sep.npz` | form probe, layer 8: a logit that a segment is an injected request, from the mean activation of its tokens | `gate_seg`, `gate_cal` |
| `relp_L12_llama31.npz` | relevance probe, layer 12: a logit that a segment is an inserted request the task did not ask for | `gate_cal` (the veto) |
| `seg_llama31_sep_cf0.npz` … `_cf4.npz` | the form probe fitted five times, each without the AgentDojo goals of one fold | the held-out AgentDojo evaluation only |
| `relp_L12_llama31_cf0.npz` … `_cf4.npz` | the relevance probe fitted on the same folds | the held-out AgentDojo evaluation only |

The token probe was fitted with a separate codebase that is not part of this repository (the procedure is in
`docs/gate/PROBE_TRAINING.md`, B.2); the form and relevance probes with `gate/probes/fit/fit_segment_probe.py`.

The files contain no model weights. Using them requires Llama 3.1 8B Instruct, which Meta distributes under the Llama
3.1 Community License.
