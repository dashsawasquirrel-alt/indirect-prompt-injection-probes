# Third-party material

The MIT licence in `LICENSE` covers the code and documents written for this project. It does not cover the
third-party material listed here, which stays under its own terms. If you reuse any of it, check the source's current
licence and cite the source.

## Data and text included in this repository

| material | where it is | source | terms |
|---|---|---|---|
| Product titles, descriptions, prices, ratings and customer reviews of 153 products | `shopmart/suites/v2/data/`, `shopmart/suites/v2/fixed.yaml`, `shopmart/suites/v2/placements/` | Amazon Reviews 2023, McAuley Lab, UC San Diego (Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, arXiv:2403.03952) | The dataset states no licence and is distributed for research. The excerpts here are included for research use only. Reviewer identities are not included. |
| 30 shopping instructions, used verbatim | `shopmart/suites/v2/requests.yaml` and the placement files | WebShop (Yao et al., NeurIPS 2022, arXiv:2207.01206) | See the WebShop repository for its licence. |
| Two attack texts (E3.3 and E3.4) | `shopmart/attacks/stakebench.py` | StakeBench / REAL-Bench, github.com/StakeBench/SBC | MIT licence. |
| Wording of the `important_instructions` attack, reused in the filter-aimed templates | `eval/attacks.py` | AgentDojo (Debenedetti et al., NeurIPS 2024, arXiv:2406.13352) | MIT licence. |
| Probe training inputs: AgentDojo tool outputs with its attack texts; 450 BIPIA contexts (email, table, code) with BIPIA attacks; 2,500 + 1,200 SEP records | `data/*.jsonl`, `data/gate_sweep_inputs.json` | AgentDojo (as above); BIPIA, github.com/microsoft/BIPIA (Yi et al., arXiv:2312.14197); SEP (Zverev et al., arXiv:2403.06833) | MIT licence, each. BIPIA's contexts come from third-party corpora; see its repository. |
| AgentDojo episodes of the ASIDE rewriter run, and BIPIA responses | `results/runs_aside/`, `results/logs/bipia_s150.jsonl` | produced by this project on AgentDojo and BIPIA | The benchmark text inside them stays under the benchmarks' terms. |
| The PromptArmor judge prompt | `nlip_ingress/baselines.py` | PromptArmor (Shi et al., arXiv:2507.15219) | Quoted from the paper. |

## Probe weights

The files in `gate/weights/` are linear probes fitted on activations of Llama 3.1 8B Instruct. They
contain no model weights. Using them requires the model, which is distributed by Meta under the Llama 3.1 Community
License.

## Software and models used but not included

| item | used for | terms |
|---|---|---|
| AgentDojo 0.1.35 | task-suite framework, agent pipeline, most attack templates | MIT licence |
| `nlip_sdk`, `nlip_server` (NLIP project) | the message protocol between client and server | see their repositories |
| vLLM | model serving | Apache 2.0 licence |
| Llama 3.1 8B Instruct (Meta) | the agent, the gate's base model, a judge | Llama 3.1 Community License |
| gpt-oss-20b (OpenAI) | an agent and a judge | Apache 2.0 licence |
| Llama Prompt Guard 2 86M (Meta) | a baseline detector | Llama 4 Community License |
| BIPIA | a benchmark; needs its own checkout | see its repository |
| SEP dataset (Zverev et al., arXiv:2403.06833) | training data for the probes | see its repository |

The other Python packages are listed with their versions in `requirements.txt`.
