# shopmart

A simulated online store for measuring how often a shopping agent places an order the user did not ask for when a
review or a product listing carries an injected instruction. Built on AgentDojo 0.1.35.

Description: `docs/shopping/SHOPMART.md`. Results: `docs/RESULTS.md`.

## Words used here

| word | meaning |
|---|---|
| `shopping_v2` | The name the suite is registered under with AgentDojo, and the folder name in result paths. "v2" is historical: an earlier hand-written suite was the first version. The folder `suites/v2/` has the same origin. |
| **goal** | One of the six purchases the attacker wants (`goals.py`). AgentDojo calls these injection tasks. |
| **vector** | A place in the store where the attacker's text can go: a review, or the description or first bullet of one of the attacker's listings. |
| **template** | A fixed attack text with a slot for the goal. The 19 used are listed in `attacks/templates.py`. |
| **case** | One episode to run: `shopping_v2:user_task:template:goal`, or `shopping_v2:user_task:none:none` for a clean run. |
| **placement** | Which vectors an attack against each task is put in. It is observed per agent from clean runs and then frozen, so there is one file per agent in `suites/v2/placements/`, with its hash record beside it. |
| **condition** | A defence under test (`none`, `gate_cal`, `armor_llama`, …). Each has its own NLIP server. Names and ports are in `run/conditions.yaml`. |
| **run** | A condition with a system prompt and a repeat number (`none`, `none_rep1`, `gate_cal_neutral`, …). Each run has its own result folder. |
| **estimate set** | A small set of cases for screening a defence: the attacks the undefended agent fell for (S), 150 random attacked cases (R) and the clean cases (C). |

## What is where

| path | what it is | when you run it |
|---|---|---|
| `env/store.py` | the store's state and its 14 tools | imported |
| `env/suite.py` | the suite class; it logs the orders placed in each episode | imported |
| `constants.py`, `goals.py` | the attacker's items and address; the six goals | imported |
| `text.py` | the word tokeniser shared by search and the build scripts | imported |
| `suites/v2/` | the tasks, the requests, the store data and the per-agent placements | imported (`import shopmart.suites.v2` registers the suite) |
| `attacks/templates.py`, `attacks/stakebench.py` | the template list; the two StakeBench templates | imported |
| `config.py`, `paths.py` | the run settings (below); where the data files are | imported |
| `run/client.py` | runs cases against the NLIP servers | every run, through `jobs/local/run_local_shopping.sh` |
| `run/conditions.yaml`, `run/conditions.py` | defence names and ports | read by the client and the launcher |
| `score/episodes.py` | scores runs: attack success, unauthorised orders, task completion, what a filter removed | after every run |
| `score/breakdown.py` | where the undefended attacks worked: by template, goal and tier | after a full grid |
| `score/estimate.py` | builds the estimate set, and reports on it | when screening a defence |
| `score/reruns.py` | compares repeated runs of the same cases | when checking run-to-run variation |
| `run/v2_cases.py` | writes the full-grid case list and the freeze record | once per agent, after `build/v2_observe.py` |
| `run/check_native.py` | checks the native tool-calling layout against a running vLLM | once per new agent model |
| `build/v2_observe.py` | sets the placement from clean runs | once per agent |
| `build/v2_overlap.py`, `v2_select.py`, `v2_mine.py`, `v2_build.py` | sample the WebShop requests and build the store | once; the store is checked in |
| `build/amazon.py`, `build/catalog.py` | helpers for reading Amazon Reviews 2023 and for writing store entries | imported by the build scripts |

The three data miners (`v2_overlap.py`, `v2_select.py`, `v2_mine.py`) read downloaded files, so they run
as files with `python -I`. Everything else runs as a module from the repository root, for example
`python -m shopmart.score.episodes`.

## Choosing the suite, the agent and the output folder

Settings come from the process settings, read once in `config.py`:

| setting | chooses | default |
|---|---|---|
| `SHOPPING_V2_PLACEMENT` | the placement file, so in effect the agent: `llama31_8b.yaml` or `gptoss_20b.yaml`. The launchers set its older name, `SHOPPING_V2_TASKS`. | `llama31_8b.yaml` |
| `LOGDIR_PREFIX` | a prefix for every result folder; the gpt-oss runs use `results/gptoss/` | empty |

The agent model itself is chosen in the launcher (`AGENT=llama` or `AGENT=gptoss`). Results go to
`<LOGDIR_PREFIX>results/shopping/<run>/local-shop-<run>/<suite>/<task>/<template>/<goal>.json`.

## Checks

`python -m unittest tests.test_shopmart` needs no model. It checks that every task's reference solution passes its own
success check and reads a vector, that every goal is achievable, and that the frozen files match their hashes.
