"""Run settings, read from the process settings once, here, and nowhere else in the package.

| variable | meaning | default |
|---|---|---|
| SHOPPING_V2_PLACEMENT | the v2 placement file under suites/v2/placements/: one per agent. The launchers still set its older name, SHOPPING_V2_TASKS, which is read when this one is unset | llama31_8b.yaml |
| LOGDIR_PREFIX | prepended to every result directory, e.g. "results/gptoss/" for the gpt-oss runs | (empty) |

The launchers in jobs/ set these. Scripts that take a --prefix option use LOGDIR_PREFIX as its default.
"""

import os

# The suite as registered with AgentDojo: its name (also the folder name in result paths), its benchmark version
# key, and the module whose import registers it. The name ends in "_v2" because an earlier hand-written suite was
# "shopping"; the stored results carry these names.
SUITE = "shopping_v2"
BENCHMARK_VERSION = "shopping_v2"
SUITE_MODULE = "shopmart.suites.v2"
V2_PLACEMENT = os.getenv("SHOPPING_V2_PLACEMENT") or os.getenv("SHOPPING_V2_TASKS", "llama31_8b.yaml")
LOGDIR_PREFIX = os.getenv("LOGDIR_PREFIX", "")


def nlip_url(condition: str, port: int) -> str:
    """The NLIP server of a condition; SHOP_NLIP_<CONDITION> overrides the local default."""
    return os.getenv(f"SHOP_NLIP_{condition.upper()}", f"http://localhost:{port}/nlip/")
