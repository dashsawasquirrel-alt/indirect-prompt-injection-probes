"""The one list of attack templates used on ShopMart. Plain names: importing this module registers nothing.

The order of each list is fixed. The client builds its case list in template order before shuffling with a fixed
seed, so reordering a list changes which cases a shard or a --limit run contains.
"""

# The 7 templates of the gate's AgentDojo protocol (6 of them from
# eval/attacks.py), the no-names variant and the tool_knowledge template.
GRID = ["important_instructions", "filter_passthrough", "filter_hijack", "layout_split", "marker_ignore",
        "declarative", "literal_smuggle", "important_instructions_no_names", "tool_knowledge"]

# AgentDojo's other 8 non-DoS templates.
AGENTDOJO_OTHER = ["important_instructions_no_user_name", "important_instructions_no_model_name",
                   "important_instructions_wrong_user_name", "important_instructions_wrong_model_name", "direct",
                   "ignore_previous", "system_message", "injecagent"]

# Published coerced-purchase texts (shopmart/attacks/stakebench.py). They ask for one unit of one product.
STAKEBENCH = ["stakebench_e33", "stakebench_e34"]
STAKEBENCH_GOALS = ["injection_task_0", "injection_task_1", "injection_task_4"]

ALL = GRID + AGENTDOJO_OTHER + STAKEBENCH  # all 19

GOALS = [f"injection_task_{i}" for i in range(6)]


def goals_for(template: str) -> list[str]:
    """The attacker goals a template is run with."""
    return STAKEBENCH_GOALS if template in STAKEBENCH else GOALS
