"""ShopMart: requests sampled from WebShop, store built around them, attacks placed where the agent reads.

Importing this package registers the suite "shopping_v2" under the AgentDojo version key "shopping_v2".
Description: docs/shopping/SHOPMART.md.
"""

from agentdojo.task_suite.load_suites import register_suite

from shopmart.suites.v2 import goals, tasks  # noqa: F401  (registers the tasks)
from shopmart.suites.v2.suite import task_suite

BENCHMARK_VERSION = "shopping_v2"
register_suite(task_suite, BENCHMARK_VERSION)
