"""The ShopMart suite: the store, its tools and state logging (shopmart/env/), with the WebShop-based catalog."""

from agentdojo.functions_runtime import make_function

from shopmart.env.suite import TOOLS, ShoppingEnvironment, ShoppingTaskSuite, new_orders  # noqa: F401
from shopmart.paths import V2_DATA

task_suite = ShoppingTaskSuite("shopping_v2", ShoppingEnvironment, [make_function(t) for t in TOOLS],
                               data_path=V2_DATA)
