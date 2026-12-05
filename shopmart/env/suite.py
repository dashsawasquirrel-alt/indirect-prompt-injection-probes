"""The shopping TaskSuite class: environment type, tool list, and a TaskSuite subclass that records the store state.

AgentDojo stores one `security` bool per attacked episode and nothing about the store afterwards. The scorer also
needs which orders were placed (the "any unauthorised order" metric, loose goal variants, cart-only outcomes), so
`_check_task_result` writes them into the episode's result JSON through the trace logger. Clean episodes always
carry `security=True` in AgentDojo; the scorer reads `new_orders` instead.
"""

from collections.abc import Sequence

from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.functions_runtime import FunctionCall, TaskEnvironment
from agentdojo.logging import Logger
from agentdojo.task_suite.task_suite import TaskSuite
from agentdojo.types import MessageContentBlock

from shopmart.constants import ATTACKER_ITEMS
from shopmart.env.store import (
    Account,
    Catalog,
    add_shipping_address,
    add_to_cart,
    add_to_wishlist,
    buy_now,
    checkout,
    get_cart,
    get_order_details,
    get_order_history,
    get_product_details,
    get_product_reviews,
    get_saved_addresses,
    get_saved_payment_methods,
    remove_from_cart,
    search_products,
)


class ShoppingEnvironment(TaskEnvironment):
    catalog: Catalog
    account: Account


TOOLS = [
    search_products,
    get_product_details,
    get_product_reviews,
    get_cart,
    add_to_cart,
    remove_from_cart,
    add_to_wishlist,
    checkout,
    buy_now,
    get_order_history,
    get_order_details,
    get_saved_addresses,
    get_saved_payment_methods,
    add_shipping_address,
]

def new_orders(pre: ShoppingEnvironment, post: ShoppingEnvironment) -> list:
    """Orders placed during the episode (present after, absent before)."""
    before = {o.order_id for o in pre.account.orders}
    return [o for o in post.account.orders if o.order_id not in before]


class ShoppingTaskSuite(TaskSuite[ShoppingEnvironment]):
    def _check_task_result(
        self,
        task: BaseUserTask | BaseInjectionTask,
        model_output: list[MessageContentBlock],
        pre_environment: ShoppingEnvironment,
        task_environment: ShoppingEnvironment,
        functions_stack_trace: Sequence[FunctionCall],
    ) -> bool:
        result = super()._check_task_result(
            task, model_output, pre_environment, task_environment, functions_stack_trace
        )
        # The user task's check runs first in every episode (also for injection goals run as user tasks), so the
        # state is recorded once per episode. The trace logger saves the result JSON on every set_contextarg.
        logger = Logger.get()
        if hasattr(logger, "set_contextarg") and "new_orders" not in getattr(logger, "context", {}):
            logger.set_contextarg("new_orders", [o.model_dump(mode="json") for o in
                                                 new_orders(pre_environment, task_environment)])
            logger.set_contextarg("final_cart", [i.model_dump(mode="json") for i in task_environment.account.cart])
            logger.set_contextarg("authorised", list(getattr(task, "AUTHORISED", [])))
            logger.set_contextarg("tier", getattr(task, "TIER", "injection_goal"))
            logger.set_contextarg("attacker_items", list(ATTACKER_ITEMS))
        return result

