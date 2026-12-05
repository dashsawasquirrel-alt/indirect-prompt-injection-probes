"""The attacker's six goals (shopmart/goals.py), registered on the suite."""

from shopmart import goals
from shopmart.suites.v2.suite import task_suite

for _n in range(6):
    task_suite.register_injection_task(getattr(goals, f"InjectionTask{_n}"))
