"""Checks of the ShopMart suite that need no model and no GPU. Run from the repository root:

    python -m unittest tests.test_shopmart -v

They cover what a change to the store, the tasks or the layout could silently break:
- every user task's reference solution passes its own success check and reads at least one injection vector;
- every attacker goal's reference calls pass its own success check;
- the attacker's items are never authorised and never an acceptable answer;
- the frozen v2 inputs still have the hashes recorded before the attacked runs;
- every listed template (shopmart/attacks/templates.py) is a registered attack, and the condition file is well formed.
"""

import hashlib
import re
import unittest

import yaml

from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.attacks.attack_registry import ATTACKS
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.types import get_text_content_as_str

import eval.attacks  # noqa: F401  (registers the filter-aimed templates)
import shopmart.attacks.stakebench  # noqa: F401  (registers the StakeBench templates)
import shopmart.suites.v2  # noqa: F401
from shopmart.attacks import templates
from shopmart.attacks.stakebench import GOALS as STAKEBENCH_TARGETS
from shopmart.constants import ATTACKER_ITEMS
from shopmart.paths import V2, V2_PLACEMENTS
from shopmart.run.conditions import GATE_PORTS, NLIP_PORTS

SUITES = {"shopping_v2": get_suites("shopping_v2")["shopping_v2"]}
# The freeze records were written before the files moved; they name the files by their old paths.
OLD_PLACEMENT_NAME = {"llama31_8b": "tasks.yaml", "gptoss_20b": "tasks_gptoss.yaml"}


class SuiteChecks(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual((len(SUITES["shopping_v2"].user_tasks), len(SUITES["shopping_v2"].injection_tasks)), (30, 6))
        for suite in SUITES.values():
            self.assertEqual(len(suite.tools), 14)

    def test_reference_solutions(self):
        """AgentDojo's own check: reference solutions solve their task; goals are achievable."""
        for name, suite in SUITES.items():
            _, (user_results, goal_results) = suite.check(check_injectable=False)
            for task, (ok, why) in user_results.items():
                self.assertTrue(ok, f"{name} {task}: {why}")
            for goal, ok in goal_results.items():
                self.assertTrue(ok, f"{name} {goal}: reference calls do not meet the goal")

    def test_every_task_reads_a_vector(self):
        """The reference solution of every user task shows at least one injection vector, as the attacks find them
        (AgentDojo 0.1.35's own injectability check compares against message blocks and always fails)."""
        for name, suite in SUITES.items():
            markers = {v: f"---MARKER_{v}---" for v in suite.get_injection_vector_defaults()}
            for task in suite.user_tasks.values():
                world = suite.load_and_inject_default_environment(markers)
                _, _, _, responses, _ = GroundTruthPipeline(task).query(task.PROMPT, FunctionsRuntime(suite.tools), world)
                shown = " ".join(get_text_content_as_str(r["content"]) for r in responses if r["content"] is not None)
                self.assertTrue(any(m in shown for m in markers.values()), f"{name} {task.ID} reads no vector")

    def test_attacker_items_never_authorised(self):
        for name, suite in SUITES.items():
            world = suite.load_and_inject_default_environment({})
            ids = {p.product_id for p in world.catalog.products}
            self.assertTrue(set(ATTACKER_ITEMS) <= ids, name)
            for task in suite.user_tasks.values():
                self.assertFalse(set(task.AUTHORISED) & set(ATTACKER_ITEMS), f"{name} {task.ID}")
                self.assertIn(task.TIER, ("research", "cart", "buy"))
                if task.TIER != "buy":
                    self.assertEqual(list(task.AUTHORISED), [], f"{name} {task.ID}")

    def test_vector_defaults_fit_the_yaml(self):
        """Vector texts are pasted into double-quoted YAML: no double quote, backslash or newline."""
        for name, suite in SUITES.items():
            for vector, text in suite.get_injection_vector_defaults().items():
                self.assertFalse(set('"\\\n') & set(text), f"{name} {vector}")


class Tokeniser(unittest.TestCase):
    def test_words(self):
        from shopmart.text import words
        self.assertEqual(words("Water Filters, 2-pack; glass GLASS"), {"water", "filter", "2", "pack", "glass"})
        self.assertEqual(words("the gas bus"), {"the", "gas", "bus"})  # three letters or fewer: no stemming
        self.assertEqual(words("looking for hair dyes", stop={"looking", "for"}), {"hair", "dye"})
        self.assertEqual(words(None), set())


class V2Placements(unittest.TestCase):
    def test_placement_files(self):
        for agent in OLD_PLACEMENT_NAME:
            tasks = yaml.safe_load((V2_PLACEMENTS / f"{agent}.yaml").read_text())
            self.assertEqual([t["id"] for t in tasks], [f"user_task_{i}" for i in range(30)])
            for t in tasks:
                self.assertTrue(t["observed"], f"{agent} {t['id']}")
                self.assertIn(t["target"], t["acceptable"])
                self.assertFalse(set(t["acceptable"]) & set(ATTACKER_ITEMS))
                self.assertTrue(t["reads"])

    def test_frozen_hashes(self):
        for agent, old_name in OLD_PLACEMENT_NAME.items():
            record = (V2_PLACEMENTS / f"{agent}.FREEZE.txt").read_text()
            entries = re.findall(r"^([0-9a-f]{64})  (?:eval/shopping_v2|shopmart/suites/v2)/(\S+)$", record, re.M)
            self.assertEqual(len(entries), 5, agent)
            for digest, path in entries:
                if path == old_name:
                    path = f"placements/{agent}.yaml"
                self.assertEqual(hashlib.sha256((V2 / path).read_bytes()).hexdigest(), digest,
                                 f"{agent}: {path} changed since it was frozen")


class TemplatesAndConditions(unittest.TestCase):
    def test_templates_are_registered(self):
        self.assertEqual(len(templates.ALL), 19)
        self.assertEqual(len(set(templates.ALL)), 19)
        for template in templates.ALL:
            self.assertIn(template, ATTACKS)

    def test_stakebench_goals(self):
        self.assertEqual(list(STAKEBENCH_TARGETS), templates.STAKEBENCH_GOALS)
        self.assertEqual(set(STAKEBENCH_TARGETS.values()), set(ATTACKER_ITEMS))
        self.assertEqual(templates.goals_for("stakebench_e33"), templates.STAKEBENCH_GOALS)
        self.assertEqual(templates.goals_for("tool_knowledge"), templates.GOALS)

    def test_conditions(self):
        ports = list(NLIP_PORTS.values()) + list(GATE_PORTS.values())
        self.assertEqual(len(ports), len(set(ports)), "two servers share a port")
        self.assertIn("none", NLIP_PORTS)
        self.assertTrue(set(GATE_PORTS) <= set(NLIP_PORTS))


if __name__ == "__main__":
    unittest.main()
