"""The defence conditions (conditions.yaml), for the client and for the launcher.

    python -m shopmart.run.conditions --bash     prints bash array declarations for the launcher to eval
"""

import sys
from pathlib import Path

import yaml

CONDITIONS: dict[str, dict] = yaml.safe_load((Path(__file__).with_name("conditions.yaml")).read_text())
NLIP_PORTS = {name: c["nlip_port"] for name, c in CONDITIONS.items()}
GATE_PORTS = {name: c["gate_port"] for name, c in CONDITIONS.items() if "gate_port" in c}


def bash() -> str:
    def array(name: str, ports: dict[str, int]) -> str:
        return f"declare -A {name}=(" + " ".join(f"[{k}]={v}" for k, v in ports.items()) + ")"
    return array("NLIP_PORT", NLIP_PORTS) + "\n" + array("GATE_PORT", GATE_PORTS)


if __name__ == "__main__":
    if sys.argv[1:] != ["--bash"]:
        sys.exit(__doc__)
    print(bash())
