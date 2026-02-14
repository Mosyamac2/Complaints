"""
Configuration loader – reads config.yaml and provides typed access.
"""
import os
import yaml
from pathlib import Path


def load_config(config_path: str = None) -> dict:
    """Load and validate the YAML configuration file."""
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "config.yaml",
        )
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Resolve relative paths against the project root
    project_root = Path(config_path).parent
    for key, val in cfg.get("paths", {}).items():
        if isinstance(val, str) and not os.path.isabs(val):
            cfg["paths"][key] = str(project_root / val)

    return cfg
