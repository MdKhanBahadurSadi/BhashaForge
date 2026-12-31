"""YAML config loading for BhashaForge.

Uses PyYAML when available (it is in requirements.txt). If PyYAML is
missing, a small fallback parser handles the subset of YAML used by
``configs/default.yaml`` (nested mappings, inline/flow lists, block
lists, scalars, comments) so demo mode still runs on stdlib alone.
The fallback is intentionally limited: anchors, multiline strings and
other advanced YAML features raise a clear error instead of guessing.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

try:  # PyYAML is a declared dependency, but demo mode must not hard-fail.
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - exercised via parse_simple_yaml tests
    yaml = None  # type: ignore


def default_config_path() -> Path:
    """Locate ``configs/default.yaml`` relative to the repo root."""
    # src/bhashaforge/config.py -> repo root is three levels up.
    return Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config file and return it as a plain dict."""
    cfg_path = Path(path) if path is not None else default_config_path()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text)
    else:
        data = parse_simple_yaml(text)
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping, got {type(data).__name__}")
    return data


def get_nested(config: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Return ``config['a']['b']`` for ``dotted_key='a.b'`` or ``default``."""
    node: Any = config
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def validate_config(config: dict[str, Any]) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    problems: list[str] = []
    if not config.get("base_model"):
        problems.append("base_model is missing")
    if config.get("license") != "Apache-2.0":
        problems.append(
            "license should be Apache-2.0 for the chosen base model "
            f"(got {config.get('license')!r}); note Qwen2.5-3B-Instruct is "
            "Qwen Research / non-commercial, not Apache-2.0"
        )
    lora = config.get("lora") or {}
    if not isinstance(lora.get("r"), int) or lora.get("r", 0) <= 0:
        problems.append("lora.r must be a positive integer")
    if not lora.get("target_modules"):
        problems.append("lora.target_modules must be a non-empty list")
    qlora = config.get("qlora") or {}
    if qlora.get("quant_type") not in ("nf4", "fp4"):
        problems.append("qlora.quant_type must be 'nf4' or 'fp4'")
    training = config.get("training") or {}
    for stage in ("cpt", "sft", "dpo"):
        stage_cfg = training.get(stage) or {}
        for key in ("learning_rate", "epochs", "per_device_batch_size",
                    "grad_accum", "max_length"):
            if key not in stage_cfg:
                problems.append(f"training.{stage}.{key} is missing")
    if "beta" not in (training.get("dpo") or {}):
        problems.append("training.dpo.beta is missing")
    if not get_nested(config, "eval.lm_eval_tasks"):
        problems.append("eval.lm_eval_tasks must be a non-empty list")
    if not isinstance(config.get("seed"), int):
        problems.append("seed must be an integer")
    return problems


# --------------------------------------------------------------------------
# Minimal YAML fallback parser (subset only, stdlib only)
# --------------------------------------------------------------------------

def _strip_comment(line: str) -> str:
    in_single = in_double = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or line[i - 1] in " \t":
                return line[:i].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str) -> Any:
    raw = raw.strip()
    if raw == "" or raw in ("null", "~", "Null", "NULL"):
        return None
    if raw in ("true", "True"):
        return True
    if raw in ("false", "False"):
        return False
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        body = raw[1:-1]
        if raw[0] == '"':
            body = body.replace("\\\\", "\\").replace('\\"', '"')
        return body
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if raw[0] in "|>&*!":
        raise ValueError(
            f"Unsupported YAML feature in fallback parser: {raw!r}. "
            "Install pyyaml (see requirements.txt) for full YAML support."
        )
    return raw


def parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse the YAML subset used by configs/default.yaml (no PyYAML)."""
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        if "\t" in raw_line[: len(raw_line) - len(raw_line.lstrip())]:
            raise ValueError("Tabs in indentation are not supported; install pyyaml.")
        stripped = _strip_comment(raw_line)
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        lines.append((indent, stripped.strip()))

    pos = 0

    def parse_block(indent: int) -> Any:
        nonlocal pos
        if pos >= len(lines):
            return None
        if lines[pos][1].startswith("- "):
            items: list[Any] = []
            while pos < len(lines) and lines[pos][0] == indent and lines[pos][1].startswith("- "):
                items.append(_parse_scalar(lines[pos][1][2:]))
                pos += 1
            return items
        mapping: dict[str, Any] = {}
        while pos < len(lines) and lines[pos][0] == indent:
            content = lines[pos][1]
            match = re.match(r"^([^:]+):\s*(.*)$", content)
            if not match:
                raise ValueError(f"Cannot parse YAML line: {content!r}; install pyyaml.")
            key, value = match.group(1).strip(), match.group(2).strip()
            pos += 1
            if value == "":
                if pos < len(lines) and lines[pos][0] > indent:
                    mapping[key] = parse_block(lines[pos][0])
                else:
                    mapping[key] = None
            else:
                mapping[key] = _parse_scalar(value)
        return mapping

    result = parse_block(lines[0][0]) if lines else {}
    if not isinstance(result, dict):
        raise ValueError("Config root must be a mapping")
    return result
