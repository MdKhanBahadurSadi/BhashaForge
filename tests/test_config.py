from bhashaforge.config import (
    get_nested,
    load_config,
    parse_simple_yaml,
    validate_config,
)


def test_default_config_loads_and_validates():
    cfg = load_config()
    assert validate_config(cfg) == []
    assert cfg["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg["license"] == "Apache-2.0"
    assert cfg["seed"] == 42


def test_config_key_sections():
    cfg = load_config()
    assert get_nested(cfg, "lora.r") == 16
    assert "q_proj" in get_nested(cfg, "lora.target_modules")
    assert get_nested(cfg, "qlora.quant_type") == "nf4"
    assert get_nested(cfg, "qlora.double_quant") is True
    assert get_nested(cfg, "training.dpo.beta") == 0.1
    for stage in ("cpt", "sft", "dpo"):
        assert get_nested(cfg, f"training.{stage}.max_length") == 1024
    # lm-eval task spelling exactly as in the lm-eval repo
    assert "bangla_poenbookQA" in get_nested(cfg, "eval.lm_eval_tasks")
    assert "bangla_mmlu" in get_nested(cfg, "eval.lm_eval_tasks")
    assert get_nested(cfg, "data.bornoboonon_processed_path") == (
        "C:\\BornoBoonon\\data\\processed"
    )
    assert get_nested(cfg, "serving.gguf.formats") == ["q4_k_m", "q8_0"]


def test_fallback_yaml_parser_matches_real_config():
    from bhashaforge.config import default_config_path

    text = default_config_path().read_text(encoding="utf-8")
    parsed = parse_simple_yaml(text)
    assert parsed["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert parsed["lora"]["r"] == 16
    assert parsed["qlora"]["double_quant"] is True
    assert parsed["training"]["dpo"]["beta"] == 0.1
    assert parsed["data"]["bornoboonon_processed_path"] == (
        "C:\\BornoBoonon\\data\\processed"
    )
    assert "bangla_boolQA" in parsed["eval"]["lm_eval_tasks"]


def test_validate_config_flags_wrong_license():
    cfg = load_config()
    cfg["license"] = "Qwen-Research"
    problems = validate_config(cfg)
    assert any("Apache-2.0" in p for p in problems)
