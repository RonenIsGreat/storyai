"""Unit tests for storyai.config (Config.load validation)."""

import copy

import pytest
import yaml

from storyai.config import Config, ConfigError

VALID = {
    "premise": "A lighthouse keeper discovers the light holds back something old.",
    "genre": "literary fantasy",
    "tone": "atmospheric",
    "audience": "adult readers",
    "num_books": 3,
    "book_length": {
        "target_words": 72000,
        "chapters": {"min": 24, "max": 24},
        "chapter_words": {"min": 1500, "typical": 3000, "max": 6000},
    },
    "pov": "third person limited",
    "llm_model_path": "C:/AI/Models/gemma-4-12B-it-Q6_K.gguf",
}


def write_config(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_valid_config_loads_and_round_trips(tmp_path):
    path = write_config(tmp_path, dict(VALID, avoid_phrases=["suddenly"]))
    cfg = Config.load(path)

    assert isinstance(cfg, Config)
    assert cfg.premise == VALID["premise"]
    assert cfg.genre == VALID["genre"]
    assert cfg.tone == VALID["tone"]
    assert cfg.audience == VALID["audience"]
    assert cfg.num_books == 3
    assert cfg.chapters_per_book == 24
    assert cfg.words_per_chapter == 3000
    assert cfg.pov == VALID["pov"]
    assert cfg.llm_model_path == VALID["llm_model_path"]
    assert cfg.llm_context_size == 12288
    assert cfg.llm_gpu_layers == -1
    assert cfg.avoid_phrases == ("suddenly",)
    assert cfg.total_chapters == 72

    # Round-trip: dump back to YAML and reload; all fields survive.
    out = tmp_path / "roundtrip.yaml"
    cfg.dump(out)
    cfg2 = Config.load(out)
    assert cfg2 == cfg
    assert cfg2.avoid_phrases == ("suddenly",)


def test_avoid_phrases_defaults_to_empty(tmp_path):
    cfg = Config.load(write_config(tmp_path, VALID))
    assert cfg.avoid_phrases == ()


def test_llm_context_size_can_be_configured(tmp_path):
    cfg = Config.load(write_config(tmp_path, dict(VALID, llm_context_size=16384)))
    assert cfg.llm_context_size == 16384


def test_llm_gpu_layers_can_be_configured(tmp_path):
    cfg = Config.load(write_config(tmp_path, dict(VALID, llm_gpu_layers=24)))
    assert cfg.llm_gpu_layers == 24


@pytest.mark.parametrize("value", [0, 1023, "12288", True])
def test_invalid_llm_context_size_rejected(tmp_path, value):
    with pytest.raises(ConfigError, match="llm_context_size"):
        Config.load(write_config(tmp_path, dict(VALID, llm_context_size=value)))


def test_removed_tts_engine_setting_rejected(tmp_path):
    data = dict(VALID, tts_engine="legacy")
    with pytest.raises(ConfigError, match="tts_engine.*no longer supported"):
        Config.load(write_config(tmp_path, data))


def test_missing_required_key_rejected(tmp_path):
    data = copy.deepcopy(VALID)
    del data["llm_model_path"]
    with pytest.raises(ConfigError, match="llm_model_path"):
        Config.load(write_config(tmp_path, data))


@pytest.mark.parametrize("key", ["num_books"])
@pytest.mark.parametrize("value", [0, -1, "three", 2.5, True])
def test_non_positive_counts_rejected(tmp_path, key, value):
    data = dict(VALID, **{key: value})
    with pytest.raises(ConfigError, match=key):
        Config.load(write_config(tmp_path, data))


@pytest.mark.parametrize("model_path", ["model.bin", "", "not-a-gguf"])
def test_bad_llm_model_path_rejected(tmp_path, model_path):
    data = dict(VALID, llm_model_path=model_path)
    with pytest.raises(ConfigError, match="llm_model_path"):
        Config.load(write_config(tmp_path, data))


@pytest.mark.parametrize("value", [-2, "all", 2.5, True])
def test_bad_llm_gpu_layers_rejected(tmp_path, value):
    data = dict(VALID, llm_gpu_layers=value)
    with pytest.raises(ConfigError, match="llm_gpu_layers"):
        Config.load(write_config(tmp_path, data))


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        Config.load(tmp_path / "nope.yaml")


# --- T-VF-013 tests ---


def test_load_invalid_yaml_raises_config_error(tmp_path):
    """Syntactically invalid YAML raises ConfigError (not a yaml exception)."""
    path = tmp_path / "config.yaml"
    path.write_text("premise: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        Config.load(path)


def test_load_non_dict_root_raises_config_error(tmp_path):
    """A YAML root that is a list (not a mapping) raises ConfigError."""
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(["just", "a", "list"]), encoding="utf-8")
    with pytest.raises(ConfigError, match="config root must be a mapping"):
        Config.load(path)


def test_load_blank_required_string_raises_config_error(tmp_path):
    """A blank required string key (premise: '') raises ConfigError."""
    data = dict(VALID, premise="")
    with pytest.raises(ConfigError, match="must be a non-empty string"):
        Config.load(write_config(tmp_path, data))


def test_load_bad_avoid_phrases_raises_config_error(tmp_path):
    """avoid_phrases that is not a list of strings raises ConfigError."""
    data = dict(VALID, avoid_phrases="not-a-list")
    with pytest.raises(ConfigError, match="must be a list of strings"):
        Config.load(write_config(tmp_path, data))
