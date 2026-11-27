from uketabpro import config


def test_key_falls_back_to_settings_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "settings.json")
    monkeypatch.setattr(config, "_keyring", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert config.get_api_key() == (None, "not set")
    where = config.save_api_key("sk-ant-test-1234567890")
    assert "settings file" in where
    assert config.get_api_key()[0] == "sk-ant-test-1234567890"
    assert config.mask("sk-ant-test-1234567890") == "sk-ant-...7890"
    config.save_api_key("")
    assert config.get_api_key()[0] is None


def test_env_var_used_when_nothing_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "settings.json")
    monkeypatch.setattr(config, "_keyring", lambda: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
    assert config.get_api_key() == ("sk-env", "ANTHROPIC_API_KEY environment variable")


def test_settings_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "settings.json")
    s = config.load_settings()
    s.use_llm, s.model = True, "claude-sonnet-5-5"
    config.save_settings(s)
    t = config.load_settings()
    assert t.use_llm and t.model == "claude-sonnet-5-5"
