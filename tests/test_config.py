from uketabpro import config


def test_settings_roundtrip_and_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "settings.json")
    s = config.load_settings()
    assert s.find_repeats and s.repeat_voting and s.clean_titles and not s.label_sections
    s.repeat_voting, s.instrument = False, "baritone"
    config.save_settings(s)
    t = config.load_settings()
    assert not t.repeat_voting and t.instrument == "baritone"


def test_old_settings_file_with_ai_options_still_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "settings.json")
    (tmp_path / "settings.json").write_text('{"use_llm": true, "model": "x", "api_key_in_file": "k", "sensitivity": 0.7}')
    s = config.load_settings()
    assert s.sensitivity == 0.7 and not hasattr(s, "use_llm")
