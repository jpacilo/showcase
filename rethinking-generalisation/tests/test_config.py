from scripts.config import apply, links, load_config, ROOT

cfg = load_config()


def test_config_has_every_field():
    for v in [cfg["author"], cfg["github"]["user"], cfg["github"]["repo"], cfg["huggingface"]["user"], cfg["huggingface"]["space"]]:
        assert v


def test_files_match_config():
    for f in ["README.md", "index.html"]:
        text = (ROOT / f).read_text()
        assert apply(text, cfg) == text, f"{f}: run python -m scripts.config"


def test_page_links_repo_and_readme_links_space():
    L = links(cfg)
    assert L["github"] in (ROOT / "index.html").read_text()
    assert L["space"] in (ROOT / "README.md").read_text()
