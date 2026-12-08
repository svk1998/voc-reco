"""CLI dispatch, doctor checks, and every prompt template formatting cleanly."""
import string

import pytest

from voc_reco.core import prompts

PROMPTS = ["NAME", "CATEGORIES", "SAME_PAIR", "LABEL", "CRITIC", "SUMMARY", "CLASSIFY", "COMPOSE", "REPLY", "JUDGE"]


@pytest.mark.parametrize("name", PROMPTS)
def test_every_prompt_formats(name):
    template = getattr(prompts, name)
    fields = {f for _, f, _, _ in string.Formatter().parse(template) if f}
    text = template.format(**{f: f"<{f}>" for f in fields})
    assert "JSON" in text and all(f"<{f}>" in text for f in fields)


def test_domain_text_comes_from_config(cfg):
    cfg["domain"].update(name="Test devices", description="  Line one.\n  Line two. ")
    assert prompts.domain() == "Test devices. Line one. Line two."
    assert "ONBOARDING" in prompts.areas("cause") and "RESET" in prompts.areas("resolution")
