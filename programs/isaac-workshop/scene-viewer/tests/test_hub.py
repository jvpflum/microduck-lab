"""The hub's door rules and its Blender step, without a rig."""
import importlib.util
import json
import os
import sys

import pytest

RIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rig")


@pytest.fixture
def hub(tmp_path, monkeypatch):
    cfg = tmp_path / "scenes.json"
    cfg.write_text(json.dumps({"hub": {"host": "192.0.2.1", "work": str(tmp_path / "work"), "names": ["rig.example"]}}))
    monkeypatch.setattr(sys, "argv", ["hub.py", "--config", str(cfg)])
    spec = importlib.util.spec_from_file_location("hub_under_test", os.path.join(RIG, "hub.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_only_the_hubs_own_page_may_act(hub):
    ours = {"host": "192.0.2.1:8210", "origin": "http://192.0.2.1:8210"}
    assert hub.same_site(ours, True)
    assert hub.same_site({"host": "rig.example:8210"}, True)  # curl sends no Origin
    assert not hub.same_site(dict(ours, origin="https://evil.example"), True)
    assert not hub.same_site(dict(ours, origin="null"), True)
    assert not hub.same_site({"host": "evil.example:8210"}, False)  # DNS rebinding, even for reading


def test_a_failed_export_is_not_cached(hub, tmp_path, monkeypatch):
    blend = tmp_path / "a.blend"
    blend.write_bytes(b"x")
    monkeypatch.setattr(hub, "BLENDER", str(blend))
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        open(cmd[-1], "w").close()
        return type("R", (), {"stdout": "USD_EXPORT_OK" if len(calls) > 1 else "crash", "stderr": ""})()

    monkeypatch.setattr(hub.subprocess, "run", run)
    with pytest.raises(RuntimeError):
        hub.blend_to_usd(str(blend))
    out = hub.blend_to_usd(str(blend))
    assert os.path.isfile(out) and len(calls) == 2
    assert hub.blend_to_usd(str(blend)) == out and len(calls) == 2  # cached now
    assert "--disable-autoexec" in calls[0]  # scripts inside a .blend never run
