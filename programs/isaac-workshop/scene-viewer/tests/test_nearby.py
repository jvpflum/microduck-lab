"""Copying a scene off a network share, with a plain folder standing in for the share."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rig"))
import nearby  # noqa: E402


def test_network_paths():
    assert nearby.is_network(r"\\nas\share\a.usd") and nearby.is_network("//nas/share/a.usd")
    assert not nearby.is_network(r"C:\scenes\a.usd")
    assert nearby.local_path(r"\\nas\share\3D Models\a.usd", "c") == os.path.join("c", "nas", "share", "3D Models", "a.usd")


def test_copies_the_scene_and_what_it_uses(tmp_path, monkeypatch):
    share, cache = tmp_path / "share", tmp_path / "cache"
    (share / "textures").mkdir(parents=True)
    scene, tex = share / "a.usd", share / "textures" / "t.png"
    scene.write_text("scene")
    tex.write_text("one")
    monkeypatch.setattr(nearby, "is_network", lambda p: str(p).startswith(str(share)))
    monkeypatch.setattr(nearby, "KEEP_FREE", 0)
    near = nearby.bring_near(str(scene), str(cache), lambda p: [str(tex), str(share / "missing.png")])
    copy = os.path.join(os.path.dirname(near), "textures", "t.png")
    assert near != str(scene) and open(near).read() == "scene" and open(copy).read() == "one"
    tex.write_text("changed")
    nearby.bring_near(str(scene), str(cache), lambda p: [str(tex)])
    assert open(copy).read() == "changed" and tex.read_text() == "changed"


def test_too_big_opens_the_original(tmp_path, monkeypatch):
    f = tmp_path / "a.usd"
    f.write_text("scene")
    monkeypatch.setattr(nearby, "is_network", lambda p: True)
    monkeypatch.setattr(nearby, "MAX_CACHE", 1)
    assert nearby.bring_near(str(f), str(tmp_path / "cache"), lambda p: []) == str(f)
