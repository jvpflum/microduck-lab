import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rig"))
from browse import Browser, frame_bounds  # noqa: E402


def touch(p, size=10):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(b"x" * size)


def test_scan_finds_usd_skips_noise_and_hides_paths(tmp_path):
    root = tmp_path / "mdhalloween"
    touch(str(root / "scene.usdc"), 2000)
    touch(str(root / "props" / "pumpkin.usd"))
    touch(str(root / "textures" / "not_me.usda"))
    touch(str(root / ".thumbs" / "256x256" / "scene.usdc.png"))
    touch(str(root / "notes.txt"))
    b = Browser([{"path": str(root), "name": "Halloween"}])
    items = b.scan()
    rels = [x["rel"] for x in items]
    assert rels == ["scene.usdc", "props/pumpkin.usd"]  # scenes first
    assert items[0]["kind"] == "scene" and items[1]["kind"] == "asset"
    assert items[0]["thumb"] is True
    assert items[0]["title"] == "Halloween \u00b7 scene" and items[1]["title"] == "pumpkin"
    listing = b.listing()
    assert all("path" not in x for x in listing)
    assert b.path(items[0]["id"]).endswith("scene.usdc")
    assert b.path("../../etc/passwd") is None


def test_layers_and_libraries_are_not_scenes(tmp_path):
    touch(str(tmp_path / "halloween" / "workshop.usda"))
    touch(str(tmp_path / "Scenes" / "Layers" / "workshop_layout.usda"))
    touch(str(tmp_path / "nv-assets" / "Sofa.usd"))
    kinds = {x["rel"]: x["kind"] for x in Browser([str(tmp_path)], skip=["NV-Assets"]).scan()}
    assert kinds == {"halloween/workshop.usda": "scene", "Scenes/Layers/workshop_layout.usda": "asset"}


def test_missing_root_is_ignored(tmp_path):
    assert Browser([str(tmp_path / "nope")]).scan() == []


def test_frame_bounds_sees_whole_scene_from_front_left():
    fb = frame_bounds([-2, -1, 0], [2, 1, 1])
    eye, tgt = fb["eye"], fb["tgt"]
    assert eye[1] < -1 and eye[0] < 0 and eye[2] > 1  # in front (-Y), to the left, above
    r = 0.5 * math.sqrt(16 + 4 + 1)
    assert math.dist(eye, tgt) > r * 1.5
    assert 0 < fb["near"] < 0.01 and fb["far"] > 20 and fb["speed"] > 0


def test_frame_bounds_y_up_maps_height_to_z():
    fb = frame_bounds([-1, 0, -1], [1, 5, 1], z_up=False)  # 5 tall in Y
    assert fb["tgt"][2] > 1.5  # centre height lands on rig Z
