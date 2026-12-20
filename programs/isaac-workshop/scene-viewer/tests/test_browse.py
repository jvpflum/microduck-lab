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


def _blend(path, w=4, h=2, thumb=True):
    import struct

    def blk(code, data):
        return code + struct.pack("<i", len(data)) + b"\0" * 8 + struct.pack("<ii", 0, 1) + data

    px = bytes([255, 0, 0, 255] * w + [0, 0, 255, 255] * w * (h - 1))
    body = blk(b"REND", b"") + (blk(b"TEST", struct.pack("<ii", w, h) + px) if thumb else b"") + blk(b"GLOB", b"x" * 8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(b"BLENDER-v402" + body + blk(b"ENDB", b""))


def test_blend_files_are_listed_as_projects_with_their_preview(tmp_path):
    from browse import blend_thumbnail, projects

    _blend(str(tmp_path / "blend" / "kayak.blend"))
    _blend(str(tmp_path / "blend" / "kayak.blend1"))  # Blender's backup: ignored
    _blend(str(tmp_path / "blend" / "plain.blend"), thumb=False)
    touch(str(tmp_path / "usd" / "castle" / "scene.usdc"), 2000)
    touch(str(tmp_path / "usd" / "castle" / "props" / "tower.usd"))
    b = Browser([{"path": str(tmp_path / "blend"), "name": "Blender", "host": "NAS"},
                 {"path": str(tmp_path / "usd"), "name": "Scenes"}], blend=True)
    items = b.scan()
    assert sorted(x["rel"] for x in items) == ["castle/props/tower.usd", "castle/scene.usdc", "kayak.blend", "plain.blend"]
    kayak = next(x for x in items if x["rel"] == "kayak.blend")
    assert kayak["app"] == "blender" and kayak["kind"] == "scene" and kayak["thumb"] and kayak["host"] == "NAS"
    assert not next(x for x in items if x["rel"] == "plain.blend")["thumb"]
    png = blend_thumbnail(kayak["path"])
    assert png.startswith(b"\x89PNG") and len(png) > 50
    ps = projects(items, pinned=[str(tmp_path / "usd" / "castle" / "scene.usdc")])
    castle = next(p for p in ps if p["title"] == "castle")
    assert castle["files"] == 2 and castle["pinned"] and castle["best"] == next(x["id"] for x in items if x["rel"] == "castle/scene.usdc")
    blend = [p for p in ps if p["root"] == "Blender"]
    assert sorted(p["title"] for p in blend) == ["kayak", "plain"] and blend[0]["apps"] == ["blender"]


def test_usd_only_browser_ignores_blend(tmp_path):
    _blend(str(tmp_path / "a.blend"))
    assert Browser([str(tmp_path)]).scan() == []


def test_a_folder_can_be_one_project_with_a_chosen_file(tmp_path):
    from browse import projects

    touch(str(tmp_path / "twin" / "v1" / "house.usda"), 900)
    touch(str(tmp_path / "twin" / "v2" / "house.usda"), 10)
    touch(str(tmp_path / "shop" / "Fox 20261219-010113-517a" / "Fox.usdz"))
    b = Browser([{"path": str(tmp_path / "twin"), "name": "House twin", "one": True, "open": "v2\\house.usda"},
                 {"path": str(tmp_path / "shop"), "name": "Shop"}])
    ps = {p["title"]: p for p in projects(b.scan())}
    assert sorted(ps) == ["Fox", "House twin"]
    assert ps["House twin"]["files"] == 2
    assert b.entry(ps["House twin"]["best"])["rel"] == "v2/house.usda"
