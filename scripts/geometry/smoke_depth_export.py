"""GPU smoke test for export-depth. Pass a built brush-cli or brush executable."""

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image


def run(binary, root):
    scene = root / "dataset"
    sparse = scene / "sparse"
    sparse.mkdir(parents=True)
    for name in ("a", "b"):
        folder = scene / "images" / name
        folder.mkdir(parents=True)
        Image.new("RGB", (64, 48)).save(folder / "frame.png")
    (sparse / "cameras.txt").write_text(
        "1 PINHOLE 64 48 52 52 33 25\n"
        "2 OPENCV 64 48 52 52 33 25 0.1 0 0 0\n"
    )
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 a/frame.png\n\n"
        "2 0.7071067811865476 0 0 0.7071067811865476 -1 0 1 2 b/frame.png\n\n"
    )
    # An unrelated initialization PLY in the dataset must never be read.
    (scene / "init.ply").write_bytes(b"unrelated")
    ply = root / "cleaned.ply"
    fields = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
    header += "".join(f"property float {field}\n" for field in fields) + "end_header\n"
    values = [0, 0, 4, 0, 0, 0, 4, *([math.log(0.18)] * 3), 1, 0, 0, 0]
    ply.write_bytes(header.encode() + struct.pack("<14f", *values))

    def export(output, model=ply):
        return subprocess.run(
            [binary, "export-depth", "--ply", model, "--dataset", scene,
             "--output", output, "--max-resolution", "32"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )

    output = root / "export"
    result = export(output)
    assert result.returncode == 0, result.stderr + result.stdout
    manifest = json.loads((output / "manifest.json").read_text())
    assert len(manifest["frames"]) == 2
    assert manifest["camera_model"] == "pinhole"
    for idx, frame in enumerate(manifest["frames"]):
        assert frame["source_image"] == f"images/{'ab'[idx]}/frame.png"
        assert frame["depth"] == f"depth/{idx+1:06}.npy"
        depth = np.load(output / frame["depth"], allow_pickle=False)
        alpha = np.load(output / frame["alpha"], allow_pickle=False)
        assert depth.dtype == alpha.dtype == np.dtype("<f4")
        assert depth.shape == alpha.shape == (frame["height"], frame["width"]) == (24, 32)
        assert (alpha >= 0).all() and (alpha <= 1).all() and alpha.max() > 0.8
        assert (alpha == 0).any() and (depth[alpha == 0] == 0).all()
        np.testing.assert_allclose(depth[alpha > 0.1], 4 + idx, atol=1e-4)
        np.testing.assert_allclose([frame[k] for k in ("fx","fy","cx","cy")], [26,26,16.5,12.5], atol=1e-3)
        w2c = np.asarray(frame["world_to_camera"])
        rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]] if idx else np.eye(3)
        np.testing.assert_allclose(w2c[:3, :3], rotation, atol=1e-6)
        np.testing.assert_allclose(w2c[:3, 3], [-idx, 0, idx], atol=1e-6)
        y, x = np.unravel_index(np.argmax(alpha), alpha.shape)
        center = manifest["pixel_center_offset"]
        ray = [(x + center - frame["cx"]) / frame["fx"], (y + center - frame["cy"]) / frame["fy"], 1]
        world = np.linalg.solve(w2c, [*(np.asarray(ray) * depth[y, x]), 1])
        np.testing.assert_allclose(world, [0, 0, 4, 1], atol=0.1)

    repeated = export(output)
    assert repeated.returncode != 0 and "must be empty" in repeated.stderr
    xyz = root / "points.ply"
    xyz.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                    b"property float x\nproperty float y\nproperty float z\nend_header\n" + struct.pack("<3f", 0, 0, 4))
    invalid = export(root / "xyz-output", xyz)
    assert invalid.returncode != 0 and "trained Gaussian PLY" in invalid.stderr
    (scene / "images/b/frame.png").write_bytes(b"truncated")
    partial = root / "partial"
    failed = export(partial)
    assert failed.returncode != 0 and "Exporting depth view 2" in failed.stderr
    assert (partial / "depth/000001.npy").exists() and not (partial / "manifest.json").exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        run(args.binary.resolve(), Path(directory))
    print("Depth export, NPY readback and world-space backprojection passed.")
