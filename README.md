# Brush

<video src=https://github.com/user-attachments/assets/5756967a-846c-44cf-bde9-3ca4c86f1a4d>A video showing various Brush features and scenes</video>

<p align="center">
  <i>
    Massive thanks to <a href="https://www.youtube.com/@gradeeterna">@GradeEterna</a> for the beautiful scenes
  </i>
</p>

Brush is a 3D reconstruction engine using [Gaussian splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/). It works on a wide range of systems: **macOS/windows/linux**, **AMD/Nvidia/Intel** cards, **Android**, and in a **browser**. To achieve this, it uses WebGPU compatible tech and the [Burn](https://github.com/tracel-ai/burn) machine learning framework.

Machine learning for real time rendering has tons of potential, but most ML tools don't work well with it: Rendering requires realtime interactivity, usually involve dynamic shapes & computations, don't run on most platforms, and it can be cumbersome to ship apps with large CUDA deps. Brush on the other hand produces simple dependency free binaries, runs on nearly all devices, without any setup.

[**Try the web demo** <img src="https://cdn-icons-png.flaticon.com/256/888/888846.png" alt="chrome logo" width="24"/>
](https://arthurbrussee.github.io/brush-demo)
_NOTE: Only works on Chrome and Edge. Firefox and Safari are hopefully supported soon)_

[![](https://dcbadge.limes.pink/api/server/https://discord.gg/TbxJST2BbC)](https://discord.gg/TbxJST2BbC)

# Features

## Training

Brush takes in COLMAP data or datasets in the Nerfstudio format. Training is fully supported natively, on mobile, and in a browser. While training you can interact with the scene and see the training dynamics live, and compare the current rendering to input views as the training progresses.

It also supports masking images:
- Images with transparency. This will force the final splat to match the transparency of the input.
- A folder of images called 'masks'. This ignores parts of the image that are masked out.
  Black pixels in the mask are ignored, white pixels are kept. Pass `--invert-masks` if your masks are the other way around.

### MoGe-2 geometry training

On prepared datasets Brush adds Gaussian shortest-axis orientation (0.05), multi-view free-space opacity (0.02) and ray depth dispersion (0.01) to the RGB objective. Each training stage warms up for 500 steps and ramps the weights over the next 500. Depth maps supply an edge mask for orientation and a calibrated free-space cutoff. The objective omits both calibrated depth regression and relative depth correlation.

Start with a complete, undistorted COLMAP PINHOLE dataset. For each registered `images/cam/view.jpg`, supply MoGe-2 relative camera-Z in `depths/cam/view.png` (16-bit grayscale, zero invalid) and camera-space normals in `normals/cam/view.png` (8-bit RGB, black invalid, axes right/down/forward). For example, using Spirula's geometry command and a MoGe-2 ONNX model with normals:

```powershell
spirula geometry .\dataset --model .\moge2-vitb-normal.onnx --depth --depth-units relative --ray-depth no --normal-format png --max-size 1064 --num-tokens 1200
python -m pip install numpy scipy pillow
python scripts/geometry/prepare.py .\dataset --eval-split-every 8
brush-cli .\dataset --eval-split-every 8
```

Preparation uses the training views to write `depth-calibration.json` and the matching PNGs in `free-space/`. Use the same evaluation split in both commands, or omit it in both to train on all registered views. Use the complete registered image set for this workflow. Frame subsampling or limiting frames changes which views belong to the evaluation split. To change the split, prepare a fresh copy. Brush defaults to RGB training on ordinary datasets and enables the three losses when it finds the calibration manifest in the dataset root (`--geometry-supervision auto`). `on` enables all three by default; `off` disables all three even if individual switches are true. In `auto` or `on`, an explicit individual switch overrides the default for that loss.

Each loss can now be enabled or disabled independently, with a separate nonnegative finite weight for experiments. The default enabled weights and the 500-step warm-up plus 500-step ramp are unchanged:

| Switch (`true` / `false`) | Weight option | Default weight | Required supervision files |
| --- | --- | ---: | --- |
| `--geometry-orientation` | `--geometry-orientation-weight` | 0.05 | `depths/`, `normals/` |
| `--geometry-free-space` | `--geometry-free-space-weight` | 0.02 | `depth-calibration.json`, `free-space/` |
| `--geometry-depth-distortion` | `--geometry-depth-distortion-weight` | 0.01 | None |

For example, test lower orientation and depth-dispersion weights while keeping the free-space loss unchanged:

```powershell
brush-cli.exe .\dataset --geometry-supervision on `
  --geometry-orientation true --geometry-orientation-weight 0.025 `
  --geometry-free-space true --geometry-free-space-weight 0.02 `
  --geometry-depth-distortion true --geometry-depth-distortion-weight 0.005
```

These are experimental overrides, not new defaults. A false switch or zero weight skips the corresponding loss and its additional rendering work. Setting a weight does not by itself enable a loss. To train with only depth dispersion on an ordinary undistorted PINHOLE dataset, use `--geometry-depth-distortion true`; no MoGe maps or calibration manifest are needed with the other losses left off in `auto`. Orientation alone does not require calibrated free-space files, and free-space alone does not require loading normals. Geometry training retains the existing PINHOLE camera requirement. The effective loss weights are reported in the INFO log after the final configuration is resolved. All six options also work in `args.txt`, with explicitly supplied CLI values taking precedence.

For fork development, see [upstream maintenance and geometry regression testing](docs/upstream-maintenance.md). The geometry implementation is kept in focused modules, with a reproducible local GPU smoke test for the CLI switches, sidecars, and final exports.

### Strict foreground masks (OOOSplat dual-mask interface)

For a prepared COLMAP dataset with its registered model in `sparse/0/`, pass
`--foreground-masks` to enable independent binary validity PNGs. Match the
complete registered image name, including the original extension and nested
directories: `images/cam/view.jpg` maps to
`foreground_masks/cam/view.jpg.png`. Each mask is an 8-bit single-channel PNG
at the source image's resolution: `0` ignores the pixel, `255` keeps it. A view
without a sidecar (or with an all-white mask) uses its ordinary training path.
The producer must validate its promised sidecar set and file identities before
starting or resuming training; Brush rejects unexpected/ambiguous/invalid masks
and errors if an attached file cannot be read.

```powershell
brush-cli.exe .\dataset --foreground-masks --total-train-iters 100
```

Foreground validity does not replace the original background alpha. Real RGBA
alpha still supervises transparency in valid pixels; RGB inputs remain RGB.
The loader conservatively excludes resize footprints that touch ignored pixels.
L1, alpha, geometry, LOD scoring and eval exclude ignored pixels, and SSIM uses
only 11×11 windows whose in-image samples are all valid, with the original
image-edge padding (training falls back to full L1 at other valid centers).
If no SSIM window is valid during evaluation, SSIM is unavailable
instead of being reported as a fabricated score. Do not combine legacy `masks/`
or explicit `--alpha-mode masked` with a strict sidecar on the same view. LPIPS
must remain disabled for strict foreground tasks. Ordinary datasets, legacy
masks and background-only tasks do not need the new flag.

For engine compatibility, check that `brush-cli --help` lists
`--foreground-masks` before passing the flag. Earlier engines must not be used
for tasks that require independent foreground validity.

## Viewer
Brush also works well as a splat viewer, including on the web. It can load .ply & .compressed.ply files. You can stream in data from a URL (for a web app, simply append `?url=`).

Brush also can load .zip of splat files to display them as an animation, or a special ply that includes delta frames (see [cat-4D](https://cat-4d.github.io/) and [Cap4D](https://felixtaubner.github.io/cap4d/)!).

## CLI
Brush can be used as a CLI. Run `brush --help` to get an overview. Every CLI command can work with `--with-viewer` which also opens the UI, for easy debugging.

### CLI diagnostics (OOOBrush fork)

For subprocess consumers, completed training updates also produce `Training progress: iteration=… total=… elapsed_secs=… lod=…` at INFO. Output is throttled to once per second, with immediate first, LOD-change and final reports. The total includes LOD steps and uses the merged configuration. These host-side reports reuse `TrainStep`; they add no GPU synchronization or loss readback. A final step report does not establish process/export success. Consumers must still check the exit status and output file.

Enable INFO logs before starting either headless binary. In PowerShell, for example:

```powershell
$env:RUST_LOG = 'info'
$env:RUST_BACKTRACE = '1'
.\target\release\brush-cli.exe .\dataset --total-train-iters 10
# Alternatively, use the Brush application's headless entrypoint:
.\target\release\brush.exe .\dataset --total-train-iters 10
```

The existing `RUST_LOG` filter is respected; no default INFO or TRACE filter is added. Logs on stdout include the Brush version, GPU initialization and actual adapter information, final settings after merging `args.txt` and CLI arguments, loading/initialization durations, the first training step, and checkpoint export results. Stage timings measure host elapsed time without adding GPU synchronization. Existing progress, splat-count and evaluation output remains available. Errors and Rust panics retain their original context and stderr output; `RUST_BACKTRACE=1` enables Rust backtraces. A missing stage completion helps locate a panic, but does not identify its GPU cause. Training completion does not imply every export succeeded: export failures remain warnings.

OOOSplat captures stdout/stderr, but its default filter mainly enables `cubecl_wgpu`/`burn_wgpu`. To also capture these Brush diagnostics, supply `RUST_LOG=info`, or append `brush_cli=info,brush_process=info` to the existing filter while retaining its GPU directives. This fork does not change OOOSplat's filter. Empty adapter/driver information is reported as `unknown`; total VRAM is not queried. Diagnostic summaries omit absolute export directories, but original error messages and existing logs may contain paths. These diagnostics do not fix the underlying GPU crashes reported in OOOSplat #23/#40.

Headless progress includes `splats`. On a training error or unwinding panic, stderr includes the stage, the iteration when available, and `confirmed_splats` (or `unknown` before initialization). Confirmed counts come from the model tensor shape on the host. GPU errors can surface later as queued work completes. During densification or LOD decimation, `target_splats` gives the size Brush is attempting to produce. With `RUST_LOG=info`, Brush also logs count changes before the next GPU operation. If the OS kills the process outright, use the last recorded count. OOOSplat's existing structured failure count uses the initialization and refine messages; the full diagnostic is available in its captured log.

### Export depth for mesh reconstruction

Use a trained Gaussian PLY and its registered camera dataset in the same coordinate system. A PLY saved after free-space pruning works too. Run either native binary:

```powershell
$env:RUST_LOG = 'info'
.\brush-cli.exe export-depth --ply .\scene-cleaned.ply --dataset .\dataset --output .\depth-export
```

Choose a new or empty output directory. Brush renders registered train and evaluation views one at a time and writes `manifest.json` on success. `--max-resolution` caps the long edge in pixels (default 1920). Each view has separate float32 depth and alpha arrays in row-major order. Depth is the visibility-weighted camera Z in the original reconstruction units. Empty pixels have zero depth. Use alpha to exclude uncertain pixels before multi-view fusion.

```python
import json
from pathlib import Path
import numpy as np

root = Path("depth-export")
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
frame = manifest["frames"][0]
depth = np.load(root / frame["depth"])
alpha = np.load(root / frame["alpha"])
y, x = np.nonzero((depth > 0) & (alpha >= 0.5))  # example opacity threshold
z = depth[y, x]
p = manifest["pixel_center_offset"]
camera_xyz = np.stack(((x + p - frame["cx"]) * z / frame["fx"],
                       (y + p - frame["cy"]) * z / frame["fy"], z))
```

`world_to_camera` is a row-major 4×4 matrix acting on column vectors. Camera axes point right, down and forward. Distorted source cameras render into virtual pinhole views, so use the exported intrinsics when fusing depth. For a library that uses integer pixel centers, subtract the manifest's pixel center offset from the exported principal point. Monocular reconstructions need a known scale to express depth in metres.

### Builds and releases (OOOBrush fork)

The [CLI diagnostics, builds and releases workflow](https://github.com/ooolabdev/OOOBrush/actions/workflows/cli-diagnostics.yml) checks pull requests and pushes to `main` without publishing. It tests diagnostics without a GPU and builds Windows x64, Linux x64 and macOS ARM64 artifacts containing both `brush-cli` and `brush` (with `.exe` on Windows), README, LICENSE, `BUILDINFO.json` (source commit and actual binary versions), and internal SHA-256 checksums. Actions artifacts remain available for 14 days. Extract the Windows ZIP or Unix tar.gz inside the platform artifact. Builds are unsigned, macOS is not notarized, and hosted-runner tests do not exercise GPU training.

To publish, push a fork release tag after committing the desired code:

```powershell
git tag ooo-v1.0.0
git push origin ooo-v1.0.0
```

Alternatively, open the workflow's **Run workflow** form, choose a branch and enter the required `release_tag`, such as `ooo-v1.0.0` or `ooo-v1.0.0-rc.1`. An existing tag builds that exact tag; a new tag builds the selected branch's run commit and is created at that SHA by the publish job. These commands are examples, not a claim that this version has already been released. Tags use `ooo-vMAJOR.MINOR.PATCH`; a prerelease suffix automatically marks the Release as a prerelease.

Only after checks and all three builds succeed does the workflow create a draft, upload all three packages plus an external `SHA256SUMS`, download and verify the attachments, and publish to [OOOBrush Releases](https://github.com/ooolabdev/OOOBrush/releases). A failed upload/verification leaves a draft that the same-tag, same-commit run can resume. Already public Releases are never overwritten; use a new version tag. Manual and automatic runs for the same tag share a concurrency group and do not cancel active publication. The workflow uses `GITHUB_TOKEN`, with `contents: write` only in the publish job; repository policy must permit Release creation.

Merge workflow changes into `main` before publishing. GitHub can reject tag/Release creation with `GITHUB_TOKEN` when the selected commit changes workflow files relative to the default branch; such errors fail the job and leave any draft unpublished.

For OOOSplat, use `brush-cli.exe` on Windows or `brush-cli` on Linux/macOS. Verify the downloaded archive against the Release's external `SHA256SUMS`; the extracted package also includes checksums for its files. The existing cargo-dist Release workflow handles other version tags and excludes `ooo-v*`. Preserve that exclusion if regenerating its workflow.

## Rerun

https://github.com/user-attachments/assets/f679fec0-935d-4dd2-87e1-c301db9cdc2c

While training, additional data can be visualized with the excellent [rerun](https://rerun.io/). To install rerun on your machine, please follow their [instructions](https://rerun.io/docs/getting-started/installing-viewer). Open the ./brush_blueprint.rbl in the viewer for best results.

## Building Brush
First install rust 1.88+. You can run tests with `cargo test --all`. Brush uses the wonderful [rerun](https://rerun.io/) for additional visualizations while training, run `cargo install rerun-cli` if you want to use it.

### Windows/macOS/Linux
Use `cargo run --release` from the workspace root to make an optimized build. Use `cargo run` to run a debug build. 

### Web
Brush can be compiled to WASM. Run `npm run dev` to start the demo website using Next.js, see the web directory in app/brush-app/web.

Brush uses [`wasm-pack`](https://drager.github.io/wasm-pack/) to build the WASM bundle. You can also use it without a bundler, see [wasm-pack's documentation](https://drager.github.io/wasm-pack/book/).

WebGPU is still an upcoming standard, and as such, only Chrome 134+ on Windows and macOS is currently supported.

### Android

As a one time setup, make sure you have the Android SDK & NDK installed.
- Check if ANDROID_NDK_HOME and ANDROID_HOME are set
- Add the Android target to rust `rustup target add aarch64-linux-android`
- Install cargo-ndk to manage building a lib `cargo install cargo-ndk`

Each time you change the rust code, run
- `cargo ndk -t arm64-v8a -o crates/brush-app/app/src/main/jniLibs/ build`
- Nb:  Nb, for best performance, build in release mode. This is separate
  from the Android Studio app build configuration.
- `cargo ndk -t arm64-v8a -o crates/brush-app/app/src/main/jniLibs/  build --release`

You can now either run the project from Android Studio (Android Studio does NOT build the rust code), or run it from the command line:
```
./gradlew build
./gradlew installDebug
adb shell am start -n com.splats.app/.MainActivity
```

You can also open this folder as a project in Android Studio and run things from there. Nb: Running in Android Studio does _not_ rebuild the rust code automatically.

## Benchmarks

Rendering and training are generally faster than gsplat. You can run benchmarks of some of the kernels using `cargo bench`.

# Acknowledgements

[**gSplat**](https://github.com/nerfstudio-project/gsplat), for their reference version of the kernels

**Peter Hedman, George Kopanas & Bernhard Kerbl**, for the many discussions & pointers.

**The Burn team**, for help & improvements to Burn along the way

**Raph Levien**, for the [original version](https://github.com/googlefonts/compute-shader-101/pull/31) of the GPU radix sort.

**GradeEterna**, for feedback and their scenes.

# Disclaimer

This is *not* an official Google product. This repository is a forked public version of [the google-research repository](https://github.com/google-research/google-research/tree/master/brush_splat)
