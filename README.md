# dlss5cam

Real-time NVIDIA DLSS 5 neural rendering on a webcam, sent to the OBS Virtual Camera so Discord, Meet or Zoom can use it. It runs on an RTX 40 card, which DLSS 5 does not officially support.

The DLSS 5 part is a slim fork of [Veyra](https://github.com/Likely7/Veyra-NRVideo). It keeps only the NGX core host and the DLSS NR (Feature 18) adapter, wrapped in a small C API that a Python app calls once per frame.

![Original vs DLSS 5 on a webcam-like frame](docs/images/astronaut-dlss5.jpg)

> **Experimental, personal project, not affiliated with NVIDIA.**
> - This repository ships no NVIDIA runtime. RTX 40 cards need a community-modified `nvngx_dlssnr.dll` that is unsigned, and NVIDIA's license forbids working around its technical limits.
> - Use it at your own risk, and only with files whose source and hash you trust.

## How it works

```
webcam (DirectShow) -> RGBA8 -> D3D12 upload -> DLSS NR (NGX Feature 18) -> readback -> OBS Virtual Camera
```

- The frame goes to the GPU once and comes back once.
- Motion vectors and depth are zero, and NR resets every frame, so each frame is processed on its own.
- Measured on an RTX 4060 Ti 8 GB at 1280x720:
  - performance model: 5.3-5.8 ms per frame
  - quality model: 7.5 ms per frame
  - output: 60 fps sustained

## Examples

All examples use the performance model on an RTX 4060 Ti. The astronaut frame is softened, darkened and JPEG-compressed first so it looks like a cheap webcam.

Split view (`S` key):

![Split view, original on the left and DLSS 5 on the right](docs/images/astronaut-split.jpg)

Face at 2x zoom, intensity 2:

![Face zoom, original vs DLSS 5](docs/images/astronaut-zoom.jpg)

Intensity 1, 2 and 3 (`+` / `-` keys):

![Original face next to DLSS 5 at intensity 1, 2 and 3](docs/images/intensity.jpg)

It also works on things other than faces. Here are materials and light on a coffee cup, at intensity 2:

![Coffee cup, original vs DLSS 5](docs/images/coffee-dlss5.jpg)

To regenerate these images, run `venv\Scripts\python app\tools\make_readme_images.py`.

## Requirements

- Windows 10/11 x64
- An NVIDIA RTX GPU (tested on an RTX 4060 Ti, driver 617.42)
- Python 3.13
- Visual Studio 2022 or its Build Tools, with the x64 C++ tools and a Windows SDK
  - Without a Windows SDK, set `WINSDK_NUGET` to a folder with the extracted `Microsoft.Windows.SDK.CPP` and `Microsoft.Windows.SDK.CPP.x64` NuGet packages.
- CMake, Ninja and Git
- OBS Studio, which provides the virtual camera

## Setup

```bat
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python app\tools\download_models.py
native\build.cmd
```

- `download_models.py` fetches YuNet and checks its hash. Add `--face-models` to also fetch GPEN and CodeFormer for the legacy modes.
- `build.cmd` fetches the NVIDIA DLSS SDK 310.9.16 headers and static NGX library from github.com/NVIDIA/DLSS, then builds `native\build\veyra_cam_nr.dll`.

Then add the NR runtime yourself:

1. Put a 310.9.16 `nvngx_dlssnr.dll` that includes SM89 kernels (needed for RTX 40) at `native\runtime\experimental\nr-ampere\nvngx_dlssnr.dll`.
2. Veyra's official release packages ship one at `runtime\experimental\nr-ampere\`.
3. Only download from the official GitHub releases, and check the file against that release's `SHA256SUMS.txt`. Look-alike sites have shipped malware.

## Usage

```bat
app\run.cmd --camera "part of the webcam name"
```

In the calling app, pick **OBS Virtual Camera**. Don't start OBS's own virtual camera at the same time.

| Key | Action |
|---|---|
| Space | effect on/off |
| `S` | split view: ORIGINAL on the left, DLSS 5 on the right |
| `L` | "DLSS 5 ON/OFF" badge |
| `+` / `-` | DLSS 5 intensity (0.25 to 3) |
| `T` | DLSS 5 style (0, 1, 2) |
| `E` | switch mode: DLSS 5, GPEN, CodeFormer |
| `P` | save a before/after PNG to `shots\` |
| `H` | hide the HUD |
| `Q` | quit |

Useful flags:
- `--fps 60`
- `--intensity 1.5`
- `--nr-quality` (quality model)
- `--source file.png` (test without a camera)
- `--bench 30 --save out.png` (time it and save a before/after)
- `--list` (list the cameras)

The UI text is in Portuguese.

## Layout

| Path | Contents |
|---|---|
| `app/dlss5cam.py` | Capture, the DLSS 5 call through ctypes, the legacy GPEN/CodeFormer face modes, the preview and the virtual camera output |
| `app/tools/` | Model download, test frame and README image generators, model benchmark, virtual camera loopback test |
| `docs/images/` | The before/after images above |
| `native/` | The slim Veyra fork: `src/VeyraCamNr.cpp` (D3D12 + C API), `src/Support.cpp` (minimal logging) and the files copied from Veyra |
| `native/tools/nr_probe.py` | Runs DLSS NR on one image and times it |

## Credits and licenses

- **GPL-3.0.** The whole project is under GPL-3.0 because `native/` includes code from Veyra (GPL-3.0). These files were copied unchanged from Likely7/Veyra-NRVideo at commit `f8e88cd`:
  - `native/src/ngx/{DlssNrRuntimeAdapter,NgxCoreHost,NvapiLifetime}.cpp`
  - `native/include/veyra/{Result,NgxResult}.h`
  - `native/include/veyra/ngx/*.h`
- **NVIDIA DLSS SDK.** Fetched at build time and covered by NVIDIA's license; it is not included here.
- **Sample photos.** Both come from scikit-image's sample data:
  - the NASA portrait of Eileen Collins (public domain)
  - the coffee cup by Rachel Michetti (CC0)
- **Models.** None are included, and each is downloaded at setup:
  - YuNet: MIT
  - GPEN: academic/non-commercial
  - CodeFormer: S-Lab License 1.0, non-commercial
