# dlss5cam

Real-time AI enhancement for a webcam on an RTX 40 card, sent to the OBS Virtual Camera so Discord, Meet or Zoom can use it. It chains NVIDIA's DLSS 5 neural rendering, which NVIDIA only supports on RTX 50, with RTX Video Super Resolution, denoise/deblur and frame generation.

![Split view: a 360p 24 fps webcam-like clip on the left, enhanced to 1080p at 48 fps on the right](docs/images/demo-preview.webp)

The animation above is a preview of the [full-quality MP4](docs/demo.mp4). It shows a 360p, 24 fps clip degraded to look like a cheap webcam, enhanced live-style to 1080p at 48 fps.

> **Experimental, personal project, not affiliated with NVIDIA.**
> - This repository ships no NVIDIA runtime. DLSS 5 on RTX 40 cards needs a community-modified `nvngx_dlssnr.dll` that is unsigned, and NVIDIA's license forbids working around its technical limits.
> - Use it at your own risk, and only with files whose source and hash you trust.

## How it works

```
webcam -> RTX denoise/deblur -> RTX Video Super Resolution -> DLSS 5 (NGX Feature 18) -> RTX Frame Generation -> OBS Virtual Camera
```

Every stage can be switched on and off while it runs.

- **DLSS 5:** comes from a slim fork of [Veyra](https://github.com/Likely7/Veyra-NRVideo) in `native/`. It keeps only the NGX core host and the DLSS NR adapter, wrapped in a small C API that the Python app calls once per frame.
- **RTX stages:** upscale, cleanup and frame generation come from NVIDIA's official `nvidia-vfx` package, which is optional.
- **Output:** a pacing thread converts each frame to NV12 and sends it to the virtual camera, so generated frames land between real ones.

Measured on an RTX 4060 Ti 8 GB, 720p in and 1080p out, including the CPU/GPU transfers:

| Stage | Time per frame |
|---|---|
| RTX denoise | about 9 ms |
| RTX Video Super Resolution to 1080p | about 8 ms |
| DLSS 5 at 1080p, after the upscale (performance model) | about 11 ms |
| RTX frame generation | about 8 ms |

DLSS 5 runs after the upscale. On a low-resolution, noisy frame it turns noise into grain that the upscaler then enlarges; see the comparison below.

## Real-time upscaler comparison

The same degraded 360p clip went through 12 techniques at 1080p output on an RTX 4060 Ti. The grids show 1:1 face crops ([video](docs/compare/grid-crop.mp4)) and whole frames ([video](docs/compare/grid-full.mp4)). This project's chains are in green.

![Comparison grid, 1:1 face crops](docs/compare/grid-crop.jpg)

| Technique | ms per frame | Result |
|---|---|---|
| EWA Lanczos, NVIDIA NIS, AMD FSR 1, FSRCNNX shaders (mpv/libplacebo) | 0.2 to 2.6 | Sharper, but compression blocks and noise stay |
| SPAN LiveAction 2x (ONNX, DirectML fp32) | 73 | Sharper, keeps the noise; would need TensorRT for live use |
| Real-ESRGAN x4plus | 888 | Cleanest, offline only |
| RTX Video Super Resolution | 6 | Clean and natural, best value |
| Denoise, then VSR, then DLSS 5 | 20 | Best real-time look |
| DLSS 5, then VSR (old order) | 10 | Grainy skin |

To reproduce it, run `app\tools\compare_upscalers.py`. It downloads and hash-checks the shaders and models and needs an FFmpeg build with libplacebo and Vulkan.

With DLSS 5, upscaling and frame generation on, a 30 fps input came out at 59.9 fps through the virtual camera.

## Examples

Each example starts from a frame of *Tears of Steel*, downscaled to 360p and given noise and heavy compression so it looks like a cheap webcam. The app pipeline then runs on it.

From left to right: the 360p input, RTX Video Super Resolution only, and DLSS 5 plus Video Super Resolution:

![The 360p input, RTX VSR at 1080p, and DLSS 5 plus VSR at 1080p](docs/images/stages.jpg)

Split view (`S` key):

![Split view, original on the left and enhanced on the right](docs/images/closeup-split.jpg)

Face crop, original vs DLSS 5 plus Video Super Resolution:

![Face crop, original vs enhanced](docs/images/zoom.jpg)

DLSS 5 intensity 1, 2 and 3 (`+` / `-` keys):

![Original face next to DLSS 5 at intensity 1, 2 and 3](docs/images/intensity.jpg)

To regenerate the images and the video, run `app\tools\make_readme_images.py` and `app\tools\make_demo_video.py`. Both need the optional RTX extras plus `imageio-ffmpeg`.

## Requirements

- Windows 10/11 x64
- An NVIDIA RTX GPU (tested on an RTX 4060 Ti 8 GB, driver 617.42)
- Python 3.13
- Visual Studio 2022 or its Build Tools, with the x64 C++ tools and a Windows SDK
  - Without a Windows SDK, set `WINSDK_NUGET` to a folder with the extracted `Microsoft.Windows.SDK.CPP` and `Microsoft.Windows.SDK.CPP.x64` NuGet packages.
- CMake, Ninja and Git
- OBS Studio, which provides the virtual camera

## Setup

```bat
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\pip install -r requirements-vfx.txt
venv\Scripts\python app\tools\download_models.py
native\build.cmd
```

- `requirements-vfx.txt` is optional. It adds the RTX upscale, cleanup and frame generation stages.
- `download_models.py` fetches YuNet and checks its hash. Add `--face-models` to also fetch the face models (GPEN 512, GPEN 256 and CodeFormer).
- `build.cmd` fetches the NVIDIA DLSS SDK 310.9.16 headers and static NGX library from github.com/NVIDIA/DLSS, then builds `native\build\veyra_cam_nr.dll`.

Then add the DLSS 5 runtime yourself:

1. Put a 310.9.16 `nvngx_dlssnr.dll` that includes SM89 kernels (needed for RTX 40) at `native\runtime\experimental\nr-ampere\nvngx_dlssnr.dll`. The tested file is:
   - the community ShortFuse build `compat-fp16-310.9.16-cuda13.4.3`, version 310.9.16.0
   - 276,162,560 bytes
   - SHA-256 `CDFA6C1EC784867182164C7836F324F087B5C9F374D0C9FE46F54999FEABF3ED`
   - check yours with `Get-FileHash <file> -Algorithm SHA256`
2. Veyra's official release packages ship one at `runtime\experimental\nr-ampere\`.
3. Only download from the official GitHub releases, and check the file against that release's `SHA256SUMS.txt`. Look-alike sites have shipped malware.

## Usage

```bat
app\run.cmd --camera "part of the webcam name"
app\run.cmd --camera "part of the webcam name" --output 1920x1080 --upscale --cleanup denoise --frame-generation
```

In the calling app, pick **OBS Virtual Camera**. Don't start OBS's own virtual camera at the same time.

| Key | Action |
|---|---|
| Space | everything on/off |
| `N` | AI look on/off (DLSS 5, or a face model) |
| `C` | cleanup: off, denoise, deblur |
| `U` | RTX Video Super Resolution on/off |
| `F` | frame generation on/off (doubles the frame rate) |
| `E` | AI look model: DLSS 5, GPEN 512, GPEN 256 (fast), CodeFormer |
| `+` / `-` | DLSS 5 intensity (0.25 to 3) |
| `T` | DLSS 5 style (0, 1, 2) |
| `S` | split view: original on the left, enhanced on the right |
| `L` | badge with the active stages |
| `P` | save a before/after PNG to `shots\` |
| `H` | hide the HUD |
| `Q` | quit |

Useful flags:
- `--output 1920x1080` (output and virtual camera size)
- `--upscale` and `--vsr-quality HIGH|ULTRA`
- `--cleanup denoise|deblur`
- `--frame-generation`
- `--no-look` (RTX stages only)
- `--fps 60`
- `--intensity 1.5`
- `--nr-quality` (quality model)
- `--source file` (test without a camera)
- `--bench 30 --save out.png` (time it and save a before/after)
- `--list` (list the cameras)

The UI text is in Portuguese.

## Layout

| Path | Contents |
|---|---|
| `app/dlss5cam.py` | Capture, the stage chain, the DLSS 5 call through ctypes, the RTX stages, the legacy face modes, the preview and the paced virtual camera output |
| `app/tools/` | Model download, README image and video generators, test frame generator, model benchmark, virtual camera loopback test |
| `native/` | The slim Veyra fork: `src/VeyraCamNr.cpp` (D3D12 + C API), `src/Support.cpp` (minimal logging) and the files copied from Veyra |
| `native/tools/nr_probe.py` | Runs DLSS NR on one image and times it |
| `docs/` | The demo video and the README images |

## Credits and licenses

- **GPL-3.0.** The whole project is under GPL-3.0 because `native/` includes code from Veyra (GPL-3.0). These files were copied unchanged from Likely7/Veyra-NRVideo at commit `f8e88cd`:
  - `native/src/ngx/{DlssNrRuntimeAdapter,NgxCoreHost,NvapiLifetime}.cpp`
  - `native/include/veyra/{Result,NgxResult}.h`
  - `native/include/veyra/ngx/*.h`
- **NVIDIA DLSS SDK.** Fetched at build time and covered by NVIDIA's license; it is not included here.
- **nvidia-vfx.** NVIDIA's official package, under NVIDIA's proprietary license. It is optional, installs from NVIDIA's package index and is not included here.
- **Demo footage.** *Tears of Steel*, (CC) Blender Foundation | mango.blender.org, licensed CC BY 3.0. The examples are degraded and enhanced excerpts.
- **Models.** None are included, and each is downloaded at setup:
  - YuNet: MIT
  - GPEN: academic/non-commercial
  - CodeFormer: S-Lab License 1.0, non-commercial
