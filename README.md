# GPU-PRO

The Vulkan renderer loads OBJ, glTF and GLB scenes into shared geometry, material and texture buffers. Press **F1** to open the ImGui panel. Choose **Rasterization**, **Compute RT (BVH)**, **Hardware RT** or **Dumb software RT (brute force)** without restarting. Hardware RT is available when supported by the selected device. **R** toggles raster and software tracing when the menu is closed.

The top-right FPS counter stays visible when the panel is closed. It averages successful frame presentations over at least 250 ms, including CPU work and presentation waits. Toggle **Show FPS** in the panel or launch with `--no-fps` to hide the presentation counter.

Enter an absolute path or a path relative to the working directory in the scene field and press **Load** or Enter. A failed load keeps the previous scene. Loading is synchronous and temporarily needs memory for both scenes. The menu also controls the light, shadows, model motion and camera reset. Outside walkthroughs, use WASD, Space, left Ctrl, mouse look and scroll for the free camera. Escape closes the menu first and exits when the menu is closed.

## FPS and frame-time graphs

Press **F2** to toggle the live graphs, use **F1 → FPS graph**, or start with `--fps-graph`. The overlay takes no input. Turning it off restores the previous **Show FPS** setting.

- **Green** tracks FPS and **amber** tracks frame time. Each horizontal grid division spans two seconds. New frames enter on the right. The readouts on the left summarize roughly the last quarter second.
- The graphs retain ten seconds of data in 50 ms intervals. Each interval shows the average FPS and the slowest individual frame. The bright amber marker identifies the largest spike. The footer gives the rolling average FPS, highest interval FPS and peak frame time.
- **1% low** and **0.1% low** use the slowest individual frames in the same window, updated four times a second. Each value is 1,000 divided by the mean duration in milliseconds of the slowest fraction, rounding the sample count up. A tilde marks fewer than 100 or 1,000 samples respectively. At that point the slowest single frame determines the low.
- In single view the graph uses time between successful presentations. In split view the two upper graphs use independent GPU timestamps and report estimated FPS for each pass. The bottom **Combined** graph measures the actual presentation rate of the application. Each curve scales from zero to its own maximum, so use the labels to compare absolute values.
- Toggling graphs, switching renderers, swapping sides, loading a scene or resizing starts fresh history. Changing shadows or reflections keeps the history so the impact is visible.

~~~powershell
.\build\Release\gpu-pro.exe --walk=breakfast --renderer=software-rt --compare=vulkan-rt --fps-graph
~~~

## Compare renderers

For example, a 0.40 ms GPU pass corresponds to an estimated 2,500 FPS for that pass alone. Rendering both halves, submitting work and waiting for presentation can take 12.35 ms per frame, or 81 FPS. Use **Combined (presented)** for the application rate and its lows.

Press **C** with the panel closed or enable **Side by side** in **F1**. Choose **Left** and **Right**. Both panes follow one camera and player. Use **Swap sides** to reverse them.

You can keep F1 open while comparing. Move with **WASD**, right-drag over either view to look around and scroll there to zoom. In walkthroughs, **Shift**, **Ctrl**, **Space** and **V** control height, jumping and camera mode for both views. Click either view to close the panel and resume normal mouse look. Editing a field or using a dropdown temporarily gives the menu control.

- Each pane shows its resolution and the most recent completed Vulkan timestamp pair. This measures the ray dispatch or raster pass. The FPS estimate divides 1,000 by that GPU time and excludes presentation, UI and CPU work.
- **Combined** at the bottom measures actual presentations and milliseconds per frame while rendering both sides. The GPU executes both passes each frame. Measure single-mode performance in separate runs.
- **Dumb software RT** bypasses the BVH. On large workloads the renderer reduces the number of pixels to bound the number of triangle tests. Both RT panes use the same ray grid and upscale the result. Raster always uses the panel resolution. Even at 50 × 66 rays per side, the kitchen brute-force comparison ran at roughly 1–3 FPS on the test laptop. For a full-resolution reference, use the default Suzanne scene at 960 × 640.

~~~powershell
.\build\Release\gpu-pro.exe --walk=breakfast --renderer=software-rt --compare=vulkan-rt
.\build\Release\gpu-pro.exe --renderer=brute-force --compare=software-rt --animate
~~~

## Build and run

Use CMake 3.28+, C++23, Vulkan 1.4 with Slang, GLFW 3.4, GLM, KTX and Vulkan Memory Allocator. CMake fetches a pinned copy of Dear ImGui. Set FETCHCONTENT_SOURCE_DIR_IMGUI to a local ImGui source directory for offline builds. Debug builds require the Khronos validation layer.

```powershell
cmake -S . -B build
cmake --build build --config Release
.\build\Release\gpu-pro.exe --menu
.\build\Release\gpu-pro.exe --walk=breakfast --renderer=software-rt --fps-graph
```

With a single-configuration generator the executable is directly under build. The optional scripts/download_assets.sh fetches external test scenes. Use the glTF version with external image files. Embedded images, separate OBJ opacity maps and blended transparency are not implemented. Shading uses Phong with material color, emissive and roughness factors and supports glTF alpha masks. Full metallic-roughness PBR shading is outside this renderer.

## Reflection walkthroughs

The three walkthroughs and their textures are included under `models/`. Use `python scripts/fetch_walks.py` to restore missing files with Python 3 and curl. Blender is unnecessary. The presets in **F1 → Walkthroughs** use these local files. Selecting one starts in third person with hardware RT when available, or preserves a selected compute backend. Close the menu with **F1** or **Esc** to move.

```powershell
.\build\Release\gpu-pro.exe --walk=sponza
.\build\Release\gpu-pro.exe --walk=sibenik --first-person
.\build\Release\gpu-pro.exe --walk=breakfast --renderer=software-rt
```

- **WASD** moves the robot horizontally. The mouse turns it and tilts the view. Scroll changes the field of view.
- Hold **Shift** to rise or **Ctrl** to descend. Release to hover at the current height. Both left and right modifier keys work. Descending onto a surface restores walking.
- Press **Space** to jump from the floor or a platform. Gravity brings the robot back down. Each jump requires a new press. Shift or Ctrl switches to manual height control during a jump.
- **V** switches between first person and a centered third-person view. Both cameras follow the same position throughout a jump or hover. **Reset camera** returns to the starting position facing the mirror.
- **Reflections** or `--no-reflections` controls the extra bounce while keeping the mirror, wet patches and collision geometry in place.
- **Mirror** and **Puddles** toggle the two surfaces independently. Their launch switches are `--no-mirror` and `--no-puddles`.
- Loading a file through **Load** returns to the regular free camera. Rasterization displays the underlying environment alone.

The robot uses analytic ellipsoid intersections. The mirror and puddles take one reflection bounce into the scene, including offscreen geometry and the robot. In first person, direct rays skip the robot. Each preset places these surfaces explicitly. The renderer does not infer reflectivity from arbitrary imported materials. The walkthrough retains the compute BVH on the CPU for collision probes at the current height. The probes check the body, floor, overhead clearance and camera path. They approximate the body and can miss thin edges. Each preset limits horizontal travel to its demo area. The centered follow camera pulls closer near obstacles and temporarily switches to eye level if there is too little space for the avatar.

See [the walking and jumping benchmark](docs/walk-profile.md) for before and after results with reflections enabled and disabled, including the kitchen table and mirror views.

### Scene credits and earlier performance

| Preset | Loaded triangles | Hardware RT | Compute BVH |
| --- | ---: | ---: | ---: |
| Sponza | 262,267 | 1.35 ms | 25.81 ms |
| Šibenik Cathedral | 75,284 | 0.73 ms | 6.56 ms |
| Breakfast Room | 269,762 | 0.74 ms | 15.21 ms |

These historical measurements precede the BVH and mirror optimizations. They are median Vulkan trace times from one Release run per scene and renderer on an RTX 3060 Laptop at 960 × 640. Add `--animate --frames=144 --no-fps` to a walkthrough command for a repeatable lateral movement test. The 120 sampled frames follow 24 warm-up frames. Both reflections and shadows were enabled. The timings exclude presentation and scene loading.

- [Sponza](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza) by Crytek, via Khronos glTF Sample Assets. See the accompanying README and CRYENGINE license reference in `models/Sponza/`.
- [McGuire Computer Graphics Archive](https://casual-effects.com/data/), Morgan McGuire, July 2017. Šibenik Cathedral by Marko Dabrović, with corrections by Kenzie Lamar and textures by Morgan McGuire, CC BY-NC. Breakfast Room by Wig42, converted by Morgan McGuire, CC BY 3.0. The downloader removes redundant OBJ transparency fields on Šibenik and fixes the textured diffuse factors and one missing material reference on Breakfast Room. Source credits are stored next to each scene.

## Benchmark individual renderers

```powershell
$exe = '.\build\Release\gpu-pro.exe'
& $exe --renderer=raster --animate --frames=144 --no-fps
& $exe --renderer=software-rt --animate --frames=144 --no-fps
& $exe --renderer=software-rt --brute-force --animate --frames=144 --no-fps
& $exe --renderer=vulkan-rt --animate --frames=144 --no-fps
```

A positive frame count locks camera input and exits after that many presented frames. In bounded runs the animation completes one rotation and translation cycle every 120 frames. Interactive animation uses elapsed time. The transform moves the entire rigid scene by expressing the camera and world light in scene coordinates. The BVH, BLAS and TLAS stay valid. These tests exclude the cost of rebuilding or refitting acceleration structures.

The software tracer builds a CPU BVH using a binned surface area heuristic once per load. Its compute shader traverses nodes in preorder using skip indices. Primary and shadow rays reuse the same traversal, calculating reciprocal direction once per ray and skipping alpha tests for the opaque triangle range. The brute-force reference tests all triangles for a closest hit and checks every candidate material. It uses a smaller grid for expensive workloads. Hardware RT builds a single BLAS and TLAS per scene. It groups opaque and masked triangles separately in the BLAS so only masked geometry invokes the any-hit shader. Both accelerated paths restrict primary rays and the presentation scissor to the projected scene bounds. When the bounds cross the eye plane they use the full viewport. An offscreen scene skips tracing and leaves the cleared background. Press **F1** to see the last dispatch dimensions and masked triangle count.

On timestamp-capable queues, the application reports median and p95 GPU milliseconds after 24 warm-up frames. Timing covers the raster pass or the ray dispatch and its target transitions. Ray presentation, ImGui, swapchain presentation and scene loading are excluded. Compare runs at the same extent with the same model, shadows and animation.

| Moving Suzanne at 960 x 640 on RTX 3060 Laptop, 120 sampled poses | Median ms | p95 ms |
| --- | ---: | ---: |
| Raster | 0.0234 | 0.0245 |
| Software RT with BVH (original full viewport) | 0.4384 | 0.5957 |
| Software RT brute force | 78.3432 | 80.3369 |
| Vulkan hardware RT (original full viewport) | 0.2022 | 0.2056 |
| Vulkan hardware RT (projected bounds) | 0.0734 | 0.0799 |

In three 384-frame runs per version with the same animated Suzanne scene, the median of the three median hardware trace times fell from 0.2024 ms to 0.0736 ms. Each run sampled 360 poses after warm-up. Scenes that fill the viewport benefit less from bounding the dispatch.

The separate Nsight Graphics MCP runs measured frame pacing and GPU counters. The presentation queue can include display waits.

### Compute RT before and after

On the same GPU and scene, five pairs of Release runs alternated which build ran first. Use `--renderer=software-rt --animate --frames=504 --no-fps` with shadows enabled. Each run samples four full cycles after 24 warm-up frames. GPU timings varied across runs, and the optimized build had the lower median in each pair.

| Measurement | Original | Optimized |
| --- | ---: | ---: |
| Vulkan compute time, median of run medians | 0.5104 ms | 0.4274 ms |
| Vulkan compute time, median of run p95 values | 0.9941 ms | 0.9630 ms |
| Nsight median frame interval | 1.0307 ms | 1.1244 ms |
| Nsight GR Engine Active | 57.79% | 47.17% |
| Nsight SM Throughput | 12.88% | 9.08% |

Nsight Graphics MCP captured one 120-frame rotation and translation cycle per build starting at frame 24 with the Top-Level Triage metric set. For those captures the app used the same options with `--frames=30000` to keep it alive until Nsight terminated it. The hybrid graphics stack exposed a D3D12 presentation queue. The counters average over the entire capture, including idle time. The Vulkan compute pass improved by 16%, while the captured median frame interval increased by 9%. These captures show no end-to-end FPS gain.
