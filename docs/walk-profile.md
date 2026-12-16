# Walking and jumping with ray tracing

The kitchen table was much more expensive to render than the mirror in compute RT. Before optimization, switching on reflections increased the mirror view from **4.84 to 8.21 ms**. Even with reflections off, facing the table took **23.57 ms**. After optimization the same mirror view took **0.63 ms off and 2.30 ms on**, and the table took **11.44 ms off and 11.51 ms on**.

## Why the camera angle matters

A mirror adds a bounce only where the camera sees the reflective surface. The rest of the frame still depends on what rays hit. Small props, overlapping geometry and shadows can keep rays traversing the BVH for longer. Each renderer uses the same scene throughout the route. Mesh count alone cannot predict work per ray.

A separate CPU check sampled a 60 × 40 grid of primary rays at each of the 60 poses per view using the kitchen OBJ and the walk collision traversal. These are approximate counts. The probe uses a rectangular mirror bound for the updated traversal, omits secondary and shadow rays and does not measure GPU instructions.

| View | Box tests per ray, before → after | Triangle tests per ray, before → after |
|---|---:|---:|
| Mirror | 215.4 → 29.6 | 3.65 → 2.46 |
| Table | 385.1 → 96.8 | 19.36 → 20.06 |

The old builder split triangles at the median. The new builder scores 12 spatial bins on each axis using the surface area heuristic, grouping nearby triangles to reduce overlapping boxes. Construction happens once per load. In the table view it cut box checks by about 75% even though triangle tests barely changed. Both ray tracers now limit mesh searches to the nearest opaque mirror or avatar hit, preserving closer occluders and avoiding lighting work behind those surfaces.

## GPU pass timings

Release build on an NVIDIA GeForce RTX 3060 Laptop GPU at 960 × 640. Each entry gives **before → after** in milliseconds, lower is better. Vulkan timestamps enclose one ray tracing pass. Each half has 60 samples, and the final column is the 95th percentile across both halves. Measurements exclude presentation, scene loading, BVH builds and UI. Each configuration ran once per build. Small differences can reflect normal changes in clock speed or load.

| Scene | Renderer | Reflections | Mirror median | Table or side median | Full route p95 |
|---|---|---|---:|---:|---:|
| Breakfast Room | Compute | off | 4.842 → 0.632 | 23.572 → 11.439 | 27.158 → 12.706 |
| Breakfast Room | Compute | on | 8.214 → 2.301 | 23.132 → 11.508 | 26.567 → 13.483 |
| Breakfast Room | Hardware | off | 0.520 → 0.423 | 0.676 → 0.684 | 0.708 → 0.713 |
| Breakfast Room | Hardware | on | 0.678 → 0.596 | 0.678 → 0.717 | 0.709 → 0.753 |
| Šibenik | Compute | off | 3.664 → 1.126 | 2.559 → 1.256 | 4.111 → 1.713 |
| Šibenik | Compute | on | 6.002 → 2.806 | 2.807 → 1.249 | 7.401 → 2.976 |
| Šibenik | Hardware | off | 0.563 → 0.456 | 0.557 → 0.565 | 0.569 → 0.570 |
| Šibenik | Hardware | on | 0.748 → 0.625 | 0.557 → 0.565 | 0.800 → 0.654 |
| Sponza | Compute | off | 21.406 → 6.531 | 14.311 → 5.696 | 22.381 → 7.288 |
| Sponza | Compute | on | 27.566 → 8.111 | 14.233 → 6.189 | 30.201 → 8.923 |
| Sponza | Hardware | off | 0.869 → 1.044 | 0.824 → 0.878 | 0.898 → 1.698 |
| Sponza | Hardware | on | 1.113 → 1.335 | 0.825 → 0.869 | 1.707 → 1.889 |

Compute medians fell in both views across all three scenes. Hardware results were mixed. Mirror times fell in Breakfast Room and Šibenik, while the Sponza hardware samples were slower in both views. The kitchen table view did not improve on hardware. The large compute gains do not translate into equivalent gains in presented FPS.

### Sponza hardware repeat

To check the mixed hardware results, I ran the same Release executable with the original and updated hardware shaders in A–B–B–A order. Each run used 504 frames, with 24 warm-up frames and four complete routes. Each cell lists the medians of the two runs, in ms. The full route median uses all 480 samples in each run.

| Reflections | Shader | Mirror | Side | Full route |
|---|---|---:|---:|---:|
| On | Original | 1.145 / 1.138 | 0.834 / 0.850 | 1.104 / 1.104 |
| On | Updated | 0.924 / 0.927 | 1.016 / 1.131 | 0.928 / 0.936 |
| Off | Original | 1.123 / 0.880 | 0.851 / 0.834 | 0.891 / 0.864 |
| Off | Updated | 0.854 / 0.858 | 0.860 / 1.048 | 0.859 / 0.889 |

With reflections on, both longer runs were faster facing the mirror and slower facing the side. The full route median fell about 16%. With reflections off, the full route medians overlapped. These results do not establish a uniform hardware speedup.

## Nsight Graphics MCP

GPU Trace captures started at frame 24 with the Top-Level Triage metrics. The hybrid graphics stack reported a D3D12 presentation queue. Nsight frame intervals include scheduling and presentation, while the Vulkan timestamps above isolate rendering. The percentages below average the entire capture, including idle time. Compute shows no RT core activity. Hardware RT uses the dedicated cores. A lower percentage by itself does not establish a speedup.

Nsight dropped samples in a long Sponza compute capture. Both Sponza compute configurations were recaptured for the first 36 frames of the route, including the jump, before and after. Other entries cover 120 frames. The shorter captures exclude the second view. All Vulkan timing runs cover both views.

| Scene | Renderer | Reflections | Frames | Median interval (ms) | SM throughput (%) | RT core throughput (%) | L2 throughput (%) |
|---|---|---|---:|---:|---:|---:|---:|
| Breakfast Room | Compute | off | 120 | 12.27 → 6.79 | 35.74 → 21.63 | 0.00 → 0.00 | 11.49 → 12.49 |
| Breakfast Room | Compute | on | 120 | 10.13 → 5.05 | 41.10 → 26.13 | 0.00 → 0.00 | 12.12 → 14.18 |
| Breakfast Room | Hardware | off | 120 | 6.87 → 6.84 | 2.53 → 2.54 | 5.82 → 5.52 | 0.48 → 0.51 |
| Breakfast Room | Hardware | on | 120 | 6.82 → 6.89 | 3.12 → 2.78 | 7.21 → 6.05 | 0.64 → 0.54 |
| Šibenik | Compute | off | 120 | 6.88 → 1.50 | 19.39 → 37.09 | 0.00 → 0.00 | 1.71 → 3.31 |
| Šibenik | Compute | on | 120 | 6.87 → 6.92 | 26.00 → 11.33 | 0.00 → 0.00 | 2.80 → 1.18 |
| Šibenik | Hardware | off | 120 | 6.87 → 1.70 | 2.57 → 3.37 | 5.43 → 6.17 | 0.54 → 0.67 |
| Šibenik | Hardware | on | 120 | 6.65 → 6.89 | 2.82 → 2.29 | 6.32 → 4.85 | 0.61 → 0.42 |
| Sponza | Compute | off | 36 | 16.03 → 4.68 | 34.20 → 38.11 | 0.00 → 0.00 | 10.35 → 8.64 |
| Sponza | Compute | on | 36 | 19.44 → 5.88 | 36.79 → 40.11 | 0.00 → 0.00 | 10.94 → 9.67 |
| Sponza | Hardware | off | 120 | 2.25 → 6.75 | 3.97 → 3.31 | 13.77 → 9.16 | 1.12 → 0.91 |
| Sponza | Hardware | on | 120 | 1.72 → 1.42 | 9.89 → 10.22 | 32.79 → 33.30 | 2.96 → 2.85 |

## Reproduce the route

Run each renderer separately. The following PowerShell loop runs all 12 combinations. Each run warms up for 24 frames, then replays a 60-step strafe with a jump at step 7, first facing the mirror and then facing the table or side view. The simulation advances at 1/60 s per step regardless of the actual presentation rate. Shadows stay enabled. Disabling reflections leaves the surfaces and collisions intact.

~~~powershell
foreach ($scene in 'breakfast','sibenik','sponza') {
    foreach ($mode in 'software-rt','vulkan-rt') {
        foreach ($reflections in 'on','off') {
            $flags = @("--walk=$scene","--renderer=$mode",'--first-person','--walk-profile','--frames=144','--no-fps')
            if ($reflections -eq 'off') { $flags += '--no-reflections' }
            & .\build\Release\gpu-pro.exe @flags
        }
    }
}
~~~

For Nsight use the same arguments with --frames=30000 so the application stays open for the capture.

## Reading the comparison view

The two panes share the camera, frame and scene. The labels above the images show the most recent GPU pass times and reciprocal FPS estimates for that pane size. The Combined label counts successful presentations over at least 250 ms. It can lag a sudden change in workload, especially when turning from the mirror to the table. The numbers in the split view will differ from the full-window timing table.

## Image checks

Screenshots at frames 26, 52, 86 and 112 covered both directions and the jump for each renderer with reflections on. Of 24 pairs, 16 were byte-identical including all eight kitchen pairs. The largest difference was 94 of 614,400 pixels in one Šibenik compute frame (0.0153%). Hardware differences were at most one channel level in a single pixel per frame. The compute BVH changes traversal order, which can change the selected triangle for equal-distance hits. The precise cause of each changed pixel was not isolated.
