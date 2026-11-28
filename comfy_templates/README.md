# ComfyUI enhancement templates (Tier 2)

The dataset enhancer runs its diffusion models (SeedVR2, SUPIR) by sending a
workflow to a **running ComfyUI** rather than re-implementing them inside
ai-toolkit. Drop the matching **API-format** workflow JSON here:

| Model      | Expected file        | Status                                            |
| ---------- | -------------------- | ------------------------------------------------- |
| SeedVR2 3B | `seedvr2_3b.json`    | ✅ included & verified (uses the 3B fp8 DiT + VAE) |
| SUPIR      | `supir.json`         | ⬜ add once SUPIR nodes are installed in ComfyUI   |

`seedvr2_3b.json` was built from this ComfyUI's `SeedVR2VideoUpscaler` +
`SeedVR2LoadDiTModel`/`SeedVR2LoadVAEModel` nodes and tested end-to-end. SUPIR
custom nodes were not found in this ComfyUI install, so `supir.json` is absent
and selecting SUPIR reports "template missing" until you install the nodes and
export a workflow here.

## How to create one

1. In ComfyUI, build (or open) a working image→image restoration graph for the
   model. For SeedVR2 use the native `comfy_extras` node; for SUPIR use your
   SUPIR nodes/workflow.
2. Add a single **Load Image** node as the input and a single **Save Image**
   node as the output. If your graph has more than one of either, set the
   intended one's **title** to `INPUT` / `OUTPUT` (right-click → Title).
3. Enable **Settings → Enable Dev mode options**, then
   **Save (API Format)** and save the file here with the name above.

The bridge uploads each selected image to ComfyUI's input, points the Load Image
node at it, queues the prompt, and saves the produced image back as the dataset
sidecar/replacement. ComfyUI must be reachable at `--comfy-url`
(default `http://127.0.0.1:8188`).
