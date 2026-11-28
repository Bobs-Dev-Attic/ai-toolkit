"""
toolkit.comfy_bridge — minimal client that drives a running ComfyUI server over
its HTTP API to run an image-in / image-out workflow.

Used by the dataset enhancer for Tier 2 models (SeedVR2, SUPIR) so they reuse the
user's already-working ComfyUI nodes instead of re-implementing heavy diffusion
pipelines inside ai-toolkit.

Templates are ComfyUI **API-format** workflow JSON (exported via "Save (API
Format)"). The bridge locates the input and output nodes by convention:
  * input : the LoadImage node (class_type == "LoadImage"); if several, the one
            whose _meta.title is "INPUT" wins.
  * output: a SaveImage node (class_type == "SaveImage"); if several, _meta.title
            "OUTPUT" wins, else the first.
The input image is uploaded to ComfyUI's input folder, the LoadImage widget is
pointed at it, the prompt is queued, and the produced image is downloaded and
saved to `dest`.
"""

import json
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path


def _noop(*_a, **_k):
    pass


class ComfyBridge:
    def __init__(self, base_url: str, log=_noop, timeout: int = 600):
        self.base = base_url.rstrip("/")
        self.log = log or _noop
        self.timeout = timeout
        self.client_id = uuid.uuid4().hex

    # -- low-level helpers -------------------------------------------------- #
    def _get(self, path: str):
        with urllib.request.urlopen(f"{self.base}{path}", timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    def ping(self) -> bool:
        try:
            self._get("/system_stats")
            return True
        except Exception:
            return False

    def _upload_image(self, image_path: str) -> str:
        """Multipart-upload an image to ComfyUI's input folder; return its name."""
        name = Path(image_path).name
        boundary = "----aitk" + uuid.uuid4().hex
        with open(image_path, "rb") as f:
            data = f.read()
        body = b"".join([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'.encode(),
            b"Content-Type: application/octet-stream\r\n\r\n",
            data,
            f"\r\n--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="overwrite"\r\n\r\n',
            b"true",
            f"\r\n--{boundary}--\r\n".encode(),
        ])
        req = urllib.request.Request(
            f"{self.base}/upload/image", data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.loads(r.read().decode("utf-8"))
        # ComfyUI returns {"name":..., "subfolder":..., "type":"input"}
        sub = resp.get("subfolder") or ""
        return f"{sub}/{resp['name']}" if sub else resp["name"]

    # -- node location ------------------------------------------------------ #
    @staticmethod
    def _find_node(graph: dict, class_type: str, preferred_title: str):
        matches = [(nid, n) for nid, n in graph.items() if n.get("class_type") == class_type]
        if not matches:
            return None, None
        for nid, n in matches:
            if (n.get("_meta", {}) or {}).get("title") == preferred_title:
                return nid, n
        return matches[0]

    # -- run ---------------------------------------------------------------- #
    def run_image_workflow(self, template_path: Path, image_path: str, dest: str, max_side: int = 0):
        graph = json.loads(Path(template_path).read_text(encoding="utf-8"))

        in_id, in_node = self._find_node(graph, "LoadImage", "INPUT")
        if in_node is None:
            raise ValueError("template has no LoadImage node to feed the input image")
        out_id, out_node = self._find_node(graph, "SaveImage", "OUTPUT")
        if out_node is None:
            raise ValueError("template has no SaveImage node to capture the result")

        uploaded = self._upload_image(image_path)
        in_node.setdefault("inputs", {})["image"] = uploaded
        # Namespace the output so we can find it in history deterministically.
        tag = "aitk_" + uuid.uuid4().hex[:8]
        out_node.setdefault("inputs", {})["filename_prefix"] = tag

        prompt_id = self._queue(graph)
        self.log(f"queued ComfyUI prompt {prompt_id[:8]}…")
        images = self._await_images(prompt_id, out_id)
        if not images:
            raise RuntimeError("ComfyUI produced no output image")

        # Save the first produced image to dest.
        img_bytes = self._view(images[0])
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            f.write(img_bytes)

        if max_side and max_side > 0:
            try:
                from PIL import Image

                im = Image.open(dest).convert("RGB")
                w, h = im.size
                if max(w, h) > max_side:
                    if w >= h:
                        im = im.resize((max_side, max(1, round(h * max_side / w))), Image.LANCZOS)
                    else:
                        im = im.resize((max(1, round(w * max_side / h)), max_side), Image.LANCZOS)
                    im.save(dest)
            except Exception:
                pass

    def _queue(self, graph: dict) -> str:
        payload = json.dumps({"prompt": graph, "client_id": self.client_id}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/prompt", data=payload, headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            resp = json.loads(r.read().decode("utf-8"))
        if "prompt_id" not in resp:
            raise RuntimeError(f"ComfyUI rejected the prompt: {resp}")
        return resp["prompt_id"]

    def _await_images(self, prompt_id: str, out_id: str):
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            try:
                hist = self._get(f"/history/{prompt_id}")
            except Exception:
                hist = {}
            entry = hist.get(prompt_id)
            if entry:
                outputs = entry.get("outputs", {})
                node_out = outputs.get(out_id) or next(iter(outputs.values()), {})
                imgs = node_out.get("images", [])
                if imgs:
                    return imgs
                if entry.get("status", {}).get("completed"):
                    return []
            time.sleep(1.0)
        raise TimeoutError("timed out waiting for ComfyUI to finish")

    def _view(self, image_ref: dict) -> bytes:
        q = urllib.parse.urlencode({
            "filename": image_ref.get("filename", ""),
            "subfolder": image_ref.get("subfolder", ""),
            "type": image_ref.get("type", "output"),
        })
        with urllib.request.urlopen(f"{self.base}/view?{q}", timeout=60) as r:
            return r.read()
