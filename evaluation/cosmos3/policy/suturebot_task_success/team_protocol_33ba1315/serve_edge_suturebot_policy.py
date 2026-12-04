"""Serve the frozen Edge SutureBot monocular training presentation.

Run with the captured EOS training checkout first on PYTHONPATH. This adapter
uses its camera composer and video conversion, then delegates model loading,
generation, and mean/std inversion to the existing action policy service.
"""

# ruff: noqa: I001 -- the policy server must initialize Cosmos before internal imports.

from __future__ import annotations

from cosmos3.scripts import action_policy_server as server

import base64
import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from cosmos3.common.config import deserialize_config_dict
from cosmos3._src.vfm.datasets.action.cosmos3_action_lerobot import BaseActionLeRobotDataset
from cosmos3._src.vfm.datasets.action.domain_utils import EMBODIMENT_CAPTION_CONTEXT
from cosmos3._src.vfm.datasets.action.multiview_dataset import compose_camera_views
from cosmos3._src.vfm.datasets.action.viewpoint_utils import DEFAULT_VIEWPOINT_TEMPLATES

DATASET_NAME = "dvrk_suturebot_mono"
TASKS = ("needle pickup", "needle throw", "knot tying")


def dataset_leaves(entries):
    """Yield dataset leaves from the saved eligible-window pool hierarchy."""
    for entry in entries:
        children = entry["dataset"].get("children")
        if children:
            yield from dataset_leaves(children)
        else:
            yield entry


def canonical_prompt(task: str) -> str:
    """Reproduce the dataset prefix and viewpoint portion of a task caption."""
    return f"{EMBODIMENT_CAPTION_CONTEXT['suturebot']} {task}. {DEFAULT_VIEWPOINT_TEMPLATES['ego_view']}"


def mono_canvas(image: torch.Tensor, views: list[dict]) -> torch.Tensor:
    """Apply the native float resize, black fit padding, and uint8 conversion.

    Args:
        image: Unresized RGB uint8 input in CHW layout.
        views: The single-camera specification from the frozen training config.

    Returns:
        The identical deterministic training presentation, uint8 CHW 192x320.
    """
    if image.dtype != torch.uint8 or image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected an RGB uint8 CHW observation")
    video = image.unsqueeze(0).float() / 255.0
    canvas = compose_camera_views({views[0]["key"]: video}, views, [views[0]["key"]])
    context = SimpleNamespace(_skip_video_loading=False, _split="val")
    converted = BaseActionLeRobotDataset._convert_video(context, canvas)
    assert converted.shape == (3, 1, 192, 320)
    return converted[:, 0].contiguous()


class EdgeMonoService(server.ActionModelService):
    """Fail closed on incompatible run settings and serve native mono inputs."""

    def __init__(self, args):
        """Validate the selected dataset and normalization before loading weights."""
        config_path = Path(args.checkpoint.config_file)
        config = deserialize_config_dict(config_path)
        wrapper = config["dataloader_train"]["dataloaders"]["action_data"]["dataloader"]["dataset"]
        selected = [e for e in dataset_leaves(wrapper["list_of_datasets"]) if e["name"] == DATASET_NAME]
        if len(selected) != 1:
            raise ValueError("Expected exactly one SutureBot monocular training entry")
        entry, expected = (
            selected[0],
            {
                "embodiment_type": "suturebot",
                "pose_convention": "backward_anchored_world_trans",
                "action_normalization": "meanstd",
                "chunk_length": "12",
                "fps": "10",
                "viewpoint": "ego_view",
                "prompt_source": "task",
            },
        )
        dataset = entry["dataset"]
        for key, value in expected.items():
            if str(dataset[key]) != value:
                raise ValueError(f"Training contract changed: {key}={dataset[key]!r}")
        self.views = dataset["camera_views"]
        if len(self.views) != 1 or self.views[0]["name"] != "endoscope" or self.views[0]["framing"] != "fit":
            raise ValueError("Expected the single endoscope camera with full-image fit")
        if str(entry["resolution"]) != "256" or str(wrapper["append_idle_frames"]).lower() != "false":
            raise ValueError("Unexpected resolution or policy idle-frame prompting")
        if (args.fps, args.action_chunk_size, args.raw_action_dim, args.action_normalization) != (
            10,
            12,
            20,
            "meanstd",
        ):
            raise ValueError("Launch requires fps=10, chunk=12, raw_dim=20, normalization=meanstd")
        self.stats_sha256 = hashlib.sha256(Path(args.action_stats_path).read_bytes()).hexdigest()
        self.config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
        super().__init__(args)

    def get_info(self):
        """Expose the full serving contract for evaluation provenance."""
        return {
            **super().get_info(),
            "dataset": DATASET_NAME,
            "camera_views": self.views,
            "canvas_hw": [192, 320],
            "pose_convention": "backward_anchored_world_trans",
            "action_normalization": "meanstd",
            "action_stats_sha256": self.stats_sha256,
            "training_config_sha256": self.config_sha256,
            "prompt_style": "embodiment + task + ego_view + duration/fps + resolution",
        }

    def predict_policy(self, request):
        """Prepare an unresized monocular observation using the training code."""
        if request.get("domain_name") != "suturebot":
            raise ValueError("This service only supports the SutureBot monocular domain")
        prompt = request.get("prompt")
        if prompt in TASKS:
            prompt = canonical_prompt(prompt)
        if prompt not in [canonical_prompt(task) for task in TASKS]:
            raise ValueError(f"Unexpected SutureBot task caption: {prompt!r}")
        image = server._decode_base64_png_to_rgb_uint8(request["image"])
        canvas = mono_canvas(image, self.views)
        buffer = io.BytesIO()
        Image.fromarray(canvas.permute(1, 2, 0).numpy()).save(buffer, format="PNG")
        prepared = dict(
            request,
            image=base64.b64encode(buffer.getvalue()).decode("ascii"),
            image_size=[192, 320, 192, 320],
            prompt=prompt,
        )
        prepared.setdefault("return_video", False)
        return super().predict_policy(prepared)


if __name__ == "__main__":
    server.ActionModelService = EdgeMonoService
    server.main()
