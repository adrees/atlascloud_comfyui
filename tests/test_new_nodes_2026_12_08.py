"""Metadata-only tests for newly added nodes (2026-12-08).

One new node: `alibaba/happywan/reference-to-video`, AtlasCloud's Day-0 launch of
Alibaba's HappyWan all-in-one video model (reference-to-video endpoint). Its
schema is distinct from the Seedance/HappyHorse families it borrows shape from
(continuous 2-45s duration with a -1 "smart" sentinel, `aspect_ratio` rather
than `ratio`, and 50/10/10 image/video/audio reference caps), so these tests
mainly pin the model id, the published enums/defaults, and the reference caps.

These tests MUST NOT require ATLASCLOUD_API_KEY.
"""

import inspect

import pytest

from src.atlascloud_comfyui.nodes.video.alibaba_happywan_r2v import (
    AtlasHappyWanReferenceToVideo,
)

MODEL_ID = "alibaba/happywan/reference-to-video"
DISPLAY = "AtlasCloud HappyWan Reference-to-Video"

_RESOLUTIONS = ["480p", "720p", "1080p"]
_ASPECT_RATIOS = ["auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"]
_OUTPUT_FORMATS = ["mp4", "mov"]


def test_node_shape():
    inputs = AtlasHappyWanReferenceToVideo.INPUT_TYPES()
    assert "atlas_client" in inputs["required"]
    assert "reference_images" in inputs["required"]
    assert "reference_videos" in inputs["required"]
    assert "prompt" in inputs["required"]
    assert "reference_audios" in inputs["optional"]
    assert "poll_interval_sec" in inputs["optional"]
    assert "timeout_sec" in inputs["optional"]
    assert AtlasHappyWanReferenceToVideo.RETURN_TYPES == ("STRING", "STRING")
    assert AtlasHappyWanReferenceToVideo.RETURN_NAMES == ("video_url", "prediction_id")
    assert AtlasHappyWanReferenceToVideo.CATEGORY == "AtlasCloud/Video"
    assert AtlasHappyWanReferenceToVideo.FUNCTION == "run"


def test_model_id():
    source = inspect.getsource(AtlasHappyWanReferenceToVideo.run)
    assert f'"model": "{MODEL_ID}"' in source


def test_enums_match_published_schema():
    optional = AtlasHappyWanReferenceToVideo.INPUT_TYPES()["optional"]
    assert optional["resolution"][0] == _RESOLUTIONS
    assert optional["resolution"][1]["default"] == "1080p"
    assert optional["duration"][1]["default"] == -1
    assert optional["duration"][1]["min"] == -1
    assert optional["duration"][1]["max"] == 45
    assert optional["aspect_ratio"][0] == _ASPECT_RATIOS
    assert optional["aspect_ratio"][1]["default"] == "auto"
    assert optional["output_format"][0] == _OUTPUT_FORMATS
    assert optional["output_format"][1]["default"] == "mp4"
    assert optional["generate_audio"][1]["default"] is True
    assert optional["watermark"][1]["default"] is False
    assert optional["return_last_frame"][1]["default"] is False


def test_reference_caps_match_published_limits():
    inputs = AtlasHappyWanReferenceToVideo.INPUT_TYPES()
    assert "up to 50" in inputs["required"]["reference_images"][1]["tooltip"]
    assert "up to 10" in inputs["required"]["reference_videos"][1]["tooltip"]
    assert "up to 10" in inputs["optional"]["reference_audios"][1]["tooltip"]


def test_requires_prompt():
    with pytest.raises(RuntimeError, match="prompt is required"):
        AtlasHappyWanReferenceToVideo().run(None, "https://example.com/a.png", "", "")


def test_requires_at_least_one_reference():
    with pytest.raises(RuntimeError, match="Provide at least one reference image, video, or audio"):
        AtlasHappyWanReferenceToVideo().run(None, "", "", "a prompt")


def test_rejects_too_many_reference_images():
    too_many_images = "\n".join(f"https://example.com/{i}.png" for i in range(51))
    with pytest.raises(RuntimeError, match="At most 50 reference images"):
        AtlasHappyWanReferenceToVideo().run(None, too_many_images, "", "a prompt")


def test_registered():
    from src.atlascloud_comfyui.registry import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
    )

    # registry.py imports under the `atlascloud_comfyui.*` path while the tests
    # import under `src.atlascloud_comfyui.*`, so compare by name.
    assert NODE_CLASS_MAPPINGS[DISPLAY].__name__ == AtlasHappyWanReferenceToVideo.__name__
    assert NODE_DISPLAY_NAME_MAPPINGS[DISPLAY] == DISPLAY


def test_readme_lists_new_model():
    import pathlib

    readme = pathlib.Path(__file__).resolve().parents[1] / "README.md"
    assert f"| {DISPLAY} | {MODEL_ID} |" in readme.read_text(encoding="utf-8")
