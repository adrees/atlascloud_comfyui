"""Metadata-only tests for newly added nodes (2026-12-18).

Two new nodes: `kwaivgi/kling-v4.0/reference-to-video` and
`kwaivgi/kling-v4.0-flash/reference-to-video`. Both endpoints' full schema
also includes `elements` (named character/subject binding), `voice_ids`, and
keyframe fields (`image`/`middle_images`/`last_image`); none of those are
surfaced by these nodes (no existing node in this repo represents a nested
object array, and ComfyUI has no native widget for one), matching the
precedent set by Seedance Flash's unsurfaced `omni_reference_task_type`.

These tests MUST NOT require ATLASCLOUD_API_KEY.
"""

import inspect

import pytest

from src.atlascloud_comfyui.nodes.video.kling_v40_r2v import AtlasKlingV40ReferenceToVideo
from src.atlascloud_comfyui.nodes.video.kling_v40_flash_r2v import AtlasKlingV40FlashReferenceToVideo

V40_MODEL_ID = "kwaivgi/kling-v4.0/reference-to-video"
V40_DISPLAY = "AtlasCloud Kling 4.0 Reference-to-Video"

FLASH_MODEL_ID = "kwaivgi/kling-v4.0-flash/reference-to-video"
FLASH_DISPLAY = "AtlasCloud Kling 4.0 Flash Reference-to-Video"

_ASPECT_RATIOS = ["auto", "16:9", "9:16", "1:1", "21:9"]


def test_v40_node_shape():
    inputs = AtlasKlingV40ReferenceToVideo.INPUT_TYPES()
    assert "atlas_client" in inputs["required"]
    assert "reference_images" in inputs["required"]
    assert "reference_videos" in inputs["required"]
    assert "prompt" in inputs["required"]
    assert AtlasKlingV40ReferenceToVideo.RETURN_TYPES == ("STRING", "STRING")
    assert AtlasKlingV40ReferenceToVideo.RETURN_NAMES == ("video_url", "prediction_id")
    assert AtlasKlingV40ReferenceToVideo.CATEGORY == "AtlasCloud/Video"
    assert AtlasKlingV40ReferenceToVideo.FUNCTION == "run"


def test_v40_model_id():
    source = inspect.getsource(AtlasKlingV40ReferenceToVideo.run)
    assert f'"model": "{V40_MODEL_ID}"' in source
    assert f'"model": "{FLASH_MODEL_ID}"' not in source


def test_v40_enums_match_published_schema():
    optional = AtlasKlingV40ReferenceToVideo.INPUT_TYPES()["optional"]
    assert optional["duration"][1]["default"] == 10
    assert optional["duration"][1]["min"] == 3
    assert optional["duration"][1]["max"] == 30
    assert optional["aspect_ratio"][0] == _ASPECT_RATIOS
    assert optional["aspect_ratio"][1]["default"] == "auto"
    assert optional["resolution"][0] == ["720p", "1080p", "4k", "1080p-esr", "2k-esr", "4k-esr"]
    assert optional["resolution"][1]["default"] == "1080p"
    assert optional["dynamic_range"][0] == ["sdr", "hdr"]
    assert optional["dynamic_range"][1]["default"] == "sdr"


def test_v40_requires_at_least_one_reference():
    with pytest.raises(RuntimeError, match="Provide at least one reference image or reference video"):
        AtlasKlingV40ReferenceToVideo().run(None, "", "", "a prompt")


def test_v40_rejects_too_many_reference_images():
    too_many = "\n".join(f"https://example.com/{i}.png" for i in range(11))
    with pytest.raises(RuntimeError, match="At most 10 reference images"):
        AtlasKlingV40ReferenceToVideo().run(None, too_many, "", "a prompt")


def test_v40_rejects_hdr_at_unsupported_resolution():
    with pytest.raises(RuntimeError, match="dynamic_range=hdr is only valid"):
        AtlasKlingV40ReferenceToVideo().run(
            None, "https://example.com/a.png", "", "a prompt", resolution="720p", dynamic_range="hdr"
        )


def test_v40_registered():
    from src.atlascloud_comfyui.registry import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    assert NODE_CLASS_MAPPINGS[V40_DISPLAY].__name__ == AtlasKlingV40ReferenceToVideo.__name__
    assert NODE_DISPLAY_NAME_MAPPINGS[V40_DISPLAY] == V40_DISPLAY


def test_flash_node_shape():
    inputs = AtlasKlingV40FlashReferenceToVideo.INPUT_TYPES()
    assert "atlas_client" in inputs["required"]
    assert "reference_images" in inputs["required"]
    assert "reference_videos" in inputs["required"]
    assert "prompt" in inputs["required"]
    assert AtlasKlingV40FlashReferenceToVideo.RETURN_TYPES == ("STRING", "STRING")
    assert AtlasKlingV40FlashReferenceToVideo.RETURN_NAMES == ("video_url", "prediction_id")
    assert AtlasKlingV40FlashReferenceToVideo.CATEGORY == "AtlasCloud/Video"
    assert AtlasKlingV40FlashReferenceToVideo.FUNCTION == "run"


def test_flash_model_id():
    source = inspect.getsource(AtlasKlingV40FlashReferenceToVideo.run)
    assert f'"model": "{FLASH_MODEL_ID}"' in source
    assert f'"model": "{V40_MODEL_ID}"' not in source


def test_flash_enums_match_published_schema():
    optional = AtlasKlingV40FlashReferenceToVideo.INPUT_TYPES()["optional"]
    assert optional["duration"][1]["default"] == 10
    assert optional["duration"][1]["min"] == 3
    assert optional["duration"][1]["max"] == 20
    assert optional["aspect_ratio"][0] == _ASPECT_RATIOS
    assert optional["resolution"][0] == ["720p"]
    assert optional["resolution"][1]["default"] == "720p"
    assert optional["audio_mode"][0] == ["native", "original"]
    assert optional["audio_mode"][1]["default"] == "native"
    assert "dynamic_range" not in optional


def test_flash_requires_at_least_one_reference():
    with pytest.raises(RuntimeError, match="Provide at least one reference image or reference video"):
        AtlasKlingV40FlashReferenceToVideo().run(None, "", "", "a prompt")


def test_flash_audio_mode_original_requires_reference_video():
    with pytest.raises(RuntimeError, match="audio_mode=original requires at least one reference video"):
        AtlasKlingV40FlashReferenceToVideo().run(
            None, "https://example.com/a.png", "", "a prompt", audio_mode="original"
        )


def test_flash_registered():
    from src.atlascloud_comfyui.registry import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    assert NODE_CLASS_MAPPINGS[FLASH_DISPLAY].__name__ == AtlasKlingV40FlashReferenceToVideo.__name__
    assert NODE_DISPLAY_NAME_MAPPINGS[FLASH_DISPLAY] == FLASH_DISPLAY


def test_readme_lists_new_models():
    import pathlib

    readme = pathlib.Path(__file__).resolve().parents[1] / "README.md"
    text = readme.read_text(encoding="utf-8")
    assert f"| {V40_DISPLAY} | {V40_MODEL_ID} |" in text
    assert f"| {FLASH_DISPLAY} | {FLASH_MODEL_ID} |" in text
