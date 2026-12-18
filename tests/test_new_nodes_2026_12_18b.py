"""Metadata-only tests for newly added nodes (2026-12-18, Seedance 2.6).

Two new nodes: `bytedance/seedance-2.6/reference-to-video` and
`bytedance/seedance-2.6-flash/reference-to-video`. Both endpoints' full schema
also includes `omni_reference_task_type` (auto/reference/edit/extend); it is
not surfaced here, matching the precedent set by Seedance 2.5 Flash.

These tests MUST NOT require ATLASCLOUD_API_KEY.
"""

import inspect

import pytest

from src.atlascloud_comfyui.nodes.video.bytedance_seedance_2_6_r2v import AtlasSeedance26ReferenceToVideo
from src.atlascloud_comfyui.nodes.video.bytedance_seedance_2_6_flash_r2v import AtlasSeedance26FlashReferenceToVideo

V26_MODEL_ID = "bytedance/seedance-2.6/reference-to-video"
V26_DISPLAY = "AtlasCloud Seedance 2.6 Reference-to-Video"

FLASH_MODEL_ID = "bytedance/seedance-2.6-flash/reference-to-video"
FLASH_DISPLAY = "AtlasCloud Seedance 2.6 Flash Reference-to-Video"

_ASPECT_RATIOS = ["auto", "16:9", "4:3", "1:1", "3:4", "9:16", "21:9"]


def test_v26_node_shape():
    inputs = AtlasSeedance26ReferenceToVideo.INPUT_TYPES()
    assert "atlas_client" in inputs["required"]
    assert "reference_images" in inputs["required"]
    assert "reference_videos" in inputs["required"]
    assert AtlasSeedance26ReferenceToVideo.RETURN_TYPES == ("STRING", "STRING")
    assert AtlasSeedance26ReferenceToVideo.RETURN_NAMES == ("video_url", "prediction_id")
    assert AtlasSeedance26ReferenceToVideo.CATEGORY == "AtlasCloud/Video"
    assert AtlasSeedance26ReferenceToVideo.FUNCTION == "run"


def test_v26_model_id():
    source = inspect.getsource(AtlasSeedance26ReferenceToVideo.run)
    assert f'"model": "{V26_MODEL_ID}"' in source
    assert f'"model": "{FLASH_MODEL_ID}"' not in source


def test_v26_enums_match_published_schema():
    optional = AtlasSeedance26ReferenceToVideo.INPUT_TYPES()["optional"]
    assert optional["duration"][0] == "INT"
    assert optional["duration"][1]["default"] == -1
    assert optional["duration"][1]["min"] == -1
    assert optional["duration"][1]["max"] == 30
    assert optional["resolution"][0] == ["720p", "1080p", "4k"]
    assert optional["resolution"][1]["default"] == "720p"
    assert optional["aspect_ratio"][0] == _ASPECT_RATIOS
    assert optional["aspect_ratio"][1]["default"] == "auto"
    assert optional["seed"][1]["default"] == -1


def test_v26_requires_at_least_one_reference():
    with pytest.raises(RuntimeError, match="Provide at least one reference image, video, or audio"):
        AtlasSeedance26ReferenceToVideo().run(None, "", "")


def test_v26_rejects_too_many_reference_images():
    too_many = "\n".join(f"https://example.com/{i}.png" for i in range(31))
    with pytest.raises(RuntimeError, match="At most 30 reference images"):
        AtlasSeedance26ReferenceToVideo().run(None, too_many, "")


def test_v26_rejects_too_many_reference_videos():
    too_many = "\n".join(f"https://example.com/{i}.mp4" for i in range(11))
    with pytest.raises(RuntimeError, match="At most 10 reference videos"):
        AtlasSeedance26ReferenceToVideo().run(None, "", too_many)


def test_v26_registered():
    from src.atlascloud_comfyui.registry import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    assert NODE_CLASS_MAPPINGS[V26_DISPLAY].__name__ == AtlasSeedance26ReferenceToVideo.__name__
    assert NODE_DISPLAY_NAME_MAPPINGS[V26_DISPLAY] == V26_DISPLAY


def test_flash_node_shape():
    inputs = AtlasSeedance26FlashReferenceToVideo.INPUT_TYPES()
    assert "atlas_client" in inputs["required"]
    assert "reference_images" in inputs["required"]
    assert "reference_videos" in inputs["required"]
    assert AtlasSeedance26FlashReferenceToVideo.RETURN_TYPES == ("STRING", "STRING")
    assert AtlasSeedance26FlashReferenceToVideo.RETURN_NAMES == ("video_url", "prediction_id")
    assert AtlasSeedance26FlashReferenceToVideo.CATEGORY == "AtlasCloud/Video"
    assert AtlasSeedance26FlashReferenceToVideo.FUNCTION == "run"


def test_flash_model_id():
    source = inspect.getsource(AtlasSeedance26FlashReferenceToVideo.run)
    assert f'"model": "{FLASH_MODEL_ID}"' in source
    assert f'"model": "{V26_MODEL_ID}"' not in source


def test_flash_enums_match_published_schema():
    optional = AtlasSeedance26FlashReferenceToVideo.INPUT_TYPES()["optional"]
    assert optional["resolution"][0] == ["720p", "1080p"]
    assert optional["resolution"][1]["default"] == "720p"
    assert optional["aspect_ratio"][0] == _ASPECT_RATIOS
    assert optional["duration"][1]["default"] == -1


def test_flash_requires_at_least_one_reference():
    with pytest.raises(RuntimeError, match="Provide at least one reference image, video, or audio"):
        AtlasSeedance26FlashReferenceToVideo().run(None, "", "")


def test_flash_rejects_too_many_reference_images():
    too_many = "\n".join(f"https://example.com/{i}.png" for i in range(11))
    with pytest.raises(RuntimeError, match="At most 10 reference images"):
        AtlasSeedance26FlashReferenceToVideo().run(None, too_many, "")


def test_flash_rejects_too_many_reference_videos():
    too_many = "\n".join(f"https://example.com/{i}.mp4" for i in range(6))
    with pytest.raises(RuntimeError, match="At most 5 reference videos"):
        AtlasSeedance26FlashReferenceToVideo().run(None, "", too_many)


def test_flash_registered():
    from src.atlascloud_comfyui.registry import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    assert NODE_CLASS_MAPPINGS[FLASH_DISPLAY].__name__ == AtlasSeedance26FlashReferenceToVideo.__name__
    assert NODE_DISPLAY_NAME_MAPPINGS[FLASH_DISPLAY] == FLASH_DISPLAY


def test_readme_lists_new_models():
    import pathlib

    readme = pathlib.Path(__file__).resolve().parents[1] / "README.md"
    text = readme.read_text(encoding="utf-8")
    assert f"| {V26_DISPLAY} | {V26_MODEL_ID} |" in text
    assert f"| {FLASH_DISPLAY} | {FLASH_MODEL_ID} |" in text
