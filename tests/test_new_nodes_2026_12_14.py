"""Metadata-only tests for newly added nodes (2026-12-14).

One new node: `sand-ai/magi-2/reference-to-video`. Unlike the Seedance/HappyWan
families, MAGI-2 has no resolution/output_format/generate_audio/watermark/
return_last_frame controls (fixed 1080p output with audio) and a narrower,
continuous duration range (5-30s, no "smart"/-1 sentinel). These tests pin the
model id, the published enums/defaults, and the reference caps (10 images / 5
videos / 5 audios).

These tests MUST NOT require ATLASCLOUD_API_KEY.
"""

import inspect

import pytest

from src.atlascloud_comfyui.nodes.video.sand_ai_magi_2_r2v import (
    AtlasMagi2ReferenceToVideo,
)

MODEL_ID = "sand-ai/magi-2/reference-to-video"
DISPLAY = "AtlasCloud MAGI-2 Reference-to-Video"

_ASPECT_RATIOS = ["16:9", "9:16", "21:9", "4:3", "3:4", "1:1"]


def test_node_shape():
    inputs = AtlasMagi2ReferenceToVideo.INPUT_TYPES()
    assert "atlas_client" in inputs["required"]
    assert "reference_images" in inputs["required"]
    assert "reference_videos" in inputs["required"]
    assert "prompt" in inputs["required"]
    assert "reference_audios" in inputs["optional"]
    assert "poll_interval_sec" in inputs["optional"]
    assert "timeout_sec" in inputs["optional"]
    assert AtlasMagi2ReferenceToVideo.RETURN_TYPES == ("STRING", "STRING")
    assert AtlasMagi2ReferenceToVideo.RETURN_NAMES == ("video_url", "prediction_id")
    assert AtlasMagi2ReferenceToVideo.CATEGORY == "AtlasCloud/Video"
    assert AtlasMagi2ReferenceToVideo.FUNCTION == "run"


def test_model_id():
    source = inspect.getsource(AtlasMagi2ReferenceToVideo.run)
    assert f'"model": "{MODEL_ID}"' in source


def test_enums_match_published_schema():
    optional = AtlasMagi2ReferenceToVideo.INPUT_TYPES()["optional"]
    assert optional["duration"][1]["default"] == 5
    assert optional["duration"][1]["min"] == 5
    assert optional["duration"][1]["max"] == 30
    assert optional["aspect_ratio"][0] == _ASPECT_RATIOS
    assert optional["aspect_ratio"][1]["default"] == "16:9"
    # No resolution/output_format/generate_audio/watermark/return_last_frame on this endpoint.
    assert "resolution" not in optional
    assert "output_format" not in optional
    assert "generate_audio" not in optional
    assert "watermark" not in optional
    assert "return_last_frame" not in optional


def test_reference_caps_match_published_limits():
    inputs = AtlasMagi2ReferenceToVideo.INPUT_TYPES()
    assert "up to 10" in inputs["required"]["reference_images"][1]["tooltip"]
    assert "up to 5" in inputs["required"]["reference_videos"][1]["tooltip"]
    assert "up to 5" in inputs["optional"]["reference_audios"][1]["tooltip"]


def test_requires_prompt():
    with pytest.raises(RuntimeError, match="prompt is required"):
        AtlasMagi2ReferenceToVideo().run(None, "https://example.com/a.png", "", "")


def test_requires_at_least_one_reference():
    with pytest.raises(RuntimeError, match="Provide at least one reference image, video, or audio"):
        AtlasMagi2ReferenceToVideo().run(None, "", "", "a prompt")


def test_rejects_too_many_reference_videos():
    too_many_videos = "\n".join(f"https://example.com/{i}.mp4" for i in range(6))
    with pytest.raises(RuntimeError, match="At most 5 reference videos"):
        AtlasMagi2ReferenceToVideo().run(None, "", too_many_videos, "a prompt")


def test_registered():
    from src.atlascloud_comfyui.registry import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
    )

    # registry.py imports under the `atlascloud_comfyui.*` path while the tests
    # import under `src.atlascloud_comfyui.*`, so compare by name.
    assert NODE_CLASS_MAPPINGS[DISPLAY].__name__ == AtlasMagi2ReferenceToVideo.__name__
    assert NODE_DISPLAY_NAME_MAPPINGS[DISPLAY] == DISPLAY


def test_readme_lists_new_model():
    import pathlib

    readme = pathlib.Path(__file__).resolve().parents[1] / "README.md"
    assert f"| {DISPLAY} | {MODEL_ID} |" in readme.read_text(encoding="utf-8")
