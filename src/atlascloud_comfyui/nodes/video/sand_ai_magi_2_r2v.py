from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..auth.atlas_client_node import AtlasClientHandle


class AtlasMagi2ReferenceToVideo:
    CATEGORY = "AtlasCloud/Video"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_url", "prediction_id")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "atlas_client": ("ATLAS_CLIENT",),
                "reference_images": (
                    "STRING",
                    {"multiline": True, "default": "", "tooltip": "0+ image URLs/base64, one per line (up to 10)"},
                ),
                "reference_videos": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "0+ video URLs, one per line (up to 5, 2-30s each, combined <= 30s)",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "The woman from the reference image walks through a neon-lit night "
                        "market, matching the camera movement of the reference video. Street ambience, no music.",
                        "tooltip": "Describes the scene and how references are used",
                    },
                ),
            },
            "optional": {
                "reference_audios": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Reference audio URLs, one per line (up to 5, 2-30s each, combined <= 30s)",
                    },
                ),
                "duration": (
                    "INT",
                    {"default": 5, "min": 5, "max": 30, "tooltip": "Duration in seconds (5-30)"},
                ),
                "aspect_ratio": (
                    ["16:9", "9:16", "21:9", "4:3", "3:4", "1:1"],
                    {"default": "16:9", "tooltip": "Aspect ratio"},
                ),
                "poll_interval_sec": (
                    "FLOAT",
                    {"default": 2.0, "min": 0.5, "max": 10.0, "tooltip": "Polling interval (seconds)"},
                ),
                "timeout_sec": (
                    "INT",
                    {"default": 900, "min": 30, "max": 7200, "tooltip": "Timeout (seconds)"},
                ),
            },
        }

    def run(
        self,
        atlas_client: AtlasClientHandle,
        reference_images: str,
        reference_videos: str,
        prompt: str,
        reference_audios: str = "",
        duration: int = 5,
        aspect_ratio: str = "16:9",
        poll_interval_sec: float = 2.0,
        timeout_sec: int = 900,
    ) -> Tuple[str, str]:
        p = (prompt or "").strip()
        if not p:
            raise RuntimeError("prompt is required for AtlasCloud MAGI-2 Reference-to-Video")

        ref_imgs: List[str] = [v.strip() for v in (reference_images or "").splitlines() if v.strip()]
        ref_vids: List[str] = [v.strip() for v in (reference_videos or "").splitlines() if v.strip()]
        ref_auds: List[str] = [v.strip() for v in (reference_audios or "").splitlines() if v.strip()]

        if not ref_imgs and not ref_vids and not ref_auds:
            raise RuntimeError("Provide at least one reference image, video, or audio")
        if len(ref_imgs) > 10:
            raise RuntimeError(f"At most 10 reference images are supported, got {len(ref_imgs)}")
        if len(ref_vids) > 5:
            raise RuntimeError(f"At most 5 reference videos are supported, got {len(ref_vids)}")
        if len(ref_auds) > 5:
            raise RuntimeError(f"At most 5 reference audios are supported, got {len(ref_auds)}")

        client = atlas_client.client

        payload: Dict[str, Any] = {
            "model": "sand-ai/magi-2/reference-to-video",
            "prompt": p,
            "duration": int(duration),
            "aspect_ratio": aspect_ratio,
        }

        if ref_imgs:
            payload["reference_images"] = ref_imgs
        if ref_vids:
            payload["reference_videos"] = ref_vids
        if ref_auds:
            payload["reference_audios"] = ref_auds

        prediction_id = client.generate_video(payload)
        result = client.poll_prediction(
            prediction_id,
            poll_interval_sec=float(poll_interval_sec),
            timeout_sec=float(timeout_sec),
        )

        outputs = (result.get("data") or {}).get("outputs") or []
        if not outputs:
            raise RuntimeError(f"No outputs returned for prediction {prediction_id}: {result}")

        first = outputs[0]
        if not isinstance(first, str):
            raise RuntimeError(
                f"Unexpected output type for prediction {prediction_id}: {type(first).__name__} {first!r}"
            )

        return (first, prediction_id)
