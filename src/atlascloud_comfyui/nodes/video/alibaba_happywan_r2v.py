from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..auth.atlas_client_node import AtlasClientHandle


class AtlasHappyWanReferenceToVideo:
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
                    {"multiline": True, "default": "", "tooltip": "0+ image URLs/base64, one per line (up to 50)"},
                ),
                "reference_videos": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "0+ video URLs, one per line (up to 10, combined duration <= 45s)",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Describes the scene and how references are used. Cite inputs by position (image 1, video 1, audio 1, ...)",
                    },
                ),
            },
            "optional": {
                "reference_audios": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Reference audio URLs/base64, one per line (up to 10, combined duration <= 45s)",
                    },
                ),
                "resolution": (["480p", "720p", "1080p"], {"default": "1080p", "tooltip": "Resolution"}),
                "duration": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 45,
                        "tooltip": "Duration in seconds (2-45), or -1 for smart/automatic duration",
                    },
                ),
                "aspect_ratio": (
                    ["auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
                    {"default": "auto", "tooltip": "Aspect ratio (auto = model chooses from references/prompt)"},
                ),
                "generate_audio": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Generate audio track (dialogue/music/SFX); same price either way"},
                ),
                "output_format": (["mp4", "mov"], {"default": "mp4", "tooltip": "Output container format"}),
                "return_last_frame": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Also return the last frame as a JPEG"},
                ),
                "watermark": ("BOOLEAN", {"default": False, "tooltip": "Add watermark"}),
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
        resolution: str = "1080p",
        duration: int = -1,
        aspect_ratio: str = "auto",
        generate_audio: bool = True,
        output_format: str = "mp4",
        return_last_frame: bool = False,
        watermark: bool = False,
        poll_interval_sec: float = 2.0,
        timeout_sec: int = 900,
    ) -> Tuple[str, str]:
        p = (prompt or "").strip()
        if not p:
            raise RuntimeError("prompt is required for AtlasCloud HappyWan Reference-to-Video")

        ref_imgs: List[str] = [v.strip() for v in (reference_images or "").splitlines() if v.strip()]
        ref_vids: List[str] = [v.strip() for v in (reference_videos or "").splitlines() if v.strip()]
        ref_auds: List[str] = [v.strip() for v in (reference_audios or "").splitlines() if v.strip()]

        if not ref_imgs and not ref_vids and not ref_auds:
            raise RuntimeError("Provide at least one reference image, video, or audio")
        if len(ref_imgs) > 50:
            raise RuntimeError(f"At most 50 reference images are supported, got {len(ref_imgs)}")
        if len(ref_vids) > 10:
            raise RuntimeError(f"At most 10 reference videos are supported, got {len(ref_vids)}")
        if len(ref_auds) > 10:
            raise RuntimeError(f"At most 10 reference audios are supported, got {len(ref_auds)}")

        client = atlas_client.client

        payload: Dict[str, Any] = {
            "model": "alibaba/happywan/reference-to-video",
            "prompt": p,
            "resolution": resolution,
            "duration": int(duration),
            "aspect_ratio": aspect_ratio,
            "generate_audio": bool(generate_audio),
            "output_format": output_format,
            "return_last_frame": bool(return_last_frame),
            "watermark": bool(watermark),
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
