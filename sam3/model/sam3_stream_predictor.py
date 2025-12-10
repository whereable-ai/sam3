"""
SAM3 Stream Predictor - High-level interface for streaming segmentation

This module provides the main user-facing interface for streaming video
segmentation with text prompts, similar to Sam3VideoPredictor but designed
for real-time streaming use cases.
"""

import torch
import numpy as np
from PIL import Image
from typing import Dict, Any, Optional, Tuple, List

from sam3.model.sam3_stream_inference import Sam3StreamInference


class Sam3StreamPredictor:
    """
    High-level predictor for streaming video segmentation.

    Provides a simple interface combining:
    - Single-shot detection (using SAM3 image model) for initial object detection
    - Streaming tracking (using SAM3 tracker) for temporal consistency

    Usage:
        predictor = Sam3StreamPredictor(image_model, tracker)

        # Start tracking with text prompt
        masks, boxes, scores = predictor.start_tracking(image, "person")

        # Track subsequent frames
        masks, boxes, scores = predictor.track_frame(next_image)

        # Stop tracking
        predictor.stop_tracking()
    """

    def __init__(
        self,
        image_model,
        tracker,
        image_size: int = 1008,
        max_memory_frames: int = 16,
    ):
        """
        Initialize stream predictor.

        Args:
            image_model: SAM3 image model for initial detection
            tracker: SAM3 tracker model for temporal tracking
            image_size: Expected input image size
            max_memory_frames: Maximum frames to keep in tracker memory
        """
        self.image_model = image_model
        self.tracker = tracker
        self.image_size = image_size

        # Initialize image processor for single-shot detection
        from sam3.model.sam3_image_processor import Sam3Processor
        self.processor = Sam3Processor(image_model)

        # Initialize streaming inference
        self.stream_inference = Sam3StreamInference(
            tracker=tracker,
            image_size=image_size,
            max_memory_frames=max_memory_frames,
        )

        # PIL Image class reference for conversion
        self.Image = Image

    @property
    def is_tracking(self) -> bool:
        """Check if tracking is active."""
        return self.stream_inference.is_tracking

    @property
    def frame_idx(self) -> int:
        """Get current frame index."""
        return self.stream_inference.frame_idx

    def detect_objects(
        self,
        image_np: np.ndarray,
        text_prompt: str,
        threshold: float = 0.3
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Detect objects using text prompt (single-shot, no tracking).

        Args:
            image_np: RGB image (H, W, 3) uint8
            text_prompt: Text describing object to detect
            threshold: Minimum confidence threshold

        Returns:
            Tuple of (masks, boxes, scores) or (None, None, None) if no detection
        """
        try:
            # Convert to PIL Image
            image = self.Image.fromarray(image_np).convert("RGB")

            # Run single-shot detection
            state = self.processor.set_image(image)
            state = self.processor.set_text_prompt(prompt=text_prompt, state=state)

            masks = state["masks"]
            boxes = state["boxes"]
            scores = state["scores"]

            # Convert to numpy (handle BFloat16)
            masks_np = masks.detach().float().cpu().numpy()
            if masks_np.ndim == 4:
                masks_np = masks_np[:, 0]
            boxes_np = boxes.detach().float().cpu().numpy()
            scores_np = scores.detach().float().cpu().numpy()

            # Debug: print all scores
            print(f"[SAM3 Stream] detect_objects: prompt='{text_prompt}', num_detections={len(scores_np)}, scores={scores_np[:5] if len(scores_np) > 0 else 'empty'}")

            # Apply threshold
            mask = scores_np >= threshold
            if not mask.any():
                print(f"[SAM3 Stream] No detections above threshold {threshold}")
                return None, None, None

            return (
                masks_np[mask].astype(np.float32),
                boxes_np[mask].astype(np.float32),
                scores_np[mask].astype(np.float32),
            )

        except Exception as e:
            print(f"[SAM3 Stream] Detection error: {e}")
            import traceback
            traceback.print_exc()
            return None, None, None

    def start_tracking(
        self,
        image_np: np.ndarray,
        text_prompt: str,
        threshold: float = 0.3
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Start tracking with text prompt.

        Performs single-shot detection to find initial object, then
        initializes tracker for subsequent frames.

        Args:
            image_np: RGB image (H, W, 3) uint8
            text_prompt: Text describing object to track
            threshold: Minimum confidence threshold for detection

        Returns:
            Tuple of (masks, boxes, scores) or (None, None, None) if failed
        """
        # Stop any existing tracking
        if self.is_tracking:
            self.stop_tracking()

        # First, detect objects using image model
        masks_np, boxes_np, scores_np = self.detect_objects(
            image_np, text_prompt, threshold
        )

        if masks_np is None or len(masks_np) == 0:
            print(f"[SAM3 Stream] No objects detected for prompt '{text_prompt}'")
            return None, None, None

        # Convert all masks to tensors
        num_objects = len(masks_np)
        print(f"[SAM3 Stream] Detected {num_objects} objects for prompt '{text_prompt}'")

        mask_tensors = [torch.from_numpy(mask > 0.5) for mask in masks_np]
        obj_ids = list(range(1, num_objects + 1))

        # Initialize tracking with ALL detected masks at once
        track_masks, track_boxes, track_scores = self.stream_inference.add_initial_masks(
            image_np=image_np,
            masks=mask_tensors,
            obj_ids=obj_ids,
        )

        if track_masks is None:
            print(f"[SAM3 Stream] Failed to initialize tracking")
            return None, None, None

        print(f"[SAM3 Stream] Started tracking {num_objects} objects from prompt '{text_prompt}'")

        # Return initial detection results (more accurate than tracker output for first frame)
        return masks_np, boxes_np, scores_np

    def track_frame(
        self,
        image_np: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Track objects in the current frame.

        Args:
            image_np: RGB image (H, W, 3) uint8

        Returns:
            Tuple of (masks, boxes, scores) or (None, None, None) if failed
        """
        if not self.is_tracking:
            print("[SAM3 Stream] Tracking not started. Call start_tracking() first.")
            return None, None, None

        return self.stream_inference.track_single_frame(image_np)

    def stop_tracking(self):
        """Stop tracking and release resources."""
        self.stream_inference.stop_tracking()
        print("[SAM3 Stream] Tracking stopped")

    def infer(
        self,
        image_np: np.ndarray,
        text_prompt: str
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Single-shot inference without tracking (stateless).

        Args:
            image_np: RGB image (H, W, 3) uint8
            text_prompt: Text describing object to detect

        Returns:
            Tuple of (masks, boxes, scores) or (None, None, None) if failed
        """
        return self.detect_objects(image_np, text_prompt)


def build_stream_predictor(
    image_model=None,
    tracker=None,
    image_size: int = 1008,
    max_memory_frames: int = 16,
) -> Sam3StreamPredictor:
    """
    Build a stream predictor from existing models or load default models.

    Args:
        image_model: SAM3 image model (optional, loads default if None)
        tracker: SAM3 tracker model (optional, loads default if None)
        image_size: Expected input image size
        max_memory_frames: Maximum frames to keep in tracker memory

    Returns:
        Sam3StreamPredictor instance
    """
    # Load default models if not provided
    if image_model is None:
        from sam3.model_builder import build_sam3_image_model
        print("[SAM3 Stream] Loading image model...")
        image_model = build_sam3_image_model()

    if tracker is None:
        from sam3.model_builder import build_tracker
        print("[SAM3 Stream] Loading tracker model...")
        tracker = build_tracker(
            apply_temporal_disambiguation=False,
            with_backbone=True
        )
        tracker.eval()
        if torch.cuda.is_available():
            tracker = tracker.cuda()

    return Sam3StreamPredictor(
        image_model=image_model,
        tracker=tracker,
        image_size=image_size,
        max_memory_frames=max_memory_frames,
    )
