"""
SAM3 Stream Inference - Streaming version of tracker propagation

This module wraps Sam3TrackingPredictor for real-time streaming use cases.
It follows the exact same logic as propagate_in_video() but processes
frames one at a time as they arrive.
"""

import torch
import numpy as np
from typing import Dict, Any, Optional, Tuple, List


class Sam3StreamInference:
    """
    Streaming inference wrapper for SAM3 tracker.

    Follows the exact same flow as Sam3TrackingPredictor.propagate_in_video()
    but processes frames one at a time.
    """

    def __init__(
        self,
        tracker,
        image_size: int = 1008,
        image_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),  # ImageNet mean (same as video mode)
        image_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),   # ImageNet std (same as video mode)
        max_memory_frames: int = 16,
        offload_state_to_cpu: bool = False,
        fill_hole_area: int = 0,
    ):
        """
        Initialize streaming inference.

        Args:
            tracker: Sam3TrackingPredictor instance
            image_size: Expected input image size (frames will be resized to this)
            image_mean: Image normalization mean (ImageNet default)
            image_std: Image normalization std (ImageNet default)
            max_memory_frames: Maximum frames to keep in memory
            offload_state_to_cpu: Whether to offload state to CPU
            fill_hole_area: Area threshold for filling holes in masks
        """
        self.tracker = tracker
        self.image_size = image_size
        self.max_memory_frames = max_memory_frames
        self.offload_state_to_cpu = offload_state_to_cpu
        self.fill_hole_area = fill_hole_area

        # Get device from tracker
        self._device = next(tracker.parameters()).device

        # Create normalization tensors on correct device (same format as video mode)
        self.image_mean = torch.tensor(image_mean, dtype=torch.float32).view(3, 1, 1).to(self._device)
        self.image_std = torch.tensor(image_std, dtype=torch.float32).view(3, 1, 1).to(self._device)

        # Streaming state
        self._inference_state: Optional[Dict[str, Any]] = None
        self._is_tracking = False
        self._frame_idx = 0

    @property
    def device(self):
        """Get model device."""
        return self._device

    @property
    def is_tracking(self) -> bool:
        """Check if tracking is active."""
        return self._is_tracking

    @property
    def frame_idx(self) -> int:
        """Get current frame index."""
        return self._frame_idx

    def _preprocess_image(self, image_np: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for tracker.

        This matches the exact preprocessing in load_video_frames():
        1. Resize to image_size x image_size
        2. Normalize to [0, 1]
        3. Apply ImageNet mean/std normalization

        Args:
            image_np: RGB image (H, W, 3) uint8

        Returns:
            Preprocessed tensor (1, C, H, W) float, normalized and resized
        """
        if image_np.ndim != 3 or image_np.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) image, got {image_np.shape}")

        # Resize to model's expected size (same as video mode)
        from PIL import Image
        img_pil = Image.fromarray(image_np)
        img_resized = np.array(img_pil.resize((self.image_size, self.image_size)))

        # Convert to tensor: (H, W, C) -> (C, H, W) and normalize to [0, 1]
        image_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        image_tensor = image_tensor.to(self.device)

        # Normalize with mean and std (same as video mode)
        image_tensor = (image_tensor - self.image_mean) / self.image_std

        # Add batch dimension
        return image_tensor.unsqueeze(0)

    def _store_frame_and_features(self, frame_idx: int, image_tensor: torch.Tensor):
        """
        Store image and compute/cache backbone features for a frame.
        This matches the behavior of video mode's feature caching.
        """
        # Store image (remove batch dim for storage)
        self._inference_state["images"][frame_idx] = image_tensor.squeeze(0)

        # Compute backbone features
        backbone_out = self.tracker.forward_image(image_tensor)

        # Cache features (same format as video mode)
        self._inference_state["cached_features"][frame_idx] = (image_tensor, backbone_out)

    @torch.inference_mode()
    def add_initial_mask(
        self,
        image_np: np.ndarray,
        mask: torch.Tensor,
        obj_id: int = 1
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Add initial mask to start tracking (single object).
        For multiple objects, use add_initial_masks() instead.
        """
        # Convert single mask to list and call add_initial_masks
        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(mask)
        return self.add_initial_masks(image_np, [mask], [obj_id])

    @torch.inference_mode()
    def add_initial_masks(
        self,
        image_np: np.ndarray,
        masks: List[torch.Tensor],
        obj_ids: Optional[List[int]] = None
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Add multiple initial masks to start tracking.

        This follows the flow:
        1. init_state() - Initialize tracker state
        2. add_new_mask() for each object - Add all initial masks
        3. propagate_in_video_preflight() - Consolidate and encode memory

        Args:
            image_np: RGB image (H, W, 3) uint8
            masks: List of binary mask tensors (H, W) indicating objects to track
            obj_ids: Optional list of object IDs (default: 1, 2, 3, ...)

        Returns:
            Tuple of (masks_np, boxes_np, scores_np) or (None, None, None) if failed
        """
        if len(masks) == 0:
            return None, None, None

        # Default obj_ids: 1, 2, 3, ...
        if obj_ids is None:
            obj_ids = list(range(1, len(masks) + 1))

        h, w = image_np.shape[:2]

        # Step 1: Initialize inference state using tracker's init_state
        self._inference_state = self.tracker.init_state(
            video_height=h,
            video_width=w,
            num_frames=100000,  # Large number for streaming
            offload_video_to_cpu=False,
            offload_state_to_cpu=self.offload_state_to_cpu,
        )

        # Stream mode: init_state doesn't create images dict when video_path is None
        # We need to create it for storing frames manually
        if "images" not in self._inference_state:
            self._inference_state["images"] = {}

        # Step 2: Preprocess and store first frame with features
        image_tensor = self._preprocess_image(image_np)
        self._store_frame_and_features(0, image_tensor)

        try:
            # Step 3: Add ALL masks using tracker's add_new_mask
            out_obj_ids = None
            out_masks = None

            for mask, obj_id in zip(masks, obj_ids):
                # Prepare mask
                if not isinstance(mask, torch.Tensor):
                    mask = torch.from_numpy(mask)
                mask = mask.to(self.device)
                binary_mask = (mask > 0.5).float()

                # Add mask - this internally calls _run_single_frame_inference with run_mem_encoder=False
                # and stores result in temp_output_dict_per_obj
                _, out_obj_ids, _, out_masks = self.tracker.add_new_mask(
                    inference_state=self._inference_state,
                    frame_idx=0,
                    obj_id=obj_id,
                    mask=binary_mask,
                )

            # Step 4: Run preflight to consolidate temp outputs and encode memory
            # This is critical - it runs memory encoder on ALL initial masks
            self.tracker.propagate_in_video_preflight(
                self._inference_state,
                run_mem_encoder=True,
            )

            self._is_tracking = True
            self._frame_idx = 1

            # Convert output masks to numpy
            masks_np = out_masks.float().cpu().numpy()
            if masks_np.ndim == 4:
                masks_np = masks_np[:, 0]  # (N, H, W)

            # Generate boxes from masks
            boxes_np = self._masks_to_boxes(masks_np)
            scores_np = np.ones(len(out_obj_ids), dtype=np.float32)

            print(f"[SAM3 Stream] Initialized tracking with {len(obj_ids)} objects")
            return masks_np.astype(np.float32), boxes_np, scores_np

        except Exception as e:
            print(f"[SAM3 Stream] add_initial_masks error: {e}")
            import traceback
            traceback.print_exc()
            self.reset_state()
            return None, None, None

    @torch.inference_mode()
    def track_single_frame(
        self,
        image_np: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Track objects in the current frame.

        This follows the exact same logic as one iteration of propagate_in_video():
        1. Check if frame is already processed (skip if so)
        2. Run _run_single_frame_inference with run_mem_encoder=True
        3. Store output in output_dict
        4. Call _add_output_per_object

        Args:
            image_np: RGB image (H, W, 3) uint8

        Returns:
            Tuple of (masks_np, boxes_np, scores_np) or (None, None, None) if failed
        """
        if not self._is_tracking or self._inference_state is None:
            return None, None, None

        frame_idx = self._frame_idx
        output_dict = self._inference_state["output_dict"]
        consolidated_frame_inds = self._inference_state["consolidated_frame_inds"]
        obj_ids = self._inference_state["obj_ids"]
        batch_size = self.tracker._get_obj_num(self._inference_state)

        if batch_size == 0:
            return None, None, None

        # Verify we have conditioning frames
        if len(output_dict["cond_frame_outputs"]) == 0:
            return None, None, None

        try:
            # Step 1: Store current frame and compute features
            image_tensor = self._preprocess_image(image_np)
            self._store_frame_and_features(frame_idx, image_tensor)

            # Step 2: Check if this frame is already processed
            # (same logic as propagate_in_video)
            if frame_idx in consolidated_frame_inds["cond_frame_outputs"]:
                storage_key = "cond_frame_outputs"
                current_out = output_dict[storage_key][frame_idx]
                pred_masks = current_out["pred_masks"]
            elif frame_idx in consolidated_frame_inds["non_cond_frame_outputs"]:
                storage_key = "non_cond_frame_outputs"
                current_out = output_dict[storage_key][frame_idx]
                pred_masks = current_out["pred_masks"]
            else:
                # Step 3: New frame - run inference
                # This is the main case for streaming
                storage_key = "non_cond_frame_outputs"

                current_out, pred_masks = self.tracker._run_single_frame_inference(
                    inference_state=self._inference_state,
                    output_dict=output_dict,
                    frame_idx=frame_idx,
                    batch_size=batch_size,
                    is_init_cond_frame=False,
                    point_inputs=None,
                    mask_inputs=None,
                    reverse=False,
                    run_mem_encoder=True,  # Encode memory for next frame
                )

                # Store output for future frames' memory
                output_dict[storage_key][frame_idx] = current_out

            # Step 4: Update per-object outputs (same as propagate_in_video)
            self.tracker._add_output_per_object(
                self._inference_state, frame_idx, current_out, storage_key
            )

            # Mark frame as tracked
            self._inference_state["frames_already_tracked"][frame_idx] = {"reverse": False}

            # Step 5: Resize masks to original video resolution
            _, video_res_masks = self.tracker._get_orig_video_res_output(
                self._inference_state, pred_masks
            )

            # Apply sigmoid to convert logits to probabilities
            video_res_masks = torch.sigmoid(video_res_masks)

            # Convert to numpy
            masks_np = video_res_masks.float().cpu().numpy()
            if masks_np.ndim == 4:
                masks_np = masks_np[:, 0]  # (N, H, W)

            # Generate boxes from masks
            boxes_np = self._masks_to_boxes(masks_np)

            # Get object scores
            obj_scores = current_out["object_score_logits"]
            scores_np = torch.sigmoid(obj_scores).float().cpu().numpy().flatten()

            # Memory cleanup for long-running streams
            self._cleanup_old_frames()

            self._frame_idx += 1

            return masks_np.astype(np.float32), boxes_np, scores_np.astype(np.float32)

        except Exception as e:
            print(f"[SAM3 Stream] track_single_frame error: {e}")
            import traceback
            traceback.print_exc()
            self._frame_idx += 1
            return None, None, None

    def _masks_to_boxes(self, masks_np: np.ndarray) -> np.ndarray:
        """Convert masks to bounding boxes."""
        boxes_list = []
        for mask in masks_np:
            ys, xs = np.where(mask > 0.5)
            if len(ys) > 0:
                x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
                boxes_list.append([x1, y1, x2, y2])
            else:
                boxes_list.append([0, 0, 0, 0])

        return np.array(boxes_list, dtype=np.float32) if boxes_list else np.zeros((0, 4), dtype=np.float32)

    def _cleanup_old_frames(self):
        """Clean up old frame data to prevent unbounded memory growth."""
        if self._inference_state is None:
            return

        keep_frames = self.max_memory_frames
        if self._frame_idx <= keep_frames:
            return

        cutoff = self._frame_idx - keep_frames

        # Clean up stored images
        images = self._inference_state.get("images", {})
        frames_to_remove = [idx for idx in images.keys() if idx < cutoff]
        for idx in frames_to_remove:
            del images[idx]

        # Clean up cached features
        cached_features = self._inference_state.get("cached_features", {})
        frames_to_remove = [idx for idx in cached_features.keys() if idx < cutoff]
        for idx in frames_to_remove:
            del cached_features[idx]

        # Clean up non_cond_frame_outputs (keep cond_frame_outputs)
        output_dict = self._inference_state.get("output_dict", {})
        if "non_cond_frame_outputs" in output_dict:
            frames_to_remove = [idx for idx in output_dict["non_cond_frame_outputs"].keys() if idx < cutoff]
            for idx in frames_to_remove:
                del output_dict["non_cond_frame_outputs"][idx]

        # Clean up per-object outputs
        output_dict_per_obj = self._inference_state.get("output_dict_per_obj", {})
        for obj_dict in output_dict_per_obj.values():
            if "non_cond_frame_outputs" in obj_dict:
                frames_to_remove = [idx for idx in obj_dict["non_cond_frame_outputs"].keys() if idx < cutoff]
                for idx in frames_to_remove:
                    del obj_dict["non_cond_frame_outputs"][idx]

    def reset_state(self):
        """Reset all streaming state."""
        self._inference_state = None
        self._is_tracking = False
        self._frame_idx = 0

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def stop_tracking(self):
        """Stop tracking and release resources."""
        self.reset_state()

    def get_object_count(self) -> int:
        """Get number of objects being tracked."""
        if self._inference_state is None:
            return 0
        return self.tracker._get_obj_num(self._inference_state)
