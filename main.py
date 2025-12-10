import argparse
import os
import sys
import time

import torch
from PIL import Image


def _ensure_local_repo_on_path() -> None:
	"""Allow running without `pip install` by adding repo root to sys.path."""
	repo_root = os.path.dirname(os.path.abspath(__file__))
	pkg_dir = os.path.join(repo_root, "sam3")
	if os.path.isdir(pkg_dir) and repo_root not in sys.path:
		sys.path.insert(0, repo_root)


_ensure_local_repo_on_path()

#################################### For Image ####################################
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
def _maybe_sync():
	if torch.cuda.is_available():
		torch.cuda.synchronize()


def save_inference_result(image_path, masks, boxes, scores, out_path, alpha=0.45):
	"""Save an overlay of masks and boxes on the input image.

	- `masks`: torch.BoolTensor or torch.Tensor (N,1,H,W) or (N,H,W)
	- `boxes`: torch.Tensor (N,4) in pixel coords (x0,y0,x1,y1)
	- `scores`: torch.Tensor (N,)
	"""
	from PIL import ImageDraw, ImageFont
	import numpy as np

	# Load base image
	base = Image.open(image_path).convert("RGBA")
	img_w, img_h = base.size

	# Prepare masks numpy array
	if isinstance(masks, torch.Tensor):
		masks_np = masks.detach().cpu().numpy()
	else:
		masks_np = np.array(masks)

	# normalize shapes to (N, H, W)
	if masks_np.ndim == 4:
		# (N,1,H,W)
		masks_np = masks_np[:, 0]

	if masks_np.ndim == 2:
		masks_np = masks_np[None, ...]

	n = masks_np.shape[0]

	# Create an accumulator for overlays
	composite = base.copy()

	# random-ish deterministic colors
	import colorsys
	def _color_for_idx(i):
		h = (i * 0.618033988749895) % 1.0
		r, g, b = colorsys.hsv_to_rgb(h, 0.6, 0.95)
		return int(r * 255), int(g * 255), int(b * 255)

	for i in range(n):
		mask = masks_np[i]
		if mask.dtype != np.bool_:
			mask = mask > 0.5

		if mask.sum() == 0:
			continue

		color = _color_for_idx(i)

		# create RGBA layer for this mask
		mask_img = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
		mask_px = mask.astype(np.uint8) * int(255 * alpha)
		mask_layer = Image.fromarray(np.stack([np.full_like(mask_px, color[0]), np.full_like(mask_px, color[1]), np.full_like(mask_px, color[2]), mask_px], axis=2), mode="RGBA")

		# composite onto accumulator
		composite = Image.alpha_composite(composite, mask_layer)

	# Draw boxes and scores on top
	draw = ImageDraw.Draw(composite)
	try:
		font = ImageFont.load_default()
	except Exception:
		font = None

	if isinstance(boxes, torch.Tensor):
		boxes_np = boxes.detach().cpu().numpy()
	else:
		boxes_np = np.array(boxes)

	if isinstance(scores, torch.Tensor):
		scores_np = scores.detach().cpu().numpy()
	else:
		scores_np = np.array(scores)

	for i, box in enumerate(boxes_np):
		x0, y0, x1, y1 = [float(v) for v in box]
		color = _color_for_idx(i)
		draw.rectangle([x0, y0, x1, y1], outline=color + (255,), width=2)
		# txt = f"{scores_np[i]:.2f}"
		# text_pos = (x0 + 3, max(0, y0 - 10))
		# draw.text(text_pos, txt, fill=color + (255,), font=font)

	# Save
	composite.convert("RGB").save(out_path)
	return out_path


def main():
	parser = argparse.ArgumentParser(description="Measure inference time for SAM3 image model")
	parser.add_argument("--image", type=str, default="<YOUR_IMAGE_PATH.jpg>", help="Path to the image file")
	parser.add_argument("--prompt", type=str, default="masking a humans", help="Text prompt to send to the model")
	parser.add_argument("--runs", type=int, default=5, help="Number of timed runs to average (for prompt inference)")
	parser.add_argument("--warmup", type=int, default=1, help="Number of warmup runs before timing")
	parser.add_argument("--out", type=str, default="inference_result.png", help="Path to save the output visualization image")
	parser.add_argument("--threshold", type=float, default=None, help="Confidence threshold for masks (overrides default)")
	args = parser.parse_args()

	# Load the model
	model = build_sam3_image_model()
	processor = Sam3Processor(model)

	# Load an image
	image = Image.open(args.image)
	# Ensure image is RGB (remove alpha channel if present). torchvision transforms expect 3 channels.
	if image.mode != "RGB":
		image = image.convert("RGB")

	# Measure set_image time (single run + optional repeats)
	_maybe_sync()
	t0 = time.perf_counter()
	inference_state = processor.set_image(image)
	_maybe_sync()
	t1 = time.perf_counter()
	set_image_time_ms = (t1 - t0) * 1000.0
	print(f"set_image: {set_image_time_ms:.2f} ms")

	# apply threshold override if provided
	if args.threshold is not None:
		print(f"Setting confidence threshold to {args.threshold}")
		inference_state = processor.set_confidence_threshold(args.threshold, state=inference_state)

	# Warmup runs for prompt inference
	for _ in range(max(0, args.warmup)):
		_maybe_sync()
		_ = processor.set_text_prompt(state=inference_state, prompt=args.prompt)
		_maybe_sync()

	# Timed prompt runs
	times = []
	for i in range(args.runs):
		_maybe_sync()
		t0 = time.perf_counter()
		output = processor.set_text_prompt(state=inference_state, prompt=args.prompt)
		_maybe_sync()
		t1 = time.perf_counter()
		elapsed_ms = (t1 - t0) * 1000.0
		times.append(elapsed_ms)
		print(f"run {i+1}/{args.runs}: {elapsed_ms:.2f} ms")

	avg = sum(times) / len(times) if times else 0.0
	print(f"prompt inference average over {len(times)} runs: {avg:.2f} ms")

	# Get the masks, bounding boxes, and scores from the last output
	masks, boxes, scores = output["masks"], output["boxes"], output["scores"]

	# debug: report number of detections
	n_masks = 0
	if isinstance(masks, torch.Tensor):
		n_masks = masks.shape[0]
	else:
		try:
			n_masks = len(masks)
		except Exception:
			n_masks = 0
	print(f"Detected {n_masks} masks")
	if n_masks == 0:
		print("No masks detected — trying fallback: visualize top-scoring predictions regardless of threshold.")
		# Fallback: temporarily set processor confidence to -1 to get all predictions
		try:
			orig_thresh = processor.confidence_threshold
			processor.confidence_threshold = -1.0
			# use a shallow copy of state so we don't clobber the original
			_state = dict(inference_state)
			full_state = processor._forward_grounding(_state)
			processor.confidence_threshold = orig_thresh
			# Extract unfiltered masks/boxes/scores
			uf_masks = full_state.get("masks")
			uf_boxes = full_state.get("boxes")
			uf_scores = full_state.get("scores")
			# select top-k predictions by score
			top_k = 5
			if uf_scores is not None and hasattr(uf_scores, "shape"):
				try:
					if isinstance(uf_scores, torch.Tensor):
						vals, idx = torch.topk(uf_scores, min(top_k, uf_scores.shape[0]))
						sel_masks = uf_masks[idx]
						sel_boxes = uf_boxes[idx]
						sel_scores = vals
					else:
						# numpy arrays
						import numpy as _np
						uf_scores_np = _np.array(uf_scores)
						sel_idx = _np.argsort(-uf_scores_np)[:top_k]
						sel_masks = _np.array(uf_masks)[sel_idx]
						sel_boxes = _np.array(uf_boxes)[sel_idx]
						sel_scores = _np.array(uf_scores)[sel_idx]
				except Exception:
					# cannot select, fallback to all
					sel_masks, sel_boxes, sel_scores = uf_masks, uf_boxes, uf_scores
			else:
				sel_masks, sel_boxes, sel_scores = uf_masks, uf_boxes, uf_scores

			# save fallback visualization with suffix (use args.out as base)
			out_fallback = args.out
			if isinstance(out_fallback, str) and "." in out_fallback:
				parts = out_fallback.rsplit(".", 1)
				out_fallback = parts[0] + "_unfiltered." + parts[1]
			try:
				save_inference_result(args.image, sel_masks, sel_boxes, sel_scores, out_fallback)
				print(f"Saved fallback visualization to: {out_fallback}")
			except Exception as e:
				print(f"Fallback save failed: {e}")
		except Exception as e:
			print(f"Fallback failed: {e}")
		# and still notify user to try lower threshold or different prompt
		print("Also try lowering --threshold further or changing the prompt.")

	# Save visualization
	save_path = args.out
	try:
		save_inference_result(args.image, masks, boxes, scores, save_path)
		print(f"Saved inference visualization to: {save_path}")
	except Exception as e:
		print(f"Failed to save inference visualization: {e}")

	# Optionally return values if used programmatically
	return {
		"set_image_ms": set_image_time_ms,
		"prompt_runs_ms": times,
		"masks": masks,
		"boxes": boxes,
		"scores": scores,
	}


if __name__ == "__main__":
	main()
