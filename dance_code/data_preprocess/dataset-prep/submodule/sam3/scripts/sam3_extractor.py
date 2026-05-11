#!/usr/bin/env python3
"""
SAM3 Mask Extractor Class
Reusable class that loads the model once and can process multiple frames.

Supports multiple text prompts with individual confidence thresholds:
- Multiple foreground prompts: each processed independently, then combined (union)
- Multiple background prompts: each processed independently, combined, then subtracted
"""

import sys
import time
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import cv2
from typing import List, Dict, Optional, Tuple, Any

# Add sam3 to path
sam3_root = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(sam3_root))

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_video_model
import shutil
import tempfile


# Exit code that signals the job encountered a CUDA error and should be retried
CUDA_ERROR_EXIT_CODE = 77

# Color palette for visualizing multiple prompts
PROMPT_COLORS = [
    np.array([255, 0, 0], dtype=np.uint8),     # Red
    np.array([0, 0, 255], dtype=np.uint8),     # Blue
    np.array([0, 255, 0], dtype=np.uint8),     # Green
    np.array([255, 255, 0], dtype=np.uint8),   # Yellow
    np.array([255, 0, 255], dtype=np.uint8),   # Magenta
    np.array([0, 255, 255], dtype=np.uint8),   # Cyan
    np.array([255, 128, 0], dtype=np.uint8),   # Orange
    np.array([128, 0, 255], dtype=np.uint8),   # Purple
]

BG_PROMPT_COLORS = [
    np.array([128, 128, 128], dtype=np.uint8), # Gray
    np.array([128, 0, 0], dtype=np.uint8),     # Dark red
    np.array([0, 128, 0], dtype=np.uint8),     # Dark green
    np.array([0, 0, 128], dtype=np.uint8),     # Dark blue
    np.array([128, 128, 0], dtype=np.uint8),   # Olive
    np.array([128, 0, 128], dtype=np.uint8),   # Dark magenta
    np.array([0, 128, 128], dtype=np.uint8),   # Teal
    np.array([64, 64, 64], dtype=np.uint8),    # Dark gray
]


def is_cuda_error(exception):
    """Check if an exception is a CUDA-related error."""
    error_str = str(exception).lower()
    cuda_keywords = [
        'cuda error',
        'cuda out of memory',
        'illegal memory access',
        'device-side assert',
        'cublas',
        'cudnn',
        'nccl',
    ]
    return any(keyword in error_str for keyword in cuda_keywords)


def get_largest_connected_component(mask):
    """Keep only the largest connected region in a binary mask."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:  # Only background
        return mask
    # Find largest component (excluding background label 0)
    largest_label = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    return ((labels == largest_label) * 255).astype(np.uint8)


def filter_connected_components_by_size(mask, min_component_ratio=0.01):
    """
    Keep all connected components above a minimum size threshold.

    Args:
        mask: Binary mask (H, W) with values 0 or 255
        min_component_ratio: Minimum component size as ratio of the largest component.
                            Components with area >= (largest_area * min_component_ratio) are kept.
                            Default 0.01 (1% of largest component).
                            Set to 1.0 to keep only the largest (equivalent to LCC).
                            Set to 0.0 to keep all components.

    Returns:
        Filtered binary mask with small components removed
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:  # Only background
        return mask

    # Get areas of all components (excluding background at index 0)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_area = areas.max()

    # Calculate minimum area threshold
    min_area = largest_area * min_component_ratio

    # Create output mask
    result = np.zeros_like(mask)

    # Keep all components above threshold
    for label_idx in range(1, num_labels):
        component_area = stats[label_idx, cv2.CC_STAT_AREA]
        if component_area >= min_area:
            result[labels == label_idx] = 255

    return result


def morphological_close(mask, kernel_size=0):
    """
    Apply morphological closing to bridge gaps between nearby mask regions.

    Morphological closing = dilation followed by erosion.
    This connects nearby components without significantly changing the overall shape.

    Args:
        mask: Binary mask (H, W) with values 0 or 255
        kernel_size: Size of the circular structuring element in pixels.
                    Gaps smaller than ~2x kernel_size will be bridged.
                    Set to 0 to disable (default).

    Returns:
        Mask with nearby regions connected
    """
    if kernel_size <= 0:
        return mask

    # Create circular structuring element
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    # Apply morphological closing (dilation then erosion)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return closed


# ==============================================================================
# Shared Utility Functions
# ==============================================================================

def _resolve_sam3_paths(checkpoint_path=None):
    """
    Resolve SAM3 checkpoint and BPE paths.

    Args:
        checkpoint_path: Optional custom checkpoint path

    Returns:
        Tuple of (checkpoint_path, bpe_path) as Path objects

    Raises:
        FileNotFoundError: If checkpoint doesn't exist
    """
    sam3_root_path = Path(__file__).parent.parent.absolute()
    bpe_path = sam3_root_path / "assets" / "bpe_simple_vocab_16e6.txt.gz"

    if checkpoint_path:
        ckpt_path = Path(checkpoint_path)
    else:
        ckpt_path = sam3_root_path / "sam3.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    return ckpt_path, bpe_path


def _setup_cuda_optimizations(verbose=True):
    """
    Setup CUDA TF32 optimizations if available.

    Args:
        verbose: Whether to print status messages

    Returns:
        bool: True if CUDA is available, False otherwise
    """
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if verbose:
            print("CUDA optimizations enabled (TF32 matmul/cudnn)")
    else:
        if verbose:
            print("Warning: CUDA not available, running on CPU")
    return use_cuda


def handle_cuda_error(exception, context, cleanup_fn=None):
    """
    Handle CUDA errors with standardized logging and optional cleanup.

    If the exception is a CUDA error, logs details and exits with CUDA_ERROR_EXIT_CODE.
    If not a CUDA error, does nothing (caller should handle normally).

    Args:
        exception: The caught exception
        context: Context string for error message (e.g., "Frame: image.png")
        cleanup_fn: Optional cleanup function to call before exit

    Returns:
        None (only returns if not a CUDA error)
    """
    if not is_cuda_error(exception):
        return

    print(f"\n{'='*60}")
    print(f"FATAL: CUDA error detected - exiting for job retry")
    print(f"Error: {exception}")
    print(f"Context: {context}")
    print(f"{'='*60}\n")

    if cleanup_fn:
        try:
            cleanup_fn()
        except Exception:
            pass

    sys.exit(CUDA_ERROR_EXIT_CODE)


def draw_outlined_text(img, text, position, color=(0, 0, 0), scale=0.5,
                       thickness=1, outline_color=(255, 255, 255), outline_thickness=2,
                       font=cv2.FONT_HERSHEY_SIMPLEX):
    """
    Draw text with an outline (white background, colored foreground).

    Args:
        img: Image to draw on (modified in place)
        text: Text string to draw
        position: (x, y) tuple for text position
        color: Text color as (B, G, R) or tuple
        scale: Font scale
        thickness: Text thickness
        outline_color: Outline color (default white)
        outline_thickness: Outline thickness (default 2)
        font: OpenCV font constant
    """
    # Convert numpy arrays to tuples for cv2
    if hasattr(color, 'tolist'):
        color = tuple(color.tolist())
    if hasattr(outline_color, 'tolist'):
        outline_color = tuple(outline_color.tolist())

    # Draw outline first (thicker, lighter color)
    cv2.putText(img, text, position, font, scale, outline_color, outline_thickness)
    # Draw main text on top
    cv2.putText(img, text, position, font, scale, color, thickness)


class SAM3MaskExtractor:
    """
    Reusable SAM3 mask extractor that loads the model once.

    Usage:
        extractor = SAM3MaskExtractor()
        extractor.process_frame(frame_path, text_prompt, ...)
    """

    def __init__(self, checkpoint_path=None, confidence_threshold=0.25):
        """
        Initialize SAM3 model.

        Args:
            checkpoint_path: Path to SAM3 checkpoint (default: sam3.pt in sam3 root)
            confidence_threshold: Initial confidence threshold for detections
        """
        self.confidence_threshold = confidence_threshold

        # Setup paths and validate checkpoint
        self.checkpoint_path, self.bpe_path = _resolve_sam3_paths(checkpoint_path)

        # Initialize model
        print("Loading SAM3 model...")
        self.model = build_sam3_image_model(
            bpe_path=str(self.bpe_path),
            checkpoint_path=str(self.checkpoint_path),
            load_from_HF=False
        )
        self.processor = Sam3Processor(self.model, confidence_threshold=confidence_threshold)

        # Enable CUDA optimizations
        self.use_cuda = _setup_cuda_optimizations()

        # Counter for periodic cache cleanup
        self._images_processed = 0
        self._cache_cleanup_interval = 50  # Empty cache every N images

        print("SAM3 model loaded successfully")

    def process_frame(
        self,
        frame_path,
        prompts: List[Dict[str, Any]],
        bg_prompts: Optional[List[Dict[str, Any]]] = None,
        bg_subtract_threshold: float = 0.1,
        min_fallback_score: float = 0.005,
        min_component_ratio: float = 1.0,
        morph_close_size: int = 0,
        save_overlays: bool = False,
        single_camera: Optional[str] = None,
    ):
        """
        Process a single frame directory with multiple text prompts.

        Args:
            frame_path: Path to frame directory containing images_with_bg folder
            prompts: List of foreground prompt configs, each with:
                     - text_prompt: str
                     - confidence_threshold: float (default: 0.25)
                     - score_ratio: float (default: 0.3)
            bg_prompts: List of background prompt configs, each with:
                        - text_prompt: str
                        - min_confidence: float (default: 0.2)
            bg_subtract_threshold: Apply background subtraction when min_fallback_score < this
            min_fallback_score: Minimum absolute score in fallback mode
            min_component_ratio: Minimum component size as ratio of largest component (0.0-1.0).
                                1.0 = keep only largest (default), 0.0 = keep all components.
            morph_close_size: Kernel size for morphological closing to bridge gaps (pixels).
                             0 = disabled (default). Try 20-50 to connect nearby regions.
            save_overlays: Whether to save overlay visualizations
            single_camera: If specified, only process this camera ID (e.g., '1362')
        """
        frame_path = Path(frame_path)
        input_dir = frame_path / "images_with_bg"
        mask_dir = frame_path / "masks"
        annotated_dir = frame_path / "annotated"

        # Create output directories
        mask_dir.mkdir(exist_ok=True)
        if save_overlays:
            annotated_dir.mkdir(exist_ok=True)

        if not input_dir.exists():
            print(f"Error: Input directory not found: {input_dir}")
            return False

        # Get all image files, optionally filtered to single camera
        image_files = sorted([f for f in input_dir.iterdir() if f.suffix.lower() == '.png'])
        if single_camera is not None:
            image_files = [f for f in image_files if f.stem == single_camera]

        if len(image_files) == 0:
            print(f"Warning: No PNG images found in {input_dir}")
            return True

        # Process each image
        for img_file in image_files:
            self._process_single_image(
                img_file=img_file,
                mask_dir=mask_dir,
                annotated_dir=annotated_dir,
                prompts=prompts,
                bg_prompts=bg_prompts,
                bg_subtract_threshold=bg_subtract_threshold,
                min_fallback_score=min_fallback_score,
                min_component_ratio=min_component_ratio,
                morph_close_size=morph_close_size,
                save_overlays=save_overlays
            )

        return True

    def _process_single_image(
        self,
        img_file,
        mask_dir,
        annotated_dir,
        prompts: List[Dict[str, Any]],
        bg_prompts: Optional[List[Dict[str, Any]]],
        bg_subtract_threshold: float,
        min_fallback_score: float,
        min_component_ratio: float,
        morph_close_size: int,
        save_overlays: bool
    ):
        """
        Process a single image file with multiple prompts.

        Algorithm:
        1. Process each foreground prompt independently
        2. Combine all foreground masks using union (OR)
        3. Apply connected component filtering to combined mask
        4. If min_prompt_fallback_score < bg_subtract_threshold, process background prompts
        5. Subtract combined background mask from foreground
        6. Generate annotated overlays with prompt labels
        """
        img_name = img_file.stem

        try:
            # Load image
            image = Image.open(img_file).convert("RGB")
            width, height = image.size
            img_np = np.array(image)

            # Phase 1: Process each foreground prompt independently
            all_fg_masks = []
            all_fg_annotations = []  # For visualization: list of {prompt, detections: [{mask, box, score}]}
            min_prompt_fallback_score = float('inf')

            for prompt_idx, prompt_config in enumerate(prompts):
                text_prompt = prompt_config.get('text_prompt', "A human in the foreground.")
                confidence_threshold = prompt_config.get('confidence_threshold', self.confidence_threshold)
                score_ratio = prompt_config.get('score_ratio', 0.3)

                mask, annotations, fallback_score = self._process_single_prompt(
                    image=image,
                    text_prompt=text_prompt,
                    confidence_threshold=confidence_threshold,
                    score_ratio=score_ratio,
                    min_fallback_score=min_fallback_score,
                )

                all_fg_masks.append(mask)
                all_fg_annotations.append({
                    'prompt': text_prompt,
                    'prompt_idx': prompt_idx,
                    'detections': annotations,
                    'is_fallback': fallback_score is not None
                })

                if fallback_score is not None:
                    min_prompt_fallback_score = min(min_prompt_fallback_score, fallback_score)

            # Phase 2: Combine all foreground masks using union (OR)
            combined_fg = np.zeros((height, width), dtype=np.uint8)
            for mask in all_fg_masks:
                if mask is not None:
                    combined_fg = np.maximum(combined_fg, mask)

            # Check if we have any valid masks
            if np.sum(combined_fg) == 0:
                print(f"No objects found in {img_file.name} from any prompt, creating empty mask")
                empty_mask = np.zeros((height, width), dtype=np.uint8)
                cv2.imwrite(str(mask_dir / f"{img_name}.png"), empty_mask)
                if save_overlays:
                    self._save_empty_overlay(img_np, annotated_dir, img_name, prompts)
                return

            # Phase 2.5: Apply morphological closing to bridge gaps between nearby regions
            if morph_close_size > 0:
                combined_fg = morphological_close(combined_fg, morph_close_size)

            # Phase 3: Filter connected components by size
            combined_fg = filter_connected_components_by_size(combined_fg, min_component_ratio)

            # Phase 4: Process background prompts if threshold triggered
            all_bg_annotations = []
            if bg_prompts and min_prompt_fallback_score < bg_subtract_threshold:
                combined_bg = np.zeros((height, width), dtype=np.uint8)

                for bg_idx, bg_config in enumerate(bg_prompts):
                    bg_text_prompt = bg_config.get('text_prompt', "background")
                    bg_min_conf = bg_config.get('min_confidence', 0.2)

                    bg_mask, bg_annotations = self._process_bg_prompt(
                        image=image,
                        bg_prompt=bg_text_prompt,
                        bg_min_confidence=bg_min_conf,
                    )

                    if bg_mask is not None:
                        combined_bg = np.maximum(combined_bg, bg_mask)
                        all_bg_annotations.append({
                            'prompt': bg_text_prompt,
                            'prompt_idx': bg_idx,
                            'detections': bg_annotations
                        })

                # Phase 5: Subtract combined background from foreground (with overlap check)
                if np.sum(combined_bg) > 0:
                    combined_fg = self._subtract_bg_with_overlap_check(
                        combined_fg, combined_bg, img_file.name
                    )

            # Final component filtering after background subtraction
            combined_fg = filter_connected_components_by_size(combined_fg, min_component_ratio)

            # Save combined mask
            cv2.imwrite(str(mask_dir / f"{img_name}.png"), combined_fg)

            # Phase 6: Save annotated overlays with prompt labels
            if save_overlays:
                self._save_multi_prompt_overlay(
                    img_np=img_np,
                    combined_mask=combined_fg,
                    fg_annotations=all_fg_annotations,
                    bg_annotations=all_bg_annotations,
                    annotated_dir=annotated_dir,
                    img_name=img_name
                )

        except Exception as e:
            print(f"Error processing {img_file.name}: {e}")
            handle_cuda_error(e, f"Frame: {img_file.name}")

            # For non-CUDA errors, create empty mask and continue
            try:
                image = Image.open(img_file)
                w, h = image.size
                cv2.imwrite(str(mask_dir / f"{img_name}.png"), np.zeros((h, w), dtype=np.uint8))
            except:
                pass

        # Periodic CUDA cache cleanup to reduce memory fragmentation
        self._images_processed += 1
        if self.use_cuda and self._images_processed % self._cache_cleanup_interval == 0:
            torch.cuda.empty_cache()

    def _process_single_prompt(
        self,
        image: Image.Image,
        text_prompt: str,
        confidence_threshold: float,
        score_ratio: float,
        min_fallback_score: float,
    ) -> Tuple[Optional[np.ndarray], List[Dict], Optional[float]]:
        """
        Process a single text prompt and return mask + annotations.

        Returns:
            mask: Binary mask (H, W) with values 0 or 255, or None if no detections
            annotations: List of detection dicts with {mask, box, score} for visualization
            fallback_score: The max score if fallback mode was used, None if normal mode
        """
        width, height = image.size
        annotations = []
        fallback_score = None

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_cuda):
            # Set confidence threshold for this prompt
            self.processor.set_confidence_threshold(confidence_threshold)

            # Run SAM3
            inference_state = self.processor.set_image(image)
            self.processor.reset_all_prompts(inference_state)
            inference_state = self.processor.set_text_prompt(state=inference_state, prompt=text_prompt)

            masks = inference_state.get("masks", None)
            boxes = inference_state.get("boxes", None)
            scores = inference_state.get("scores", None)

            is_fallback = False

            if masks is None or len(masks) == 0:
                # No detections passed threshold - retry with very low threshold
                self.processor.set_confidence_threshold(0.001)
                inference_state = self.processor.set_image(image)
                self.processor.reset_all_prompts(inference_state)
                inference_state = self.processor.set_text_prompt(state=inference_state, prompt=text_prompt)

                masks_logits = inference_state.get("masks_logits", None)
                boxes = inference_state.get("boxes", None)
                scores = inference_state.get("scores", None)

                # Restore confidence threshold
                self.processor.set_confidence_threshold(confidence_threshold)

                if masks_logits is not None and len(masks_logits) > 0:
                    max_score = scores.max().item()
                    relative_threshold = max(max_score * score_ratio, min_fallback_score)

                    keep_indices = torch.where(scores >= relative_threshold)[0]

                    if len(keep_indices) == 0:
                        keep_indices = torch.tensor([scores.argmax().item()])

                    masks_logits = masks_logits[keep_indices]
                    scores = scores[keep_indices]
                    boxes = boxes[keep_indices]

                    masks = (masks_logits > 0.3)
                    is_fallback = True
                    fallback_score = max_score
                else:
                    return None, [], None

        # Combine masks and build annotations
        combined_mask = np.zeros((height, width), dtype=np.uint8)

        # In normal mode, only keep top-scoring mask; in fallback, keep all passing masks
        if is_fallback:
            indices_to_process = range(len(masks))
        else:
            top_idx = scores.argmax().item()
            indices_to_process = [top_idx]

        for i in indices_to_process:
            mask = masks[i].squeeze(0).cpu().numpy().astype(bool)
            score = scores[i].item()
            box = boxes[i].cpu().numpy()

            combined_mask[mask] = 255

            annotations.append({
                'mask': mask,
                'box': box,
                'score': score
            })

        return combined_mask, annotations, fallback_score

    def _process_bg_prompt(
        self,
        image: Image.Image,
        bg_prompt: str,
        bg_min_confidence: float,
    ) -> Tuple[Optional[np.ndarray], List[Dict]]:
        """
        Process a single background prompt and return mask + annotations.

        Returns:
            mask: Combined binary mask for this bg prompt, or None if no detections
            annotations: List of detection dicts with {mask, score} for visualization
        """
        width, height = image.size
        annotations = []

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_cuda):
            self.processor.set_confidence_threshold(0.001)
            bg_state = self.processor.set_image(image)
            self.processor.reset_all_prompts(bg_state)
            bg_state = self.processor.set_text_prompt(state=bg_state, prompt=bg_prompt)
            self.processor.set_confidence_threshold(self.confidence_threshold)

            bg_masks_logits = bg_state.get("masks_logits", None)
            bg_scores = bg_state.get("scores", None)

        if bg_masks_logits is None or len(bg_masks_logits) == 0:
            return None, []

        # Keep masks with confidence > threshold
        bg_keep_indices = torch.where(bg_scores > bg_min_confidence)[0]
        if len(bg_keep_indices) == 0:
            bg_keep_indices = torch.tensor([bg_scores.argmax().item()])

        combined_bg = np.zeros((height, width), dtype=np.uint8)

        for idx in bg_keep_indices:
            mask = (bg_masks_logits[idx] > 0.3).squeeze(0).cpu().numpy().astype(np.uint8) * 255
            score = bg_scores[idx].item()
            combined_bg = np.maximum(combined_bg, mask)
            annotations.append({
                'mask': mask > 127,
                'score': score
            })

        return combined_bg, annotations

    def _subtract_bg_with_overlap_check(
        self,
        fg_mask: np.ndarray,
        bg_mask: np.ndarray,
        img_filename: str
    ) -> np.ndarray:
        """Subtract background mask from foreground with overlap safety check."""
        human_bool = fg_mask > 127
        bg_bool = bg_mask > 127
        overlap_pixels = np.sum(human_bool & bg_bool)
        lcc_pixels = np.sum(human_bool)

        # Only subtract if overlap is less than 5% of LCC
        if lcc_pixels > 0 and overlap_pixels < 0.05 * lcc_pixels:
            result = np.where(bg_bool, 0, fg_mask).astype(np.uint8)
            print(f"Background subtraction: removed {overlap_pixels} pixels "
                  f"({100*overlap_pixels/lcc_pixels:.1f}% of LCC) in {img_filename}")
            return result
        else:
            if lcc_pixels > 0:
                print(f"Background subtraction skipped: overlap {overlap_pixels} pixels "
                      f"({100*overlap_pixels/lcc_pixels:.1f}% of LCC) >= 5% in {img_filename}")
            return fg_mask

    def _save_empty_overlay(
        self,
        img_np: np.ndarray,
        annotated_dir: Path,
        img_name: str,
        prompts: List[Dict[str, Any]]
    ):
        """Save overlay for empty detection case with legend."""
        overlay = img_np.copy()
        y_offset = 30
        draw_outlined_text(overlay, "NO DETECTIONS", (10, y_offset), color=(0, 0, 255), scale=0.7)
        for i, prompt_config in enumerate(prompts):
            y_offset += 25
            text = f"P{i+1}: {prompt_config.get('text_prompt', '')[:30]}"
            cv2.putText(overlay, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imwrite(str(annotated_dir / f"{img_name}.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    def _save_multi_prompt_overlay(
        self,
        img_np: np.ndarray,
        combined_mask: np.ndarray,
        fg_annotations: List[Dict],
        bg_annotations: List[Dict],
        annotated_dir: Path,
        img_name: str
    ):
        """Save annotated overlay with color-coded prompts and legend."""
        alpha = 0.5
        overlay = img_np.copy()

        for fg_data in fg_annotations:
            prompt_idx = fg_data['prompt_idx']
            color = PROMPT_COLORS[prompt_idx % len(PROMPT_COLORS)]
            is_fallback = fg_data['is_fallback']

            for det in fg_data['detections']:
                overlay[det['mask']] = (alpha * color + (1 - alpha) * overlay[det['mask']]).astype(np.uint8)
                x1, y1, x2, y2 = det['box'].astype(int)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), tuple(color.tolist()), 2)
                label = f"P{prompt_idx+1}: {det['score']:.2f}" + (" (F)" if is_fallback else "")
                draw_outlined_text(overlay, label, (x1, max(y1-10, 15)), color=color)

        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)

        legend_y = 25
        draw_outlined_text(overlay, "FRAME BY FRAME MODE", (10, legend_y), color=(0, 0, 0), scale=0.6)

        for fg_data in fg_annotations:
            prompt_idx = fg_data['prompt_idx']
            color = PROMPT_COLORS[prompt_idx % len(PROMPT_COLORS)]
            legend_y += 22
            cv2.rectangle(overlay, (10, legend_y - 12), (25, legend_y + 2), tuple(color.tolist()), -1)
            draw_outlined_text(overlay, f"P{prompt_idx+1}: {fg_data['prompt'][:25]}", (30, legend_y),
                             color=(0, 0, 0), scale=0.45)

        cv2.imwrite(str(annotated_dir / f"{img_name}.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        if bg_annotations:
            bg_overlay = img_np.copy()

            for bg_data in bg_annotations:
                prompt_idx = bg_data['prompt_idx']
                color = BG_PROMPT_COLORS[prompt_idx % len(BG_PROMPT_COLORS)]

                for det in bg_data['detections']:
                    bg_overlay[det['mask']] = (alpha * color + (1 - alpha) * bg_overlay[det['mask']]).astype(np.uint8)
                    ys, xs = np.where(det['mask'])
                    if len(xs) > 0 and len(ys) > 0:
                        cx, cy = int(np.mean(xs)), int(np.mean(ys))
                        draw_outlined_text(bg_overlay, f"BG{prompt_idx+1}: {det['score']:.3f}",
                                         (cx - 40, cy), color=color)

            legend_y = 25
            draw_outlined_text(bg_overlay, "BACKGROUND PROMPTS", (10, legend_y), color=(0, 0, 0), scale=0.6)

            for bg_data in bg_annotations:
                prompt_idx = bg_data['prompt_idx']
                color = BG_PROMPT_COLORS[prompt_idx % len(BG_PROMPT_COLORS)]
                legend_y += 22
                cv2.rectangle(bg_overlay, (10, legend_y - 12), (25, legend_y + 2), tuple(color.tolist()), -1)
                draw_outlined_text(bg_overlay, f"BG{prompt_idx+1}: {bg_data['prompt'][:25]}",
                                 (30, legend_y), color=(0, 0, 0), scale=0.45)

            cv2.imwrite(str(annotated_dir / f"{img_name}_background.png"), cv2.cvtColor(bg_overlay, cv2.COLOR_RGB2BGR))


class SAM3VideoMaskExtractor:
    """
    SAM3 Video Mode mask extractor that processes each camera as a video sequence.
    Uses temporal propagation for more consistent masks across frames.

    Usage:
        extractor = SAM3VideoMaskExtractor()
        masks = extractor.process_camera_sequence(
            camera_id="1234",
            frame_image_paths=[Path("frame_0/1234.png"), Path("frame_1/1234.png"), ...],
            prompts=[{"text_prompt": "A human in the foreground."}],
        )
        # masks = {0: np.array(...), 1: np.array(...), ...}
    """

    def __init__(self, checkpoint_path=None, compile_model=False):
        """
        Initialize SAM3 Video model.

        Args:
            checkpoint_path: Path to SAM3 checkpoint (default: sam3.pt in sam3 root)
            compile_model: Whether to compile the model for faster inference
        """
        # Setup paths and validate checkpoint
        self.checkpoint_path, self.bpe_path = _resolve_sam3_paths(checkpoint_path)

        print("Loading SAM3 Video model...")
        self.model = build_sam3_video_model(
            checkpoint_path=str(self.checkpoint_path),
            bpe_path=str(self.bpe_path),
            load_from_HF=False,
            compile=compile_model,
        )

        # Enable CUDA optimizations (verbose=False since we print custom message below)
        self.use_cuda = _setup_cuda_optimizations(verbose=False)

        # Create temporary directory for video frame staging
        self.temp_base = Path(tempfile.mkdtemp(prefix="sam3_video_"))
        print(f"SAM3 Video model loaded successfully. Temp dir: {self.temp_base}")

    def _prepare_video_dir(self, camera_id: str, frame_image_paths: List[Path]) -> Path:
        """
        Create a temporary directory with symlinked images in video format.

        SAM3 video loader expects images named as {frame_index}.{ext}
        sorted numerically (0.png, 1.png, 2.png, ...).

        Args:
            camera_id: Camera identifier for subdirectory naming
            frame_image_paths: Ordered list of paths to image files

        Returns:
            Path to the prepared video directory
        """
        camera_temp_dir = self.temp_base / camera_id
        camera_temp_dir.mkdir(exist_ok=True)

        # Create symlinks with sequential numeric names
        for idx, src_path in enumerate(frame_image_paths):
            if src_path.exists():
                dst_path = camera_temp_dir / f"{idx}.png"
                if dst_path.exists() or dst_path.is_symlink():
                    dst_path.unlink()
                dst_path.symlink_to(src_path.resolve())

        return camera_temp_dir

    def _cleanup_camera_dir(self, camera_id: str):
        """Remove temporary symlinks for a camera."""
        camera_temp_dir = self.temp_base / camera_id
        if camera_temp_dir.exists():
            shutil.rmtree(camera_temp_dir)

    def process_camera_sequence(
        self,
        camera_id: str,
        frame_image_paths: List[Path],
        prompts: List[Dict[str, Any]],
        prompt_frame_idx: int = 0,
        min_component_ratio: float = 1.0,
        morph_close_size: int = 0,
        top_k_masks: int = 1,
        preloaded_images: Optional[List[Image.Image]] = None,
    ) -> Dict[int, np.ndarray]:
        """
        Process a single camera's entire frame sequence as a video.

        Supports multiple foreground prompts - each prompt is processed as a separate
        track, and results are combined using union (OR).

        Args:
            camera_id: Camera identifier
            frame_image_paths: Ordered list of paths to image files for this camera
            prompts: List of foreground prompt configs, each with 'text_prompt' key
            prompt_frame_idx: Frame index to apply the text prompts (default: 0)
            min_component_ratio: Minimum component size as ratio of largest (1.0 = only largest)
            morph_close_size: Morphological closing kernel size (0 = disabled)
            top_k_masks: Number of largest masks to keep per frame (default: 1 = foreground only).
                        When multiple objects match the prompt (e.g., two humans), this keeps
                        only the top-k by area. Set to 0 to keep all detected objects.
            preloaded_images: Optional pre-loaded PIL images for I/O optimization.
                            If provided, skips disk I/O and uses these images directly.
                            Useful for overlapping HDD reads with GPU processing.

        Returns:
            Dict mapping frame index to binary mask (H, W) with values 0 or 255
        """
        if len(frame_image_paths) == 0:
            print(f"Warning: No frames provided for camera {camera_id}")
            return {}

        # Ensure we have at least one prompt
        if not prompts:
            prompts = [{'text_prompt': "A human in the foreground."}]

        print(f"Processing camera {camera_id}: {len(frame_image_paths)} frames, {len(prompts)} prompt(s)")
        for i, p in enumerate(prompts):
            print(f"Prompt {i+1}: {p.get('text_prompt', 'default')}")

        # Determine whether to use preloaded images or symlink approach
        use_preloaded = preloaded_images is not None and len(preloaded_images) > 0
        video_dir = None

        if use_preloaded:
            # Use pre-loaded PIL images directly
            resource_for_init = preloaded_images
            print(f"Using {len(preloaded_images)} pre-loaded images")
        else:
            # Fall back to symlink approach
            video_dir = self._prepare_video_dir(camera_id, frame_image_paths)
            resource_for_init = str(video_dir)

        all_prompt_masks = {}
        num_frames = 0
        orig_height = 0
        orig_width = 0

        try:
            with torch.inference_mode():
                # Process each prompt as a separate track
                for prompt_idx, prompt_config in enumerate(prompts):
                    text_prompt = prompt_config.get('text_prompt', "A human in the foreground.")

                    print(f"Processing prompt {prompt_idx+1}/{len(prompts)}: '{text_prompt}'")

                    # Initialize video state fresh for each prompt
                    inference_state = self.model.init_state(
                        resource_path=resource_for_init,
                        offload_video_to_cpu=True,  # Memory optimization
                    )

                    num_frames = inference_state["num_frames"]
                    orig_height = inference_state["orig_height"]
                    orig_width = inference_state["orig_width"]

                    if prompt_idx == 0:
                        print(f"Video initialized: {num_frames} frames, {orig_width}x{orig_height}")

                    # Clamp prompt_frame_idx to valid range
                    clamped_prompt_idx = max(0, min(prompt_frame_idx, num_frames - 1))

                    # Add text prompt at specified frame
                    self.model.add_prompt(
                        inference_state,
                        frame_idx=clamped_prompt_idx,
                        text_str=text_prompt,
                    )

                    prompt_masks = {}

                    # Forward propagation from prompt frame
                    for frame_idx, outputs in self.model.propagate_in_video(
                        inference_state,
                        start_frame_idx=clamped_prompt_idx,
                        max_frame_num_to_track=None,
                        reverse=False,
                    ):
                        # Apply component filtering per-prompt using config value
                        mask = self._extract_combined_mask(
                            outputs, orig_height, orig_width,
                            min_component_ratio=min_component_ratio,
                            top_k_masks=top_k_masks
                        )
                        prompt_masks[frame_idx] = mask
                        time.sleep(0.1)  # 100ms delay to reduce GPU pressure

                    # Backward propagation if prompt not at frame 0
                    if clamped_prompt_idx > 0:
                        for frame_idx, outputs in self.model.propagate_in_video(
                            inference_state,
                            start_frame_idx=clamped_prompt_idx,
                            max_frame_num_to_track=None,
                            reverse=True,
                        ):
                            if frame_idx not in prompt_masks:
                                mask = self._extract_combined_mask(
                                    outputs, orig_height, orig_width,
                                    min_component_ratio=min_component_ratio,
                                    top_k_masks=top_k_masks
                                )
                                prompt_masks[frame_idx] = mask
                            time.sleep(0.1)  # 100ms delay to reduce GPU pressure

                    all_prompt_masks[prompt_idx] = prompt_masks
                    print(f"Generated masks for {len(prompt_masks)} frames from prompt {prompt_idx+1}")

                    # Clear CUDA cache between prompts to free memory
                    if self.use_cuda:
                        torch.cuda.empty_cache()

                # Combine all prompts using union (OR) and apply post-processing
                masks_dict = {}
                for frame_idx in range(num_frames):
                    combined = np.zeros((orig_height, orig_width), dtype=np.uint8)

                    for prompt_idx in all_prompt_masks:
                        if frame_idx in all_prompt_masks[prompt_idx]:
                            combined = np.maximum(combined, all_prompt_masks[prompt_idx][frame_idx])

                    # Apply morphological closing to bridge gaps
                    if morph_close_size > 0:
                        combined = morphological_close(combined, morph_close_size)

                    # Apply component filtering (after combining all prompts)
                    combined = filter_connected_components_by_size(combined, min_component_ratio)

                    masks_dict[frame_idx] = combined

                print(f"Combined {len(prompts)} prompts, generated final masks for {len(masks_dict)} frames")

        except Exception as e:
            print(f"Error processing camera {camera_id}: {e}")
            cleanup_fn = (lambda: self._cleanup_camera_dir(camera_id)) if not use_preloaded and video_dir else None
            handle_cuda_error(e, f"Camera: {camera_id}", cleanup_fn)

            # For non-CUDA errors, create empty masks for missing frames
            masks_dict = {}
            try:
                img = Image.open(frame_image_paths[0])
                w, h = img.size
            except:
                w, h = 1920, 1080
            for idx in range(len(frame_image_paths)):
                masks_dict[idx] = np.zeros((h, w), dtype=np.uint8)

        finally:
            # Cleanup temporary symlinks if we used them 
            if not use_preloaded and video_dir is not None:
                try:
                    self._cleanup_camera_dir(camera_id)
                except Exception:
                    pass

            # Clear CUDA cache
            if self.use_cuda:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        return masks_dict

    def _extract_combined_mask(
        self,
        outputs: Optional[Dict],
        height: int,
        width: int,
        min_component_ratio: float = 1.0,
        top_k_masks: int = 1,
    ) -> np.ndarray:
        """
        Extract and combine object masks into a single binary mask.

        Args:
            outputs: Output dict from propagate_in_video
            height: Original image height
            width: Original image width
            min_component_ratio: Minimum component size as ratio of largest
            top_k_masks: Number of largest masks to keep (by area). Default 1 = only foreground.
                        Set to 0 or negative to keep all masks.

        Returns:
            Binary mask (H, W) with values 0 or 255
        """
        if outputs is None:
            return np.zeros((height, width), dtype=np.uint8)

        binary_masks = outputs.get('out_binary_masks', None)

        if binary_masks is None or len(binary_masks) == 0:
            return np.zeros((height, width), dtype=np.uint8)

        # Filter to top-k masks by area (foreground objects are typically larger)
        if top_k_masks > 0 and len(binary_masks) > top_k_masks:
            # Calculate area for each mask
            areas = [np.sum(m) for m in binary_masks]
            # Get indices of top-k largest masks
            top_indices = sorted(range(len(areas)), key=lambda i: areas[i], reverse=True)[:top_k_masks]
            binary_masks = binary_masks[top_indices]

        # Combine selected masks using OR
        # binary_masks shape: (N, H, W) numpy bool array
        combined = np.any(binary_masks, axis=0).astype(np.uint8) * 255

        # Apply connected component filtering
        if min_component_ratio < 1.0:
            combined = filter_connected_components_by_size(combined, min_component_ratio)
        elif min_component_ratio >= 1.0:
            combined = get_largest_connected_component(combined)

        return combined

    def cleanup(self):
        """Full cleanup of temporary directory."""
        if hasattr(self, 'temp_base') and self.temp_base.exists():
            shutil.rmtree(self.temp_base)
            print(f"Cleaned up temp directory: {self.temp_base}")
