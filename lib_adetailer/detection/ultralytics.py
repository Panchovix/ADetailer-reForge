import os
from contextlib import contextmanager
from importlib.util import find_spec

import cv2
import numpy as np
import torch
from PIL import Image

from modules.shared import opts

from ..utils import ensure_pil_image, print
from .common import PredictOutput, create_mask_from_bbox


@contextmanager
def screw_yolo():
    # why the actual #### do I need to do this?

    orig1 = os.makedirs
    orig2 = os.mkdir

    os.makedirs = lambda *args, **kwargs: None
    os.mkdir = lambda *args, **kwargs: None

    yield

    os.makedirs = orig1
    os.mkdir = orig2


def ultralytics_predict(
    model_path: os.PathLike,
    image: Image.Image,
    confidence: float = 0.3,
    device: str = "",
    classes: str = "",
) -> PredictOutput:
    from ultralytics import YOLO

    model = YOLO(model_path)
    parsed = [c.strip() for c in classes.split(",") if c.strip()] if classes else []

    if parsed and "-world" in str(model_path):
        set_world_classes(model, parsed)

    with screw_yolo():
        pred = model(
            image,
            conf=confidence,
            device=device,
            imgsz=1024 if getattr(opts, "ad_hd_yolo", False) else 640,
        )

    if parsed:
        indices, unknown = class_indices(parsed, model.names)
        if unknown:
            known = ", ".join(f"{i}: {name}" for i, name in model.names.items())
            action = "filtering by the others" if indices else "detecting every class"
            print(
                f"Classes not in the model: {', '.join(unknown)} (model classes: {known}), {action}"
            )
        if indices:
            filter_classes(pred[0], indices)

    bboxes = pred[0].boxes.xyxy.cpu().numpy()
    if bboxes.size == 0:
        return PredictOutput()

    bboxes = bboxes.tolist()

    if pred[0].masks is None:
        masks = create_mask_from_bbox(bboxes, image.size)
    else:
        masks = mask_to_pil(pred[0].masks.data, image.size)

    confidences = pred[0].boxes.conf.cpu().numpy().tolist()

    preview = pred[0].plot()
    preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
    preview = Image.fromarray(preview)

    return PredictOutput(
        bboxes=bboxes,
        masks=masks,
        confidences=confidences,
        preview=preview,
    )


def set_world_classes(model, parsed: list[str]):
    # without clip, set_classes would make ultralytics pip install it
    if find_spec("clip") is None:
        print("clip is not installed, filtering the COCO classes instead")
        return
    try:
        model.set_classes(parsed)
    except Exception as e:
        print(f"Could not set the YOLO-World classes ({e}), filtering the COCO classes instead")


def class_indices(
    parsed: list[str], names: dict[int, str]
) -> tuple[list[int], list[str]]:
    indices, unknown = [], []
    for c in parsed:
        if c.isdigit():
            indices.append(int(c))
        elif found := [i for i, name in names.items() if name == c]:
            indices.extend(found)
        else:
            unknown.append(c)
    return indices, unknown


def filter_classes(result, indices: list[int]):
    if len(result.boxes) == 0:
        return
    keep = np.isin(result.boxes.cls.cpu().numpy(), indices)
    keep = torch.from_numpy(keep).to(result.boxes.data.device)
    result.boxes.data = result.boxes.data[keep]
    if result.masks is not None:
        result.masks.data = result.masks.data[keep]


def mask_to_pil(masks: torch.Tensor, shape: tuple[int, int]) -> list[Image.Image]:
    masks = masks.float()
    n = masks.shape[0]
    return [ensure_pil_image(masks[i], mode="L").resize(shape) for i in range(n)]
