import os
import sys
import tempfile
import types
from unittest import mock

EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFORGE_ROOT = os.environ.get(
    "REFORGE_ROOT",
    "/run/media/pancho/MX500/cosas_linux/sd/reforge-dev",
)
for p in (EXT_ROOT, REFORGE_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ["HF_HUB_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(REFORGE_ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            data,
            "--no-download-sd-model",
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing  # noqa: F401
        _run()


def _run():
    from lib_adetailer.opts import OptimalCropSize
    from lib_adetailer.args import InpaintBBoxMatchMode
    from modules import shared
    from scripts.adetailer import AfterDetailerScript

    checks = {}

    # 1. _round clamps to minimum 64 even for extreme narrow/zero dimensions
    checks["_round clamps minimum dimension to 64"] = (
        OptimalCropSize._round(0) == 64
        and OptimalCropSize._round(15) == 64
        and OptimalCropSize._round(31.9) == 64
        and OptimalCropSize._round(64) == 64
        and OptimalCropSize._round(512) == 512
    )

    # 2. Extreme aspect ratio and degenerate bboxes never return 0 or raise ZeroDivisionError
    narrow_w, narrow_h = OptimalCropSize.strict((0, 0, 1, 1000), target=512 * 512)
    degen_s = OptimalCropSize.strict((10, 10, 10, 50), target=512 * 512)
    degen_f = OptimalCropSize.free(512, 512, (10, 10, 10, 50))
    checks["strict/free clamp extreme aspect ratios >= 64 and guard degenerate bboxes"] = (
        narrow_w >= 64 and narrow_h >= 64
        and degen_s == (512, 512)
        and degen_f == (512, 512)
    )

    # 3. Model-aware Strict mode: SD1.5 -> 512^2, SD2 -> 768^2, SDXL & native -> 1024^2
    sd15 = types.SimpleNamespace(is_sd1=True, is_sd2=False, is_sdxl=False, is_sd3=False)
    sd2 = types.SimpleNamespace(is_sd1=False, is_sd2=True, is_sdxl=False, is_sd3=False)
    sdxl = types.SimpleNamespace(is_sd1=False, is_sd2=False, is_sdxl=True, is_sd3=False)
    native = types.SimpleNamespace(is_sd1=False, is_sd2=False, is_sdxl=False, is_sd3=False)

    face_bbox = (100, 100, 260, 280)  # 160x180 portrait face
    tall_bbox = (100, 100, 220, 280)  # 120x180 2:3 portrait
    with mock.patch.dict(shared.opts.data, {}, clear=False):
        shared.opts.data.pop("ad_match_inpaint_bbox_size", None)
        sd15_size = AfterDetailerScript.get_optimal_crop_image_size(512, 512, face_bbox, sd_model=sd15)
        sd15_tall = AfterDetailerScript.get_optimal_crop_image_size(512, 512, tall_bbox, sd_model=sd15)
        sd2_size = AfterDetailerScript.get_optimal_crop_image_size(768, 768, face_bbox, sd_model=sd2)
        sdxl_size = AfterDetailerScript.get_optimal_crop_image_size(1024, 1024, face_bbox, sd_model=sdxl)
        sdxl_tall = AfterDetailerScript.get_optimal_crop_image_size(1024, 1024, tall_bbox, sd_model=sdxl)
        native_size = AfterDetailerScript.get_optimal_crop_image_size(1024, 1024, face_bbox, sd_model=native)

    checks["Strict default aligns with UI setting and adapts area to SD1.5 (512^2), SD2 (768^2), SDXL & native (1024^2)"] = (
        sd15_size == (512, 512)
        and sd15_tall == (448, 640)
        and sd2_size == (704, 832)
        and sdxl_size == (960, 1088)
        and sdxl_tall == (832, 1280)
        and native_size == (960, 1088)
    )

    # 4. Off and Free modes still work as expected
    with mock.patch.dict(shared.opts.data, {"ad_match_inpaint_bbox_size": InpaintBBoxMatchMode.OFF.value}):
        off_size = AfterDetailerScript.get_optimal_crop_image_size(512, 768, face_bbox, sd_model=sd15)
    with mock.patch.dict(shared.opts.data, {"ad_match_inpaint_bbox_size": InpaintBBoxMatchMode.FREE.value}):
        free_size = AfterDetailerScript.get_optimal_crop_image_size(512, 512, tall_bbox, sd_model=sd15)
    checks["Off preserves original dimensions and Free uses generation resolution area"] = (
        off_size == (512, 768) and free_size == (448, 640)
    )

    failed = [k for k, v in checks.items() if not v]
    for k, v in checks.items():
        print(f"{'ok  ' if v else 'FAIL'} {k}")
    if failed:
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
