from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from pydantic import ValidationError

ADETAILER_ROOT = Path(__file__).resolve().parent.parent


def _resolve_reforge_root() -> Path:
    env_root = os.environ.get("REFORGE_ROOT")
    if env_root:
        return Path(env_root)
    for parent in ADETAILER_ROOT.parents:
        if (parent / "modules" / "processing.py").is_file():
            return parent
    for base in (ADETAILER_ROOT.parent, ADETAILER_ROOT.parent.parent):
        if base.is_dir():
            for entry in sorted(base.iterdir()):
                if entry.is_dir() and (entry / "modules" / "processing.py").is_file():
                    return entry
    raise RuntimeError(f"Could not locate reForge root from {ADETAILER_ROOT}")


_BOOTSTRAPPED: dict[str, object] = {}


def _bootstrap():
    if _BOOTSTRAPPED:
        return _BOOTSTRAPPED

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    reforge_root = _resolve_reforge_root()

    for p in (str(ADETAILER_ROOT), str(reforge_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    tmpdir = tempfile.TemporaryDirectory()
    orig_argv = sys.argv[:]
    try:
        sys.argv = [
            str(reforge_root / "launch.py"),
            "--always-cpu",
            "--skip-torch-cuda-test",
            "--skip-prepare-environment",
            "--data-dir",
            tmpdir.name,
            "--no-download-sd-model",
        ]
        from modules_forge import bootstrap

        bootstrap.initialize()
        from modules import shared_init

        shared_init.initialize()
        processing = importlib.import_module("modules.processing")
        importlib.import_module("modules.gradio_extensions")
    finally:
        sys.argv = orig_argv

    spec = importlib.util.spec_from_file_location(
        "adetailer_script_under_test",
        ADETAILER_ROOT / "scripts" / "adetailer.py",
    )
    assert spec is not None and spec.loader is not None
    ad_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ad_script)

    from lib_adetailer import ui as ad_ui
    from lib_adetailer.args import ALL_ARGS, ADetailerArgs, Arg

    _BOOTSTRAPPED.update(
        {
            "tmpdir": tmpdir,
            "processing": processing,
            "ad_script": ad_script,
            "ad_ui": ad_ui,
            "ALL_ARGS": ALL_ARGS,
            "ADetailerArgs": ADetailerArgs,
            "Arg": Arg,
        }
    )
    return _BOOTSTRAPPED


def _make_parent_p(
    *,
    ckpt_title: str = "anima_v2.safetensors [1234abcd]",
    ckpt_short_title: str = "anima_v2.safetensors",
    iteration: int = 0,
    batch_size: int = 1,
    batch_index: int = 0,
):
    env = _bootstrap()
    processing = env["processing"]
    from modules import scripts

    runner = scripts.ScriptRunner()
    runner.alwayson_scripts = []

    tmp_root = tempfile.gettempdir()
    p = processing.StableDiffusionProcessingTxt2Img(
        outpath_samples=os.path.join(tmp_root, "ad_samples"),
        outpath_grids=os.path.join(tmp_root, "ad_grids"),
        prompt="base positive",
        negative_prompt="base negative",
        styles=[],
        seed=42,
        subseed=7,
        subseed_strength=0.0,
        seed_resize_from_h=0,
        seed_resize_from_w=0,
        sampler_name="Euler",
        scheduler="Automatic",
        batch_size=batch_size,
        n_iter=1,
        steps=20,
        cfg_scale=5.0,
        width=512,
        height=512,
        tiling=False,
        extra_generation_params={"Sampler": "Euler"},
        variant="anima",
        recipes={
            "anima_qwen35": {"enabled": True, "layers": [1, 2, 3]},
            "mosstard": {"strength": 0.45, "nested": {"k": "v"}},
            "ideogram4_scheduler": {"alpha": 0.25},
            "slg": {"blocks": [7, 8]},
        },
        shift=3.0,
        mu_by_resolution=True,
        ztsnr=True,
        low_noise_expert="wan_low_noise.safetensors",
        expert_boundary=0.875,
        expert_split="snr",
        low_noise_cfg=2.5,
        stage_sigmas=[[1.0, 0.5, 0.0], "0.5, 0.2, 0.0"],
        reference_images=["ref_face_must_not_leak.png"],
        easycache_mode="EasyCache",
        easycache_reuse_threshold=0.22,
        easycache_start_percent=0.15,
        easycache_end_percent=0.92,
        easycache_verbose=True,
    )
    p.all_prompts = ["base positive"] * max(1, batch_size * (iteration + 1))
    p.all_negative_prompts = ["base negative"] * max(1, batch_size * (iteration + 1))
    p.all_seeds = [42 + idx for idx in range(max(1, batch_size * (iteration + 1)))]
    p.all_subseeds = [7 + idx for idx in range(max(1, batch_size * (iteration + 1)))]
    p.iteration = iteration
    p.batch_index = batch_index
    p.scripts = runner
    p.script_args = []

    fake_model = types.SimpleNamespace(
        sd_checkpoint_info=types.SimpleNamespace(
            title=ckpt_title,
            short_title=ckpt_short_title,
        )
    )
    return p, fake_model


def test_args_validation_and_extra_params():
    env = _bootstrap()
    ALL_ARGS = env["ALL_ARGS"]
    ADetailerArgs = env["ADetailerArgs"]
    Arg = env["Arg"]

    expected_new_args = [
        Arg(attr="ad_use_shift", name="ADetailer use separate shift"),
        Arg(attr="ad_shift", name="ADetailer shift"),
        Arg(attr="ad_mu_by_resolution", name="ADetailer Mu by resolution"),
        Arg(attr="ad_ztsnr", name="ADetailer Zero Terminal SNR"),
    ]
    for item in expected_new_args:
        assert item in ALL_ARGS, f"Missing {item} in ALL_ARGS"

    # Minimal legacy API payload still validates cleanly with safe defaults
    default_args = ADetailerArgs(ad_model="face_yolov8n.pt")
    assert default_args.ad_use_shift is False
    assert default_args.ad_shift == 1.0
    assert default_args.ad_mu_by_resolution == "Use same"
    assert default_args.ad_ztsnr == "Use same"
    assert default_args.is_api is True

    # Default / unused values must NOT pollute infotext extra_params
    default_params = default_args.extra_params()
    assert "ADetailer use separate shift" not in default_params
    assert "ADetailer shift" not in default_params
    assert "ADetailer Mu by resolution" not in default_params
    assert "ADetailer Zero Terminal SNR" not in default_params

    # Even if ad_shift is non-default, ad_use_shift=False suppresses both shift keys
    inactive_shift = ADetailerArgs(
        ad_model="face_yolov8n.pt",
        ad_use_shift=False,
        ad_shift=6.5,
    )
    inactive_params = inactive_shift.extra_params()
    assert "ADetailer use separate shift" not in inactive_params
    assert "ADetailer shift" not in inactive_params

    # ad_use_shift=True with ad_shift <= 0 does not apply in get_i2i_p, so omit both shift keys
    zero_shift = ADetailerArgs(
        ad_model="face_yolov8n.pt",
        ad_use_shift=True,
        ad_shift=0.0,
    )
    zero_shift_params = zero_shift.extra_params()
    assert "ADetailer use separate shift" not in zero_shift_params
    assert "ADetailer shift" not in zero_shift_params

    # Active values emit clean infotext entries (and honor tab suffix)
    active_args = ADetailerArgs(
        ad_model="face_yolov8n.pt",
        ad_use_shift=True,
        ad_shift=4.25,
        ad_mu_by_resolution="Disabled",
        ad_ztsnr="Enabled",
    )
    active_params = active_args.extra_params()
    assert active_params["ADetailer use separate shift"] is True
    assert active_params["ADetailer shift"] == 4.25
    assert active_params["ADetailer Mu by resolution"] == "Disabled"
    assert active_params["ADetailer Zero Terminal SNR"] == "Enabled"

    suffixed = active_args.extra_params(suffix=" 2nd")
    assert suffixed["ADetailer use separate shift 2nd"] is True
    assert suffixed["ADetailer shift 2nd"] == 4.25
    assert suffixed["ADetailer Mu by resolution 2nd"] == "Disabled"
    assert suffixed["ADetailer Zero Terminal SNR 2nd"] == "Enabled"

    # extra="forbid", numeric bounds, and Literal validation stay enforced
    for bad_payload in (
        {"ad_model": "face_yolov8n.pt", "unknown_extra_field": 1},
        {"ad_model": "face_yolov8n.pt", "ad_shift": -0.1},
        {"ad_model": "face_yolov8n.pt", "ad_shift": 100.1},
        {"ad_model": "face_yolov8n.pt", "ad_mu_by_resolution": "Auto"},
        {"ad_model": "face_yolov8n.pt", "ad_ztsnr": "Yes"},
    ):
        raised = False
        try:
            ADetailerArgs(**bad_payload)
        except ValidationError:
            raised = True
        assert raised, f"Expected ValidationError for {bad_payload!r}"


def test_family_propagation_same_and_different_checkpoint():
    env = _bootstrap()
    ad_script = env["ad_script"]
    ADetailerArgs = env["ADetailerArgs"]
    from modules import sd_models
    from modules.shared import opts

    script = ad_script.AfterDetailerScript()
    img = Image.new("RGB", (64, 64), (128, 128, 128))
    p, fake_model = _make_parent_p()

    tmp_root = tempfile.gettempdir()
    main_ckpt_info = types.SimpleNamespace(
        filename=os.path.join(tmp_root, "ad_models", "anima_v2.safetensors"),
        title="anima_v2.safetensors [1234abcd]",
        short_title="anima_v2.safetensors",
    )
    diff_ckpt_info = types.SimpleNamespace(
        filename=os.path.join(tmp_root, "ad_models", "sdxl_inpaint_v1.safetensors"),
        title="sdxl_inpaint_v1.safetensors [deadbeef]",
        short_title="sdxl_inpaint_v1.safetensors",
    )
    aliases = {
        "anima_v2.safetensors [1234abcd]": main_ckpt_info,
        "anima_v2.safetensors": main_ckpt_info,
        "anima_v2": main_ckpt_info,
        "sdxl_inpaint_v1.safetensors [deadbeef]": diff_ckpt_info,
        "sdxl_inpaint_v1.safetensors": diff_ckpt_info,
        "sdxl_inpaint_v1": diff_ckpt_info,
    }

    with (
        patch.object(sd_models.model_data, "sd_model", fake_model),
        patch.dict(sd_models.checkpoint_aliases, aliases, clear=True),
        patch.dict(opts.data, {"sd_model_checkpoint": "anima_v2.safetensors [1234abcd]"}),
    ):
        # 1) Same checkpoint (ad_use_checkpoint=False)
        args_same = ADetailerArgs(ad_model="face_yolov8n.pt")
        i2i = script.get_i2i_p(p, args_same, img)

        assert i2i.variant == "anima"
        assert i2i.recipes == p.recipes
        assert i2i.recipes is not p.recipes
        assert i2i.recipes["anima_qwen35"] is not p.recipes["anima_qwen35"]
        assert (
            i2i.recipes["anima_qwen35"]["layers"]
            is not p.recipes["anima_qwen35"]["layers"]
        )
        assert i2i.recipes["mosstard"]["nested"] is not p.recipes["mosstard"]["nested"]

        # Mutating i2i.recipes / i2i.stage_sigmas must NOT mutate p
        i2i.recipes["anima_qwen35"]["layers"].append(99)
        i2i.recipes["mosstard"]["nested"]["k"] = "mutated"
        assert p.recipes["anima_qwen35"]["layers"] == [1, 2, 3]
        assert p.recipes["mosstard"]["nested"]["k"] == "v"

        assert i2i.shift == 3.0
        assert i2i.mu_by_resolution is True
        assert i2i.ztsnr is True
        assert i2i.low_noise_expert == "wan_low_noise.safetensors"
        assert i2i.expert_boundary == 0.875
        assert i2i.expert_split == "snr"
        assert i2i.low_noise_cfg == 2.5

        assert i2i.stage_sigmas == p.stage_sigmas
        assert i2i.stage_sigmas is not p.stage_sigmas
        assert i2i.stage_sigmas[0] is not p.stage_sigmas[0]
        i2i.stage_sigmas[0].append(-1.0)
        assert p.stage_sigmas[0] == [1.0, 0.5, 0.0]

        # reference_images must NOT be copied onto face crop i2i
        assert i2i.reference_images is None

        # Model-agnostic perf fields propagated
        assert i2i.easycache_mode == "EasyCache"
        assert i2i.easycache_reuse_threshold == 0.22
        assert i2i.easycache_start_percent == 0.15
        assert i2i.easycache_end_percent == 0.92
        assert i2i.easycache_verbose is True

        # 2) ad_use_checkpoint=True matching current title, short_title, or alias without hash -> same_checkpoint=True
        args_matching_title = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_checkpoint=True,
            ad_checkpoint="anima_v2.safetensors [1234abcd]",
        )
        i2i_match = script.get_i2i_p(p, args_matching_title, img)
        assert i2i_match.variant == "anima"
        assert i2i_match.recipes == p.recipes
        assert i2i_match.shift == 3.0
        assert i2i_match.low_noise_expert == "wan_low_noise.safetensors"

        args_matching_short = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_checkpoint=True,
            ad_checkpoint="anima_v2.safetensors",
        )
        i2i_short = script.get_i2i_p(p, args_matching_short, img)
        assert i2i_short.variant == "anima"
        assert i2i_short.shift == 3.0

        # Alias without hash resolving to the same filename
        args_alias = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_checkpoint=True,
            ad_checkpoint="anima_v2",
        )
        i2i_alias = script.get_i2i_p(p, args_alias, img)
        assert i2i_alias.variant == "anima"
        assert i2i_alias.recipes == p.recipes
        assert i2i_alias.shift == 3.0
        assert i2i_alias.ztsnr is True

        # 3) ad_use_checkpoint=True with "Use same checkpoint" -> same_checkpoint=True
        args_use_same_label = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_checkpoint=True,
            ad_checkpoint="Use same checkpoint",
        )
        i2i_use_same = script.get_i2i_p(p, args_use_same_label, img)
        assert i2i_use_same.variant == "anima"
        assert i2i_use_same.shift == 3.0

        # 4) ad_use_checkpoint=True switching to a DIFFERENT checkpoint
        args_diff_ckpt = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_checkpoint=True,
            ad_checkpoint="sdxl_inpaint_v1.safetensors [deadbeef]",
        )
        i2i_diff = script.get_i2i_p(p, args_diff_ckpt, img)

        # Checkpoint-coupled fields skipped
        for attr in (
            "variant",
            "recipes",
            "shift",
            "mu_by_resolution",
            "ztsnr",
            "low_noise_expert",
            "expert_boundary",
            "expert_split",
            "low_noise_cfg",
            "stage_sigmas",
        ):
            assert getattr(i2i_diff, attr) is None, (
                f"Expected {attr} to stay None on checkpoint switch, got {getattr(i2i_diff, attr)!r}"
            )

        # Model-agnostic sampling/perf fields MUST still propagate
        assert i2i_diff.easycache_mode == "EasyCache"
        assert i2i_diff.easycache_reuse_threshold == 0.22
        assert i2i_diff.easycache_start_percent == 0.15
        assert i2i_diff.easycache_end_percent == 0.92
        assert i2i_diff.easycache_verbose is True

    # Stale loaded model: sd_models.model_data.sd_model holds the separate checkpoint
    # from an earlier pass while opts.sd_model_checkpoint holds the main checkpoint.
    stale_loaded_model = types.SimpleNamespace(sd_checkpoint_info=diff_ckpt_info)
    p_stale, _ = _make_parent_p()
    p_stale.sd_model = stale_loaded_model
    with (
        patch.object(sd_models.model_data, "sd_model", stale_loaded_model),
        patch.dict(sd_models.checkpoint_aliases, aliases, clear=True),
        patch.dict(opts.data, {"sd_model_checkpoint": "anima_v2.safetensors [1234abcd]"}),
    ):
        args_still_loaded = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_checkpoint=True,
            ad_checkpoint="sdxl_inpaint_v1.safetensors [deadbeef]",
        )
        i2i_stale = script.get_i2i_p(p_stale, args_still_loaded, img)
        assert i2i_stale.shift is None
        assert i2i_stale.ztsnr is None
        assert i2i_stale.variant is None
        assert i2i_stale.recipes is None

    # Global setting ad_inherit_family_params: registered with default True,
    # and when False skips checkpoint-coupled family fields even on the same
    # checkpoint while still honoring explicit per-tab overrides.
    ad_script.on_ui_settings()
    assert "ad_inherit_family_params" in opts.data_labels
    assert opts.data_labels["ad_inherit_family_params"].default is True

    with (
        patch.object(sd_models.model_data, "sd_model", fake_model),
        patch.dict(opts.data, {"ad_inherit_family_params": False}),
    ):
        args_no_inherit = ADetailerArgs(ad_model="face_yolov8n.pt")
        i2i_no_inherit = script.get_i2i_p(p, args_no_inherit, img)
        for attr in ad_script._CHECKPOINT_COUPLED_FAMILY_FIELDS:
            assert getattr(i2i_no_inherit, attr) is None, (
                f"{attr} should stay None when ad_inherit_family_params is False"
            )
        # Explicit per-tab overrides still apply when global inheritance is disabled
        args_explicit = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_shift=True,
            ad_shift=5.25,
            ad_mu_by_resolution="Disabled",
            ad_ztsnr="Enabled",
        )
        i2i_explicit = script.get_i2i_p(p, args_explicit, img)
        assert i2i_explicit.variant is None
        assert i2i_explicit.recipes is None
        assert i2i_explicit.shift == 5.25
        assert i2i_explicit.mu_by_resolution is False
        assert i2i_explicit.ztsnr is True


def test_per_tab_family_sampling_overrides():
    env = _bootstrap()
    ad_script = env["ad_script"]
    ADetailerArgs = env["ADetailerArgs"]
    from modules import sd_models

    script = ad_script.AfterDetailerScript()
    img = Image.new("RGB", (64, 64), (128, 128, 128))
    p, fake_model = _make_parent_p()

    with patch.object(sd_models.model_data, "sd_model", fake_model):
        # Explicit shift overrides inherited shift=3.0 AND disables inherited mu_by_resolution=True
        args_shift = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_shift=True,
            ad_shift=4.5,
            ad_mu_by_resolution="Use same",
            ad_ztsnr="Disabled",
        )
        i2i_shift = script.get_i2i_p(p, args_shift, img)
        assert i2i_shift.shift == 4.5
        assert i2i_shift.mu_by_resolution is False
        assert i2i_shift.ztsnr is False

        # Explicit shift + ad_mu_by_resolution="Enabled" keeps mu_by_resolution=True
        p_no_mu, _ = _make_parent_p()
        p_no_mu.mu_by_resolution = False
        p_no_mu.ztsnr = False
        args_shift_force_mu = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_shift=True,
            ad_shift=4.5,
            ad_mu_by_resolution="Enabled",
            ad_ztsnr="Enabled",
        )
        i2i_force = script.get_i2i_p(p_no_mu, args_shift_force_mu, img)
        assert i2i_force.shift == 4.5
        assert i2i_force.mu_by_resolution is True
        assert i2i_force.ztsnr is True

        # Non-positive shift (0.0) does NOT override inherited shift or auto mu_by_resolution
        args_zero_shift = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_shift=True,
            ad_shift=0.0,
            ad_mu_by_resolution="Use same",
        )
        i2i_zero = script.get_i2i_p(p, args_zero_shift, img)
        assert i2i_zero.shift == 3.0
        assert i2i_zero.mu_by_resolution is True

        # Per-tab overrides still apply when switching checkpoint
        args_diff_with_override = ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_use_checkpoint=True,
            ad_checkpoint="other_ckpt.safetensors [9999]",
            ad_use_shift=True,
            ad_shift=6.0,
            ad_mu_by_resolution="Disabled",
            ad_ztsnr="Enabled",
        )
        i2i_diff_ov = script.get_i2i_p(p, args_diff_with_override, img)
        assert i2i_diff_ov.variant is None
        assert i2i_diff_ov.shift == 6.0
        assert i2i_diff_ov.mu_by_resolution is False
        assert i2i_diff_ov.ztsnr is True


def test_sequential_masks_and_checkpoint_restore():
    env = _bootstrap()
    ad = env["ad_script"]
    from modules import scripts, sd_models
    from lib_adetailer.detection.common import PredictOutput
    from lib_adetailer.sequential_masks import align_sequential_mask

    script = ad.AfterDetailerScript()
    p, model = _make_parent_p()
    img = Image.new("RGB", (64, 64), "white")
    mask = Image.new("L", img.size, 0)
    mask.paste(255, (8, 16, 24, 48))
    original = mask.tobytes()
    larger = img.resize((128, 96))
    assert align_sequential_mask(mask, larger, detection_size=img.size, previous_pass=True,
                                 only_masked=True, resize_mode=0) is mask
    prediction = PredictOutput(bboxes=[[8, 16, 24, 48]] * 2, masks=[mask, mask],
                               confidences=[0.99, 0.98], preview=img.copy())
    calls = []
    def process(job):
        calls.append((job.image_mask.getbbox(), job.override_settings.pop('sd_model_checkpoint', None)))
        return types.SimpleNamespace(images=[larger.copy()], all_prompts=[job.prompt], all_negative_prompts=[job.negative_prompt])

    args = dict(ad_model="face_yolov8n.pt", ad_inpaint_only_masked=False, ad_dilate_erode=0,
                ad_use_checkpoint=True, ad_checkpoint="other.ckpt", ad_tab_enable=True)
    with (
        patch.object(sd_models.model_data, "sd_model", model),
        patch.object(sd_models, "reload_model_weights_if_changed") as reconcile,
        patch.object(ad, "ultralytics_predict", return_value=prediction),
        patch.object(script, "get_ad_model", return_value="face.pt"),
        patch.object(ad, "process_images", side_effect=process),
        patch.object(ad, "need_call_process", return_value=False),
        patch.object(ad, "need_call_postprocess", return_value=False),
        patch.object(script, "save_image"),
    ):
        script.postprocess_image(p, scripts.PostprocessImageArgs(img), True, False, args)
        reconcile.assert_called_once_with(reconcile=True)
        reconcile.reset_mock()
        with patch.object(script, "_postprocess_image_inner", side_effect=ValueError("detection failed")):
            try:
                script.postprocess_image(p, scripts.PostprocessImageArgs(img), True, False, args)
            except ValueError as exc:
                assert str(exc) == "detection failed"
            else:
                raise AssertionError("Inner failure must propagate")
            reconcile.assert_called_once_with(reconcile=True)
    assert calls == [((8, 16, 24, 48), 'other.ckpt'), ((16, 24, 48, 72), 'other.ckpt')], calls
    assert mask.tobytes() == original


def test_color_hook_and_options():
    env = _bootstrap()
    from lib_adetailer.color_matching import color_matching
    args = env["ADetailerArgs"]
    assert "ADetailer color matching" not in args(ad_model="face.pt").extra_params()
    assert args(ad_model="face.pt", ad_color_matching=True).extra_params()["ADetailer color matching"]
    src = Image.new("RGB", (200, 200), (120, 130, 140))
    mask = Image.new("L", src.size)
    mask.paste(255, (30, 30, 170, 170))
    runner = types.SimpleNamespace(postprocess_image=lambda *a: None)
    job = types.SimpleNamespace(scripts=runner, image_mask=mask, init_images=[src], overlay_images=[src])
    opts = types.SimpleNamespace(overlay_inpaint=True)
    with color_matching(job, opts):
        assert job.scripts is runner
    pp = types.SimpleNamespace(image=Image.new("RGB", src.size, (132, 142, 152)))
    try:
        with color_matching(job, opts, enabled=True):
            assert job.scripts is not runner
            job.scripts.postprocess_image(job, pp)
            assert pp.image.getpixel((30, 100))[0] < 132
            assert pp.image.getpixel((0, 0))[0] == 132
            raise RuntimeError("inner pass cancelled")
    except RuntimeError as exc:
        assert str(exc) == "inner pass cancelled"
    assert job.scripts is runner


def test_dynamic_prompts_handoff_salt_and_restore_call():
    env = _bootstrap()
    ad_script = env["ad_script"]
    ADetailerArgs = env["ADetailerArgs"]
    from lib_adetailer.detection.common import PredictOutput
    from modules import scripts, sd_models

    script = ad_script.AfterDetailerScript()
    img = Image.new("RGB", (64, 64), (100, 100, 100))

    # 1) get_i2i_p handoff attributes with batch indexing (iteration=1, batch_size=2, batch_index=1 -> idx=3)
    p, fake_model = _make_parent_p(iteration=1, batch_size=2, batch_index=1)
    p._dp_sync_prompts = True
    p._dp_pos_choices = [{"color": "red"}, {"color": "blue"}, {"color": "green"}, {"color": "gold"}]
    p._dp_neg_choices = [{"bad": "blur"}, {"bad": "noise"}]  # tests modulo wrap: 3 % 2 == 1
    p._dp_hr_pos_choices = [{"hr": "sharp0"}, {"hr": "sharp1"}, {"hr": "sharp2"}, {"hr": "sharp3"}]
    p._dp_hr_neg_choices = [{"hr_neg": "n0"}, {"hr_neg": "n1"}]

    args = ADetailerArgs(ad_model="face_yolov8n.pt")
    with patch.object(sd_models.model_data, "sd_model", fake_model):
        i2i = script.get_i2i_p(p, args, img)

    assert i2i._dp_secondary_pass is True
    assert i2i._dp_parent_sync is True
    assert i2i._dp_parent_pos_choices == {"color": "gold"}
    assert i2i._dp_parent_neg_choices == {"bad": "noise"}
    assert i2i._dp_parent_hr_pos_choices == {"hr": "sharp3"}
    assert i2i._dp_parent_hr_neg_choices == {"hr_neg": "n1"}

    # Missing/empty choices stay unset while _dp_secondary_pass=True and _dp_parent_sync=None
    p_plain, _ = _make_parent_p()
    with patch.object(sd_models.model_data, "sd_model", fake_model):
        i2i_plain = script.get_i2i_p(p_plain, args, img)
    assert i2i_plain._dp_secondary_pass is True
    assert i2i_plain._dp_parent_sync is None
    assert not hasattr(i2i_plain, "_dp_parent_pos_choices")
    assert not hasattr(i2i_plain, "_dp_parent_neg_choices")
    assert not hasattr(i2i_plain, "_dp_parent_hr_pos_choices")
    assert not hasattr(i2i_plain, "_dp_parent_hr_neg_choices")

    # 2) _postprocess_image_inner sets p2._dp_secondary_salt = f"ad:{n}:{j}" across tabs & masks
    # 3) postprocess_image sets copy_p._ad_restore_call = True on batch-end restore
    p_batch, _ = _make_parent_p(iteration=0, batch_size=2, batch_index=1)
    p_batch._dp_sync_prompts = True
    p_batch._dp_pos_choices = [{"hair": "black"}, {"hair": "silver"}]
    p_batch._dp_neg_choices = [{"neg": "n0"}, {"neg": "n1"}]
    p_batch._dp_hr_pos_choices = [{"hr": "h0"}, {"hr": "h1"}]
    p_batch._dp_hr_neg_choices = [{"hr_neg": "hn0"}, {"hr_neg": "hn1"}]

    restore_events: list[tuple[str, bool]] = []

    class RecordingRunner:
        def __init__(self):
            self.alwayson_scripts = []

        def postprocess(self, p_arg, processed):
            pass

        def before_process(self, p_arg):
            restore_events.append(("before_process", getattr(p_arg, "_ad_restore_call", False)))

        def process(self, p_arg):
            restore_events.append(("process", getattr(p_arg, "_ad_restore_call", False)))

    p_batch.scripts = RecordingRunner()
    p_batch.script_args = []

    mask0 = Image.new("L", (64, 64), 0)
    mask0.paste(255, (4, 4, 24, 24))
    mask1 = Image.new("L", (64, 64), 0)
    mask1.paste(255, (32, 32, 56, 56))
    fake_pred = PredictOutput(
        bboxes=[[4, 4, 24, 24], [32, 32, 56, 56]],
        masks=[mask0, mask1],
        confidences=[0.95, 0.90],
        preview=img.copy(),
    )

    captured_calls: list[dict[str, object]] = []

    def fake_process_images(p2):
        captured_calls.append(
            {
                "salt": getattr(p2, "_dp_secondary_salt", None),
                "secondary_pass": getattr(p2, "_dp_secondary_pass", None),
                "parent_sync": getattr(p2, "_dp_parent_sync", None),
                "pos": getattr(p2, "_dp_parent_pos_choices", None),
                "neg": getattr(p2, "_dp_parent_neg_choices", None),
                "hr": getattr(p2, "_dp_parent_hr_pos_choices", None),
                "hr_neg": getattr(p2, "_dp_parent_hr_neg_choices", None),
                "shift": getattr(p2, "shift", None),
                "mu": getattr(p2, "mu_by_resolution", None),
                "ztsnr": getattr(p2, "ztsnr", None),
            }
        )
        return types.SimpleNamespace(
            images=[img.copy()],
            all_prompts=[p2.prompt],
            all_negative_prompts=[p2.negative_prompt],
        )

    pp = scripts.PostprocessImageArgs(img.copy())
    tab0 = {
        "ad_model": "face_yolov8n.pt",
        "ad_tab_enable": True,
        "ad_use_shift": True,
        "ad_shift": 5.25,
    }
    tab1 = {
        "ad_model": "hand_yolov8n.pt",
        "ad_tab_enable": True,
        "ad_mu_by_resolution": "Disabled",
        "ad_ztsnr": "Disabled",
    }

    tmp_root = tempfile.gettempdir()
    with (
        patch.object(sd_models.model_data, "sd_model", fake_model),
        patch.dict(
            ad_script.model_mapping,
            {
                "face_yolov8n.pt": os.path.join(tmp_root, "ad_face.pt"),
                "hand_yolov8n.pt": os.path.join(tmp_root, "ad_hand.pt"),
            },
        ),
        patch.object(ad_script, "ultralytics_predict", return_value=fake_pred),
        patch.object(ad_script, "process_images", side_effect=fake_process_images),
    ):
        script.postprocess_image(p_batch, pp, True, False, tab0, tab1)

    assert [c["salt"] for c in captured_calls] == [
        "ad:0:0",
        "ad:0:1",
        "ad:1:0",
        "ad:1:1",
    ], f"Unexpected salts: {captured_calls}"

    for c in captured_calls:
        assert c["secondary_pass"] is True
        assert c["parent_sync"] is True
        assert c["pos"] == {"hair": "silver"}
        assert c["neg"] == {"neg": "n1"}
        assert c["hr"] == {"hr": "h1"}
        assert c["hr_neg"] == {"hr_neg": "hn1"}

    # Tab 0 overrides vs Tab 1 overrides remained isolated per tab
    assert captured_calls[0]["shift"] == 5.25 and captured_calls[0]["mu"] is False
    assert captured_calls[2]["shift"] == 3.0 and captured_calls[2]["mu"] is False
    assert captured_calls[2]["ztsnr"] is False

    # Batch-end restore marked copy_p._ad_restore_call = True before both before_process and process
    assert restore_events == [
        ("before_process", True),
        ("process", True),
    ], f"Unexpected restore_events: {restore_events}"
    assert not hasattr(p_batch, "_ad_restore_call")


def test_xyz_grid_axes_and_ui_widgets():
    env = _bootstrap()
    ad_script = env["ad_script"]
    ad_ui = env["ad_ui"]
    ALL_ARGS = env["ALL_ARGS"]
    import gradio as gr

    # 1) XYZ Grid axes registration & apply behavior
    class DummyAxisOption:
        def __init__(self, label, type_, apply, choices=None):
            self.label = label
            self.type = type_
            self.apply = apply
            self.choices = choices

    dummy_xyz = types.SimpleNamespace(AxisOption=DummyAxisOption, axis_options=[])
    with patch.object(ad_script, "_grid_reference", return_value=dummy_xyz):
        ad_script.make_axis_on_xyz_grid()

    by_label = {opt.label: opt for opt in dummy_xyz.axis_options}
    assert "[ADetailer] Shift" in by_label
    assert "[ADetailer] Mu by resolution" in by_label
    assert "[ADetailer] Zero Terminal SNR" in by_label

    labels = [opt.label for opt in dummy_xyz.axis_options]
    for legacy_label in ("[ADetailer] Noise Multiplier", "[ADetailer] ControlNet Model"):
        for new_label in (
            "[ADetailer] Shift",
            "[ADetailer] Mu by resolution",
            "[ADetailer] Zero Terminal SNR",
        ):
            assert labels.index(legacy_label) < labels.index(new_label), (
                f"Expected {legacy_label} before {new_label}, got {labels}"
            )

    dummy_p = types.SimpleNamespace()
    by_label["[ADetailer] Shift"].apply(dummy_p, 4.75, [4.75])
    assert dummy_p._ad_xyz["ad_shift"] == 4.75
    assert dummy_p._ad_xyz["ad_use_shift"] is True

    by_label["[ADetailer] Mu by resolution"].apply(dummy_p, "Disabled", ["Disabled"])
    assert dummy_p._ad_xyz["ad_mu_by_resolution"] == "Disabled"
    assert by_label["[ADetailer] Mu by resolution"].choices() == [
        "Use same",
        "Enabled",
        "Disabled",
    ]

    by_label["[ADetailer] Zero Terminal SNR"].apply(dummy_p, "Enabled", ["Enabled"])
    assert dummy_p._ad_xyz["ad_ztsnr"] == "Enabled"
    assert by_label["[ADetailer] Zero Terminal SNR"].choices() == [
        "Use same",
        "Enabled",
        "Disabled",
    ]

    # 2) UI widgets built & wired cleanly in consolidated on_tab_change dep
    from modules.shared import opts

    orig_had_data = "ad_ui_defaults" in opts.data
    orig_data_val = opts.data.get("ad_ui_defaults")
    orig_had_attr = hasattr(opts, "ad_ui_defaults")
    orig_attr_val = getattr(opts, "ad_ui_defaults", False)
    opts.data["ad_ui_defaults"] = False
    setattr(opts, "ad_ui_defaults", False)
    try:
        with gr.Blocks() as demo:
            btn = gr.Button("Generate")
            info = ad_ui.WebuiInfo(
                ad_model_list=["face_yolov8n.pt"],
                sampler_names=["Euler"],
                scheduler_names=["Automatic"],
                t2i_button=btn,
                i2i_button=btn,
                checkpoints_list=["ckptA.safetensors"],
                modules_list=[],
                vae_list=["Automatic"],
            )
            tab_state, infotext_fields = ad_ui._ui_group(n=0, is_img2img=False, webui_info=info)
    finally:
        if orig_had_data:
            opts.data["ad_ui_defaults"] = orig_data_val
        else:
            opts.data.pop("ad_ui_defaults", None)
        if orig_had_attr:
            setattr(opts, "ad_ui_defaults", orig_attr_val)
        elif hasattr(opts, "ad_ui_defaults"):
            delattr(opts, "ad_ui_defaults")

    assert "ad_use_shift" in tab_state.value and tab_state.value["ad_use_shift"] is False
    assert "ad_shift" in tab_state.value and tab_state.value["ad_shift"] == 1.0
    assert tab_state.value["ad_mu_by_resolution"] == "Use same"
    assert tab_state.value["ad_ztsnr"] == "Use same"

    info_names = {name for _, name in infotext_fields if isinstance(name, str)}
    assert "ADetailer use separate shift" in info_names
    assert "ADetailer shift" in info_names
    assert "ADetailer Mu by resolution" in info_names
    assert "ADetailer Zero Terminal SNR" in info_names

    fns = list(demo.fns.values()) if isinstance(demo.fns, dict) else list(demo.fns)
    sync_deps = [bf for bf in fns if bf.fn is ad_ui.on_tab_change and bf.outputs == [tab_state]]
    assert len(sync_deps) == 1
    assert len(sync_deps[0].targets) == len(ALL_ARGS.attrs)

    tab_widgets = sync_deps[0].inputs[1:]
    use_shift_comp = tab_widgets[ALL_ARGS.attrs.index("ad_use_shift")]
    shift_comp = tab_widgets[ALL_ARGS.attrs.index("ad_shift")]
    toggle_deps = [
        bf
        for bf in fns
        if bf.fn is ad_ui.gr_interactive
        and bf.inputs == [use_shift_comp]
        and bf.outputs == [shift_comp]
    ]
    assert len(toggle_deps) == 1
    assert toggle_deps[0].queue is False


def test_gr_state_syncs_after_ui_loadsave():
    from copy import deepcopy
    import json
    import gradio as gr
    from fastapi import FastAPI
    from gradio.state_holder import SessionState
    from modules import ui_loadsave
    from modules.shared import opts

    env = _bootstrap()
    ad_script = env["ad_script"]
    ad_ui = env["ad_ui"]

    clear_fn = getattr(ad_ui, "clear_tab_states", None)
    if callable(clear_fn):
        clear_fn()
    with patch.dict(opts.data, {"ad_ui_defaults": True}):
        with gr.Blocks() as demo:
            t2i_btn = gr.Button("Generate")
            i2i_btn = gr.Button("Generate")
            info = ad_ui.WebuiInfo(
                ad_model_list=["None", "face_yolov8n.pt"],
                sampler_names=["Use same sampler", "Euler"],
                scheduler_names=["Use same scheduler", "Automatic"],
                t2i_button=t2i_btn,
                i2i_button=i2i_btn,
                checkpoints_list=["Use same checkpoint"],
                modules_list=[],
                vae_list=["Use same VAE"],
            )
            components, _ = ad_ui.adui(2, False, info)

    tab0_state = next(c for c in components if isinstance(c, gr.State))
    assert tab0_state.value["ad_model"] == "None"

    stale_val = deepcopy(tab0_state.value)
    edited_val = {**stale_val, "ad_prompt": "LIVE_EDIT", "ad_confidence": 0.77}
    stale_sess = types.SimpleNamespace(state_data={tab0_state._id: deepcopy(stale_val)})
    edited_sess = types.SimpleNamespace(state_data={tab0_state._id: deepcopy(edited_val)})
    demo.state_holder = types.SimpleNamespace(
        session_data={"stale": stale_sess, "edited": edited_sess}
    )

    ui_cfg = {
        "txt2img/ADetailer/value": True,
        "txt2img/ADetailer Detector/value": "face_yolov8n.pt",
        "txt2img/Inpaint Denoising Strength/value": 0.55,
        "txt2img/Use separate shift/mu/value": True,
        "txt2img/ADetailer shift/mu/value": 4.0,
        "txt2img/ADetailer Mu by resolution/value": "Disabled",
        "txt2img/ADetailer Zero Terminal SNR/value": "Enabled",
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(ui_cfg, tf)
        cfg_path = tf.name
    try:
        loadsave = ui_loadsave.UiLoadsave(cfg_path)
        loadsave.add_block(demo, "txt2img")
    finally:
        os.unlink(cfg_path)

    app = FastAPI()
    ad_script.add_api_endpoints(demo, app)

    load_deps = [
        bf
        for bf in demo.fns.values()
        if any(evt == "load" for _, evt in getattr(bf, "targets", []))
    ]
    assert len(load_deps) == 0, f"Unexpected load events: {load_deps}"

    served = SessionState(demo)[tab0_state._id]
    assert served["ad_model"] == "face_yolov8n.pt"
    assert served["ad_denoising_strength"] == 0.55
    assert served["ad_use_shift"] is True
    assert served["ad_shift"] == 4.0
    assert served["ad_mu_by_resolution"] == "Disabled"
    assert served["ad_ztsnr"] == "Enabled"
    assert served["is_api"] == ()
    assert ad_script.AfterDetailerScript.is_ad_enabled(True, served) is True

    assert stale_sess.state_data[tab0_state._id]["ad_model"] == "face_yolov8n.pt"
    assert edited_sess.state_data[tab0_state._id]["ad_prompt"] == "LIVE_EDIT"
    assert edited_sess.state_data[tab0_state._id]["ad_confidence"] == 0.77
    assert len(getattr(ad_ui, "_TAB_STATES", [])) == 0
    route_paths = {getattr(r, "path", None) for r in app.routes}
    assert {"/adetailer/v1/version", "/adetailer/v1/schema", "/adetailer/v1/ad_model"} <= route_paths


def main() -> int:
    tests = [
        test_args_validation_and_extra_params,
        test_family_propagation_same_and_different_checkpoint,
        test_per_tab_family_sampling_overrides,
        test_sequential_masks_and_checkpoint_restore,
        test_color_hook_and_options,
        test_dynamic_prompts_handoff_salt_and_restore_call,
        test_xyz_grid_axes_and_ui_widgets,
        test_gr_state_syncs_after_ui_loadsave,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
            import traceback

            traceback.print_exc()
    if failed:
        print(f"FAILED: {failed}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
