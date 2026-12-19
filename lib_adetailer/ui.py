from ast import literal_eval
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any

import gradio as gr

try:
    from gradio_rangeslider import RangeSlider
except ImportError:
    RangeSlider = None

from modules.shared import opts
from modules.ui_components import FormColumn, FormRow, InputAccordion

from . import __version__
from .args import ALL_ARGS, MASK_MERGE_INVERT
from .controlnet import CNET_AVAILABLE, get_cn_models, get_cn_modules


class Widgets(SimpleNamespace):
    def tolist(self):
        return [getattr(self, attr) for attr in ALL_ARGS.attrs]


@dataclass
class WebuiInfo:
    ad_model_list: list[str]
    sampler_names: list[str]
    scheduler_names: list[str]
    t2i_button: gr.Button
    i2i_button: gr.Button
    checkpoints_list: list[str]
    modules_list: list[str]
    vae_list: list[str]


# region Utils


_TAB_STATES: list[tuple[gr.State, Widgets]] = []


def clear_tab_states() -> None:
    _TAB_STATES.clear()


def refresh_tab_states(demo: gr.Blocks | None = None) -> None:
    state_holder = getattr(demo, "state_holder", None) if demo is not None else None
    session_data = getattr(state_holder, "session_data", None)
    sessions = list(session_data.values()) if isinstance(session_data, dict) else []
    for state, widgets in _TAB_STATES:
        stale = state.value
        fresh = state_init(widgets)
        state.value = fresh
        state_id = getattr(state, "_id", None)
        for sess in sessions:
            state_data = getattr(sess, "state_data", None)
            if (
                isinstance(state_data, dict)
                and state_id in state_data
                and state_data.get(state_id) == stale
            ):
                state_data[state_id] = deepcopy(fresh)
    _TAB_STATES.clear()


def gr_interactive(value: bool) -> gr.update:
    return gr.update(visible=value, interactive=value)


def ordinal(n: int) -> str:
    d = {1: "st", 2: "nd", 3: "rd"}
    return str(n) + ("th" if 11 <= n % 100 <= 13 else d.get(n % 10, "th"))


def suffix(n: int, c: str = " ") -> str:
    return "" if n == 0 else c + ordinal(n + 1)


def p_suffix(n: int, c: str = " ") -> str:
    return "" if (not opts.ad_ui_defaults or n == 0) else c + ordinal(n + 1)


def on_widget_change(state: dict, value: Any, *, attr: str):
    updated = dict(state) if isinstance(state, dict) else {}
    updated[attr] = value
    updated["is_api"] = ()
    return updated


def on_tab_change(state: dict, *values: Any):
    updated = dict(state) if isinstance(state, dict) else {}
    for attr, value in zip(ALL_ARGS.attrs, values):
        updated[attr] = value
    updated["is_api"] = ()
    return updated


def on_generate(state: dict, *values: Any):
    return on_tab_change(state, *values)


def elem_id(item_id: str, n: int, is_img2img: bool) -> str:
    tab = "img2img" if is_img2img else "txt2img"
    suf = "" if n is None else suffix(n, "_")
    return f"script_{tab}_adetailer_{item_id}{suf}"


def state_init(w: Widgets) -> dict[str, Any]:
    state = {attr: getattr(w, attr).value for attr in ALL_ARGS.attrs}
    state["is_api"] = ()
    return state


CLASSES_PLACEHOLDER = 'Comma-separated class numbers or names to detect (e.g. "0,1" or "face,hand")'
WORLD_CLASSES_PLACEHOLDER = 'Comma-separated class names to detect (e.g. "person,cat" ; default: COCO 80 classes)'


def on_ad_model_update(model: str):
    # every Ultralytics detector takes classes, MediaPipe ones do not
    if not model.lower().endswith(".pt"):
        return gr.update(visible=False)
    if "-world" in model:
        return gr.update(visible=True, placeholder=WORLD_CLASSES_PLACEHOLDER)
    return gr.update(visible=True, placeholder=CLASSES_PLACEHOLDER)


# region UI


def adui(num_models: int, is_img2img: bool, webui_info: WebuiInfo):
    states = []
    infotext_fields = []
    eid = partial(elem_id, n=None, is_img2img=is_img2img)

    with InputAccordion(
        value=False, label="ADetailer", elem_id=eid("ad_main_accordion")
    ) as ad_enable:
        with gr.Row():
            with gr.Column(scale=10):
                ad_skip_img2img = gr.Checkbox(
                    value=False,
                    label="Skip img2img",
                    visible=is_img2img,
                    elem_id=eid("ad_skip_img2img"),
                )
            with gr.Column(scale=1, min_width=80):
                gr.Markdown(
                    f"ver. {__version__}",
                    elem_id=eid("ad_version"),
                )

        infotext_fields.append((ad_enable, "ADetailer enable"))
        infotext_fields.append((ad_skip_img2img, "ADetailer skip img2img"))

        with gr.Tabs():
            for n in range(num_models):
                with gr.Tab(label=ordinal(n + 1)):
                    state, infofields = _ui_group(
                        n=n,
                        is_img2img=is_img2img,
                        webui_info=webui_info,
                    )

                states.append(state)
                infotext_fields.extend(infofields)

    components = [ad_enable, ad_skip_img2img, *states]
    return components, infotext_fields


def _ui_group(n: int, is_img2img: bool, webui_info: WebuiInfo):
    w = Widgets()
    eid = partial(elem_id, n=n, is_img2img=is_img2img)

    w.ad_tab_enable = gr.Checkbox(
        value=(n == 0),
        label=f"Enable {ordinal(n + 1)} Tab",
        elem_id=eid("ad_tab_enable"),
    )

    with FormColumn():
        w.ad_model = gr.Dropdown(
            label="ADetailer Detector" + p_suffix(n),
            choices=["None", *webui_info.ad_model_list],
            value="None",
            type="value",
            elem_id=eid("ad_model"),
        )
        w.ad_model_classes = gr.Textbox(
            label="Detector Classes" + p_suffix(n),
            value="",
            visible=False,
            placeholder=CLASSES_PLACEHOLDER,
            lines=1,
            max_lines=1,
            elem_id=eid("ad_model_classes"),
        )

        def init_classes(model: str):
            # the detector saved in ui-config.json is set without a change event
            update = on_ad_model_update(model)
            w.ad_model_classes.visible = update["visible"]
            if "placeholder" in update:
                w.ad_model_classes.placeholder = update["placeholder"]

        w.ad_model.init_field = init_classes

        w.ad_model.change(
            fn=on_ad_model_update,
            inputs=[w.ad_model],
            outputs=[w.ad_model_classes],
            queue=False,
            show_progress=False,
        )

        with FormColumn():
            with gr.Row(elem_id=eid("ad_toprow_prompt")):
                w.ad_prompt = gr.Textbox(
                    value="",
                    label="ad_prompt" + p_suffix(n),
                    show_label=False,
                    lines=3,
                    max_lines=6,
                    placeholder="ADetailer Prompt"
                    + p_suffix(n)
                    + "\n(if blank, the original prompt is used)",
                    elem_id=eid("ad_prompt"),
                )
            with gr.Row(elem_id=eid("ad_toprow_negative_prompt")):
                w.ad_negative_prompt = gr.Textbox(
                    value="",
                    label="ad_negative_prompt" + p_suffix(n),
                    show_label=False,
                    lines=3,
                    max_lines=6,
                    placeholder="ADetailer Negative Prompt"
                    + p_suffix(n)
                    + "\n(if blank, the original negative prompt is used)",
                    elem_id=eid("ad_negative_prompt"),
                )

    with gr.Column(variant="compact"):
        with gr.Accordion("Detection", open=False):
            detection(w, n, is_img2img)
        with gr.Accordion("Mask Preprocessing", open=False):
            mask_preprocessing(w, n, is_img2img)
        with gr.Accordion("Inpaint Parameters", open=False):
            inpainting(w, n, is_img2img, webui_info)
        with gr.Accordion("ControlNet", open=False, visible=CNET_AVAILABLE):
            controlnet(w, n, is_img2img)

    state = gr.State(state_init(w))
    _TAB_STATES.append((state, w))

    widgets = w.tolist()
    if not opts.ad_ui_defaults:
        for widget in widgets:
            widget.do_not_save_to_config = True

    gr.on(
        triggers=[widget.change for widget in widgets],
        fn=on_tab_change,
        inputs=[state, *widgets],
        outputs=state,
        queue=False,
        show_progress="hidden",
        trigger_mode="always_last",
    )

    infotext_fields: list[tuple[str, str]] = []

    def _parse(d: dict, index: int = None):
        v = d.get("ADetailer ControlNet guidance start/end" + suffix(n), None)
        if v is None:
            return gr.skip()
        v = literal_eval(v)
        return gr.update(value=v if index is None else v[index])

    def _split(d: dict):
        v: str = d.get("ADetailer Modules" + suffix(n), None)
        return gr.skip() if v is None else gr.update(value=v.split(", "))

    for attr, name in ALL_ARGS:
        if name == "ADetailer ControlNet guidance start/end":
            if sliders := getattr(w, "guidance_sliders", None):
                for i, slider in enumerate(sliders):
                    infotext_fields.append((slider, partial(_parse, index=i)))
            else:
                infotext_fields.append((getattr(w, attr), _parse))
        elif name == "ADetailer Modules":
            infotext_fields.append((getattr(w, attr), _split))
        else:
            infotext_fields.append((getattr(w, attr), name + suffix(n)))

    return state, infotext_fields


# region SubGroups


def detection(w: Widgets, n: int, is_img2img: bool):
    eid = partial(elem_id, n=n, is_img2img=is_img2img)

    with FormColumn():
        w.ad_confidence = gr.Slider(
            label="Confidence Threshold" + p_suffix(n),
            minimum=0.0,
            maximum=1.0,
            step=0.05,
            value=0.3,
            elem_id=eid("ad_confidence"),
        )

        with FormRow():
            w.ad_mask_min_ratio = gr.Slider(
                label="Min Area Ratio" + p_suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.05,
                value=0.0,
                elem_id=eid("ad_mask_min_ratio"),
            )
            w.ad_mask_max_ratio = gr.Slider(
                label="Max Area Ratio" + p_suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.05,
                value=1.0,
                elem_id=eid("ad_mask_max_ratio"),
            )

        with FormRow():
            w.ad_mask_k = gr.Slider(
                label="Keep only the top n masks" + p_suffix(n),
                info="0 for unlimited",
                minimum=0,
                maximum=10,
                step=1,
                value=0,
                elem_id=eid("ad_mask_k"),
            )
            w.ad_mask_filter_method = gr.Radio(
                label="Filter Method" + p_suffix(n),
                choices=("Area", "Confidence"),
                value="Area",
                elem_id=eid("ad_mask_filter_method"),
            )


def mask_preprocessing(w: Widgets, n: int, is_img2img: bool):
    eid = partial(elem_id, n=n, is_img2img=is_img2img)

    with FormColumn():
        with FormRow():
            w.ad_x_offset = gr.Slider(
                label="Offset: Right (+) / Left(-)" + p_suffix(n),
                minimum=-256,
                maximum=256,
                step=4,
                value=0,
                elem_id=eid("ad_x_offset"),
            )
            w.ad_y_offset = gr.Slider(
                label="Offset: Up (+) / Down (-)" + p_suffix(n),
                minimum=-256,
                maximum=256,
                step=4,
                value=0,
                elem_id=eid("ad_y_offset"),
            )
            w.ad_dilate_erode = gr.Slider(
                label="Mask: Dilation (+) / Erosion (-)" + p_suffix(n),
                minimum=-256,
                maximum=256,
                step=4,
                value=4,
                elem_id=eid("ad_dilate_erode"),
            )

        w.ad_mask_merge_invert = gr.Radio(
            label="Masks Merge Mode" + p_suffix(n),
            choices=MASK_MERGE_INVERT,
            value="None",
            elem_id=eid("ad_mask_merge_invert"),
        )


def inpainting(w: Widgets, n: int, is_img2img: bool, webui_info: WebuiInfo):
    eid = partial(elem_id, n=n, is_img2img=is_img2img)

    with FormColumn():
        w.ad_color_matching = gr.Checkbox(
            value=False,
            label="Color matching (mask boundary)" + p_suffix(n),
            elem_id=eid("ad_color_matching"),
        )
        w.ad_mask_blur = gr.Slider(
            label="Inpaint Mask Blur" + p_suffix(n),
            minimum=0,
            maximum=64,
            step=4,
            value=4,
            elem_id=eid("ad_mask_blur"),
        )

        with FormRow():
            with gr.Column(variant="compact"):
                w.ad_inpaint_only_masked = gr.Checkbox(
                    value=True,
                    label="Inpaint Only Masked" + p_suffix(n),
                    elem_id=eid("ad_inpaint_only_masked"),
                )
                w.ad_inpaint_only_masked_padding = gr.Slider(
                    label="Only masked padding" + p_suffix(n),
                    minimum=0,
                    maximum=256,
                    step=4,
                    value=32,
                    visible=True,
                    elem_id=eid("ad_inpaint_only_masked_padding"),
                )

                w.ad_inpaint_only_masked.change(
                    fn=gr_interactive,
                    inputs=[w.ad_inpaint_only_masked],
                    outputs=[w.ad_inpaint_only_masked_padding],
                    queue=False,
                    show_progress=False,
                )

            with gr.Column(variant="compact"):
                w.ad_use_noise_multiplier = gr.Checkbox(
                    value=False,
                    label="Use separate Noise Multiplier" + p_suffix(n),
                    elem_id=eid("ad_use_noise_multiplier"),
                )
                w.ad_noise_multiplier = gr.Slider(
                    label="Adetailer Noise Multiplier" + p_suffix(n),
                    minimum=0.5,
                    maximum=1.5,
                    step=0.05,
                    value=1.0,
                    visible=False,
                    elem_id=eid("ad_noise_multiplier"),
                )

                w.ad_use_noise_multiplier.change(
                    fn=gr_interactive,
                    inputs=[w.ad_use_noise_multiplier],
                    outputs=[w.ad_noise_multiplier],
                    queue=False,
                    show_progress=False,
                )

        with gr.Column(variant="compact"):
            w.ad_use_sampler = gr.Checkbox(
                value=False,
                label="Use different Sampler/Scheduler" + p_suffix(n),
                elem_id=eid("ad_use_sampler"),
            )

            sampler_names = ["Use same sampler", *webui_info.sampler_names]
            scheduler_names = ["Use same scheduler", *webui_info.scheduler_names]

            with FormRow():
                w.ad_sampler = gr.Dropdown(
                    label="ADetailer Sampler" + p_suffix(n),
                    choices=sampler_names,
                    value=sampler_names[0],
                    visible=False,
                    elem_id=eid("ad_sampler"),
                )
                w.ad_scheduler = gr.Dropdown(
                    label="ADetailer Scheduler" + p_suffix(n),
                    choices=scheduler_names,
                    value=scheduler_names[0],
                    visible=False,
                    elem_id=eid("ad_scheduler"),
                )

                w.ad_use_sampler.change(
                    fn=lambda value: (gr_interactive(value), gr_interactive(value)),
                    inputs=[w.ad_use_sampler],
                    outputs=[w.ad_sampler, w.ad_scheduler],
                    queue=False,
                    show_progress=False,
                )

        with gr.Column(variant="compact"):
            with FormRow():
                w.ad_use_shift = gr.Checkbox(
                    label="Use separate shift/mu" + p_suffix(n),
                    value=False,
                    elem_id=eid("ad_use_shift"),
                )
                w.ad_shift = gr.Slider(
                    label="ADetailer shift/mu" + p_suffix(n),
                    minimum=0.0,
                    maximum=100.0,
                    step=0.01,
                    value=1.0,
                    visible=False,
                    elem_id=eid("ad_shift"),
                )

                w.ad_use_shift.change(
                    fn=gr_interactive,
                    inputs=[w.ad_use_shift],
                    outputs=[w.ad_shift],
                    queue=False,
                    show_progress=False,
                )

            with FormRow():
                w.ad_mu_by_resolution = gr.Dropdown(
                    label="ADetailer Mu by resolution" + p_suffix(n),
                    choices=["Use same", "Enabled", "Disabled"],
                    value="Use same",
                    elem_id=eid("ad_mu_by_resolution"),
                )
                w.ad_ztsnr = gr.Dropdown(
                    label="ADetailer Zero Terminal SNR" + p_suffix(n),
                    choices=["Use same", "Enabled", "Disabled"],
                    value="Use same",
                    elem_id=eid("ad_ztsnr"),
                )

        with gr.Column(variant="compact"):
            w.ad_use_inpaint_width_height = gr.Checkbox(
                value=False,
                label="Use separate Width/Height" + p_suffix(n),
                elem_id=eid("ad_use_inpaint_width_height"),
            )

            with FormRow():
                w.ad_inpaint_width = gr.Slider(
                    label="Inpaint Width" + p_suffix(n),
                    minimum=64,
                    maximum=2048,
                    step=64,
                    value=512,
                    visible=False,
                    elem_id=eid("ad_inpaint_width"),
                )
                w.ad_inpaint_height = gr.Slider(
                    label="Inpaint Height" + p_suffix(n),
                    minimum=64,
                    maximum=2048,
                    step=64,
                    value=512,
                    visible=False,
                    elem_id=eid("ad_inpaint_height"),
                )

                w.ad_use_inpaint_width_height.change(
                    fn=lambda value: (gr_interactive(value), gr_interactive(value)),
                    inputs=[w.ad_use_inpaint_width_height],
                    outputs=[w.ad_inpaint_width, w.ad_inpaint_height],
                    queue=False,
                    show_progress=False,
                )

        with FormRow():
            with gr.Column(variant="compact"):
                w.ad_use_steps = gr.Checkbox(
                    value=False,
                    label="Use separate Steps" + p_suffix(n),
                    elem_id=eid("ad_use_steps"),
                )
                w.ad_steps = gr.Slider(
                    label="ADetailer Steps" + p_suffix(n),
                    minimum=1,
                    maximum=150,
                    step=1,
                    value=20,
                    visible=False,
                    elem_id=eid("ad_steps"),
                )

                w.ad_use_steps.change(
                    fn=gr_interactive,
                    inputs=[w.ad_use_steps],
                    outputs=[w.ad_steps],
                    queue=False,
                    show_progress=False,
                )

            with gr.Column(variant="compact"):
                w.ad_use_cfg_scale = gr.Checkbox(
                    value=False,
                    label="Use separate CFG Scale" + p_suffix(n),
                    elem_id=eid("ad_use_cfg_scale"),
                )
                w.ad_cfg_scale = gr.Slider(
                    label="ADetailer CFG Scale" + p_suffix(n),
                    minimum=1.0,
                    maximum=24.0,
                    step=0.5,
                    value=4.0,
                    visible=False,
                    elem_id=eid("ad_cfg_scale"),
                )

                w.ad_use_cfg_scale.change(
                    fn=gr_interactive,
                    inputs=[w.ad_use_cfg_scale],
                    outputs=[w.ad_cfg_scale],
                    queue=False,
                    show_progress=False,
                )

        with FormRow():
            with gr.Column(variant="compact"):
                w.ad_use_checkpoint = gr.Checkbox(
                    value=False,
                    label="Use separate Checkpoint" + p_suffix(n),
                    elem_id=eid("ad_use_checkpoint"),
                )
                w.ad_checkpoint = gr.Dropdown(
                    label="ADetailer Checkpoint" + p_suffix(n),
                    choices=webui_info.checkpoints_list,
                    value=next(iter(webui_info.checkpoints_list), None),
                    visible=False,
                    elem_id=eid("ad_checkpoint"),
                )

                w.ad_use_checkpoint.change(
                    fn=gr_interactive,
                    inputs=[w.ad_use_checkpoint],
                    outputs=[w.ad_checkpoint],
                    queue=False,
                    show_progress=False,
                )

            with gr.Column(variant="compact"):
                w.ad_use_vae = gr.Checkbox(
                    value=False,
                    label="Use separate VAE" + p_suffix(n),
                    elem_id=eid("ad_use_vae"),
                )
                w.ad_vae = gr.Dropdown(
                    label="ADetailer VAE" + p_suffix(n),
                    choices=webui_info.vae_list,
                    value=webui_info.vae_list[0],
                    visible=False,
                    elem_id=eid("ad_vae"),
                )

                w.ad_use_vae.change(
                    fn=gr_interactive,
                    inputs=[w.ad_use_vae],
                    outputs=[w.ad_vae],
                    queue=False,
                    show_progress=False,
                )

            with gr.Column(variant="compact", visible=False) as modules_ui:
                w.ad_use_modules = gr.Checkbox(
                    value=False,
                    label="Use separate Modules" + p_suffix(n),
                    elem_id=eid("ad_use_modules"),
                )
                w.ad_modules = gr.Dropdown(
                    label="ADetailer Modules" + p_suffix(n),
                    choices=webui_info.modules_list,
                    value=[],
                    multiselect=True,
                    visible=False,
                    elem_id=eid("ad_modules"),
                )

                w.ad_use_modules.change(
                    fn=gr_interactive,
                    inputs=[w.ad_use_modules],
                    outputs=[w.ad_modules],
                    queue=False,
                    show_progress=False,
                )

            w.ad_use_checkpoint.change(
                fn=lambda ckpt: gr.update(visible=ckpt),
                inputs=[w.ad_use_checkpoint],
                outputs=[modules_ui],
                queue=False,
                show_progress=False,
            )

        with FormRow():
            w.ad_restore_face = gr.Checkbox(
                value=False,
                label="Restore Faces after ADetailer" + p_suffix(n),
                elem_id=eid("ad_restore_face"),
            )

            w.ad_denoising_strength = gr.Slider(
                label="Inpaint Denoising Strength" + p_suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.05,
                value=0.5,
                elem_id=eid("ad_denoising_strength"),
            )


def controlnet(w: Widgets, n: int, is_img2img: bool):
    eid = partial(elem_id, n=n, is_img2img=is_img2img)

    with FormColumn():
        with FormRow():
            w.ad_controlnet_module = gr.Dropdown(
                label="ControlNet Module" + p_suffix(n),
                choices=get_cn_modules(),
                value="None",
                type="value",
                elem_id=eid("ad_controlnet_module"),
            )
            w.ad_controlnet_model = gr.Dropdown(
                label="ControlNet Model" + p_suffix(n),
                choices=get_cn_models(),
                value="None",
                type="value",
                elem_id=eid("ad_controlnet_model"),
            )

        with FormRow():
            w.ad_controlnet_weight = gr.Slider(
                label="ControlNet Weight" + p_suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.05,
                value=1.0,
                elem_id=eid("ad_controlnet_weight"),
            )
            if RangeSlider is not None:
                w.ad_controlnet_guidance_start_end = RangeSlider(
                    label="ControlNet Guidance Start/End",
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=(0.0, 1.0),
                    elem_id=eid("ad_controlnet_guidance_start_end"),
                )
            else:
                guidance_sliders(w, n, eid)


def guidance_sliders(w: Widgets, n: int, eid):
    # without gradio_rangeslider, two sliders feed the (start, end) tuple
    start = gr.Slider(
        label="ControlNet Guidance Start" + p_suffix(n),
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        value=0.0,
        elem_id=eid("ad_controlnet_guidance_start"),
    )
    end = gr.Slider(
        label="ControlNet Guidance End" + p_suffix(n),
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        value=1.0,
        elem_id=eid("ad_controlnet_guidance_end"),
    )
    w.ad_controlnet_guidance_start_end = gr.State((0.0, 1.0))
    w.guidance_sliders = (start, end)

    for slider in w.guidance_sliders:
        slider.change(
            fn=lambda a, b: (a, b),
            inputs=[start, end],
            outputs=w.ad_controlnet_guidance_start_end,
            queue=False,
            show_progress=False,
        )
