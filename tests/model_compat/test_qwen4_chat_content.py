from types import SimpleNamespace

import pytest

from sglang.srt.parser.jinja_template_utils import process_content_for_template_format
from sglang.srt.parser.template_manager import TemplateManager
from sglang_qsa_hisparse.patches.model_compat.qwen4_exp import (
    _use_qwen4_multimodal_content,
)


def tokenizer_manager(model_type="qwen4_moe", multimodal=True, template=None):
    return SimpleNamespace(
        tokenizer=SimpleNamespace(chat_template=template),
        processor=None,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                text_config=SimpleNamespace(source_model_type=model_type)
            ),
            is_multimodal=multimodal,
        ),
    )


def test_qwen4_native_fallback_preserves_image_order_and_url():
    manager = TemplateManager()
    tokenizer = tokenizer_manager()
    manager.load_chat_template(tokenizer, None, "checkpoint")
    assert manager.jinja_template_content_format == "string"
    _use_qwen4_multimodal_content(None, manager, tokenizer, None, "checkpoint")
    assert manager.jinja_template_may_reorder_tool_results

    images = []
    message = process_content_for_template_format(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "text", "text": " and report the color."},
            ],
        },
        manager.jinja_template_content_format,
        images,
        [],
        [],
        [],
    )

    assert [image.url for image in images] == ["data:image/png;base64,AA=="]
    assert message["content"] == [
        {"type": "text", "text": "Inspect "},
        {"type": "image"},
        {"type": "text", "text": " and report the color."},
    ]


@pytest.mark.parametrize(
    ("model_type", "multimodal", "template", "explicit_template"),
    [
        ("other", True, None, None),
        ("qwen4_moe", False, None, None),
        ("qwen4_moe", True, "{{ messages[0].content }}", None),
        ("qwen4_moe", True, None, "my-template"),
    ],
)
def test_only_the_multimodal_qwen4_fallback_is_changed(
    model_type, multimodal, template, explicit_template
):
    manager = TemplateManager()
    tokenizer = tokenizer_manager(model_type, multimodal, template)
    manager.load_chat_template(tokenizer, None, "checkpoint")
    assert manager.jinja_template_content_format == "string"
    _use_qwen4_multimodal_content(
        None, manager, tokenizer, explicit_template, "checkpoint"
    )
    assert manager.jinja_template_content_format == "string"
    assert not manager.jinja_template_may_reorder_tool_results
