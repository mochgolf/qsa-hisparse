import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from sglang.srt.parser.jinja_template_utils import process_content_for_template_format
from sglang.srt.parser.template_manager import TemplateManager
from sglang_qsa_hisparse.patches.model_compat.qwen4_exp import (
    _forward_qwen4_ids_to_processor,
    _load_qwen4_media_by_token_ids,
    _require_qwen4_segment_tokenization,
    _send_qwen4_multimodal_token_ids,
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


def test_native_chat_ids_reach_the_qwen4_processor_without_retokenizing():
    tokenizer = type("Qwen4Tokenizer", (), {"chat_template": None})()
    processor = type("Qwen4VLProcessor", (), {})()
    serving = SimpleNamespace(
        template_manager=TemplateManager(),
        tokenizer_manager=SimpleNamespace(tokenizer=tokenizer, processor=processor),
    )
    token_ids = [41, 17, 32, 89]
    messages = SimpleNamespace(prompt_ids=token_ids, image_data=["image"], video_data=None)
    assert _require_qwen4_segment_tokenization(False, serving) is True
    assert _send_qwen4_multimodal_token_ids(
        ("text", "decoded"), serving, messages, True
    ) == ("input_ids", token_ids)

    media_processor = SimpleNamespace(
        _processor=processor,
        validate_mm_data=Mock(),
        _all_mm_data_is_preprocessed=Mock(return_value=False),
        fast_load_mm_data=AsyncMock(return_value=SimpleNamespace(input_ids=token_ids)),
    )
    legacy_loader = AsyncMock()
    loaded = asyncio.run(
        _load_qwen4_media_by_token_ids(
            legacy_loader, media_processor, token_ids, "markers", image_data=["image"]
        )
    )
    legacy_loader.assert_not_awaited()
    media_processor.validate_mm_data.assert_called_once_with(["image"], None, None)
    assert media_processor.fast_load_mm_data.await_args.kwargs["input_ids"] is token_ids
    _, kwargs = _forward_qwen4_ids_to_processor(
        media_processor, loaded, "markers", do_sample_frames=False
    )
    assert kwargs == {"input_ids": token_ids, "do_sample_frames": False}
