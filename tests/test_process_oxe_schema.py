import io

import numpy as np
from PIL import Image
import tensorflow as tf

from data_pipeline.process_oxe import (
    _extract_robot_action,
    _read_step_strings,
    _schema_summary,
    _select_image_key,
)


def _image_bytes():
    image = Image.fromarray(np.zeros((4, 5, 3), dtype=np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _feature_bytes(values):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=values))


def _feature_float(values):
    return tf.train.Feature(float_list=tf.train.FloatList(value=values))


def _feature_int(values):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=values))


def _example(features):
    return tf.train.Example(features=tf.train.Features(feature=features))


def test_schema_summary_handles_bridge_style_split_action():
    example = _example(
        {
            "steps/observation/image": _feature_bytes([_image_bytes(), _image_bytes()]),
            "steps/action/world_vector": _feature_float([1, 2, 3, 4, 5, 6]),
            "steps/action/rotation_delta": _feature_float([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
            "steps/action/open_gripper": _feature_int([1, 0]),
            "steps/action/terminate_episode": _feature_int([0, 1]),
            "steps/observation/natural_language_instruction": _feature_bytes([b"pick cup"]),
            "steps/reward": _feature_float([0, 1]),
            "steps/is_terminal": _feature_int([0, 1]),
        }
    )

    summary = _schema_summary(example)
    action, action_schema = _extract_robot_action(example, 2)
    language, language_key = _read_step_strings(
        example, ("steps/observation/natural_language_instruction",), 2
    )

    assert summary["image_key"] == "steps/observation/image"
    assert summary["action_schema"]["type"] == "split_concat"
    assert summary["action_schema"]["dim"] == 8
    assert action.shape == (2, 8)
    assert action_schema["source_keys"][-1] == "steps/action/terminate_episode"
    assert language == ["pick cup", "pick cup"]
    assert language_key == "steps/observation/natural_language_instruction"


def test_schema_summary_handles_flat_action_and_language_key():
    example = _example(
        {
            "steps/observation/rgb_static": _feature_bytes([_image_bytes(), _image_bytes(), _image_bytes()]),
            "steps/action": _feature_float(list(range(21))),
            "steps/language_instruction": _feature_bytes([b"open drawer", b"open drawer", b"open drawer"]),
            "steps/discount": _feature_float([1, 1, 0]),
        }
    )

    action, action_schema = _extract_robot_action(example, 3)
    assert _select_image_key(example) == "steps/observation/rgb_static"
    assert action_schema == {"type": "flat", "source_keys": ["steps/action"], "dim": 7}
    assert action.shape == (3, 7)
    assert action[2, 6] == 20


def test_missing_action_is_explicit_in_schema():
    example = _example(
        {
            "steps/observation/image": _feature_bytes([_image_bytes()]),
        }
    )

    action, action_schema = _extract_robot_action(example, 1)
    assert action.shape == (1, 0)
    assert action_schema["type"] == "missing"
    assert action_schema["dim"] == 0


def test_int_encoded_instruction_is_decoded_per_step():
    text = "place your arm right"
    width = 32
    encoded = list(text.encode("utf-8"))
    padded = encoded + [0] * (width - len(encoded))
    example = _example(
        {
            "steps/observation/rgb": _feature_bytes([_image_bytes(), _image_bytes()]),
            "steps/observation/instruction": _feature_int(padded + padded),
            "steps/action": _feature_float([0, 1, 2, 3]),
            "steps/reward": _feature_float([0, 1]),
        }
    )

    language, language_key = _read_step_strings(example, ("steps/observation/instruction",), 2)
    summary = _schema_summary(example)

    assert language == [text, text]
    assert language_key == "steps/observation/instruction"
    assert summary["has_language"] is True
