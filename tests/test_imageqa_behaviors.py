"""六个故障场景的回归测试：引用标识、多图并存、原分辨率、删除失效、编号唯一、可追溯。"""

import base64
import hashlib
import io

import pytest

from ai import imageqa as mod

pytest.importorskip("PIL", reason="行为测试需要 Pillow 生成原始图片")


def make_png(width, height, digit):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(image).text((10, 10), str(digit), fill="black")
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=False)
    return buffer.getvalue()


@pytest.fixture
def raw_images():
    return {
        "first": make_png(1200, 900, 12345),
        "second": make_png(1600, 1200, 67890),
        "third": make_png(64, 48, 11),
    }


def test_identity_is_image_id_not_position(raw_images,):
    session = mod.new_session()
    first = session.add_image(raw_images["first"])
    second = session.add_image(raw_images["second"])

    assert session.resolve(first.id).id == first.id
    assert session.resolve("#2").id == second.id
    assert session.resolve(2).id == second.id
    # 编号越界不会按列表位置退回第一张
    assert session.resolve(99) is None


def test_second_upload_does_not_evict_first(raw_images):
    session = mod.new_session()
    first = session.add_image(raw_images["first"])
    session.add_image(raw_images["second"])

    context = session.build_context()
    assert context["count"] == 2
    assert set(context["refs"]) == {
        first.id,
        session.resolve("#2").id,
    }
    assert [entry["width"] for entry in context["images"]] == [1200, 1600]
    assert context["supersedes_previous"] is False


def test_delivery_keeps_native_bytes(raw_images):
    session = mod.new_session()
    first = session.add_image(raw_images["first"])

    rendered = session.render([first.id])
    part = rendered["parts"][0]
    assert part["scaled"] is False
    assert (part["width"], part["height"]) == (1200, 900)
    payload = part["data_uri"].split(",", 1)[1]
    assert base64.b64decode(payload) == raw_images["first"]
    assert part["sha256"] == hashlib.sha256(raw_images["first"]).hexdigest()


def test_delete_invalidates_references(raw_images):
    session = mod.new_session()
    session.add_image(raw_images["first"])
    second = session.add_image(raw_images["second"])

    answer = session.ask("第二张图", refs=[second.id], answers={second.id: "67890"})
    assert session.trace(answer)["valid"] is True

    result = session.delete(second.id)
    assert result["status"] == "expired"
    assert result["stale_refs"][0]["trace_id"] == answer.trace_id

    # 再次追问同一编号：不得复活已删除图片的内容
    again = session.ask("再说一次第二张图", refs=["#2"])
    assert again.status == "expired_refs"
    assert "67890" not in again.text
    assert session.trace(again)["answer"]["expired_refs"][0]["id"] == second.id

    fallback = mod.fallback_imageqa("#2", session=session)
    assert fallback["status"] == "expired"
    assert fallback["content"] is None


def test_numbers_unique_and_never_reused(raw_images):
    session = mod.new_session()
    first = session.add_image(raw_images["first"])
    second = session.add_image(raw_images["second"])
    session.add_image(raw_images["third"])
    assert {first.number, second.number} == {1, 2}

    # 重复上传相同内容：沿用原 id 与编号
    again = session.add_image(raw_images["third"])
    assert (again.id, again.number) == (session.resolve(3).id, 3)

    # 删除后编号永久退役，新图片拿新编号
    session.delete(second.id)
    fourth = session.add_image(make_png(320, 200, 42))
    assert fourth.number == 4
    assert second.number not in session._active_numbers
    assert session.validate()["ok"] is True


def test_answer_is_traceable_to_source_image(raw_images):
    session = mod.new_session()
    first = session.add_image(raw_images["first"])
    second = session.add_image(raw_images["second"])

    answer = session.ask(
        "两张图分别是多少",
        refs=[first.id, second.id],
        answers={first.id: "12345", second.id: "67890"},
    )
    traced = session.trace(answer)
    assert traced["valid"] is True
    assert traced["resolution_key"] == "image_id"
    assert [seg["id"] for seg in traced["answer"]["segments"]] == [first.id, second.id]
    assert [seg["number"] for seg in traced["answer"]["segments"]] == [1, 2]
    assert traced["answer"]["segments"][0]["sha256"] == hashlib.sha256(
        raw_images["first"]
    ).hexdigest()


def test_replay_is_deterministic(raw_images):
    session = mod.new_session()
    session.add_image(raw_images["first"])
    session.add_image(raw_images["second"])
    session.build_context()
    session.delete("#2")

    assert mod.determinism_imageqa(session=session)["deterministic"] is True
    assert mod.replay_imageqa(session=session)["matches_source"] is True
