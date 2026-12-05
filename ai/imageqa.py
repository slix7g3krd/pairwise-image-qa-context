"""图片问答多轮上下文引擎。

设计要点（与题目中的六个故障一一对应）：

1. 引用按图片标识
   - 图片一经载入即获得内容寻址的稳定 ``id``（``img_<sha256 前 12 位>``），
     所有后续引用（问题、答案、删除、渲染）都以 ``id`` 为主键。
     实际请求中出现的 ``#3`` 这类编号会被解析成 ``id`` 后才使用，
     不会按列表下标取图。

2. 上下文按多图并存
   - 会话保存所有未删除的图片，后续上传只会追加，不会覆盖旧图；
     ``build_imageqa`` 每次从全部活动图片重建上下文。

3. 传图按原分辨率
   - 载入时只探测尺寸/格式，字节原样保存；``render_imageqa``
     输出原始字节（base64），从不生成缩略图。

4. 删除按引用失效
   - ``delete`` 将引用标记为失效；指向它的旧引用永远返回 ``expired``，
     不会回退到同内容的新副本或残留缓存答案。

5. 编号按会话唯一
   - 编号在会话内单调分配，不重复、不复用；删除后的编号永久退役，
     重复上传同一内容沿用原 ``id`` 与编号，不会生成第二个编号。

6. 回答按引用可追溯
   - 每条回答记录 ``trace_id`` 与逐图来源（id/编号/sha256），
     可据此审计“这句话来自哪张图”；内容与引用不一致时会被 ``validate``
     与 ``trace`` 标出。

除上述入口外，本模块不依赖任何外部模型；答案文本由调用方按图片传入，
模块负责引用绑定、上下文拼装、时效与追溯。图像探测/解码依赖 Pillow，
未安装 Pillow 时仍可工作，但只接受已带尺寸元数据的来源。
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

try:  # Pillow 仅用于探测原图尺寸与格式，不做任何缩放。
    from PIL import Image as _PILImage
except Exception:  # pragma: no cover - 环境无 Pillow 时降级
    _PILImage = None


# ---------------------------------------------------------------------------
# 基础类型
# ---------------------------------------------------------------------------


class ImageQAError(ValueError):
    """非法引用、损坏图片源等可预期错误。"""


@dataclass
class ImageRecord:
    """一张已登记的图片。``data`` 始终是原始字节。"""

    id: str
    number: int
    sha256: str
    width: int | None
    height: int | None
    format: str
    data: bytes
    source: str = ""
    generation: int = 1
    active: bool = True

    @property
    def native_resolution(self) -> bool:
        return self.width is not None and self.height is not None

    def identity(self, *, status: str | None = None) -> dict[str, Any]:
        return {
            "status": status or ("active" if self.active else "expired"),
            "id": self.id,
            "number": self.number,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "format": self.format,
            "native_resolution": self.native_resolution,
            "content_addressed": True,
            "generation": self.generation,
            "source": self.source,
        }

    def context_entry(self) -> dict[str, Any]:
        entry = self.identity()
        entry.update(
            {
                "bytes": len(self.data),
                "data_uri": _data_uri(self.data, self.format),
                "scaled": False,
            }
        )
        return entry


def _data_uri(data: bytes, fmt: str | None) -> str:
    mime = {
        "PNG": "image/png",
        "JPEG": "image/jpeg",
        "JPG": "image/jpeg",
        "GIF": "image/gif",
        "WEBP": "image/webp",
        "BMP": "image/bmp",
        "TIFF": "image/tiff",
    }.get((fmt or "").upper(), "application/octet-stream")
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _probe(data: bytes) -> tuple[int | None, int | None, str]:
    """探测原始尺寸与格式；绝不解码为像素数组后再缩放。"""
    if _PILImage is not None:
        try:
            with _PILImage.open(io.BytesIO(data)) as im:
                return im.size[0], im.size[1], (im.format or "bin")
        except Exception as exc:  # 损坏或非图片
            raise ImageQAError(f"无法识别的图片数据: {exc}") from exc
    raise ImageQAError(
        "当前环境未安装 Pillow，无法从字节探测图片尺寸；"
        "请改用带 width/height/format 的映射来源"
    )


def _decode_data_uri(text: str) -> bytes | None:
    if not text.startswith("data:"):
        return None
    header, _, payload = text.partition(",")
    if ";base64" not in header:
        return None
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise ImageQAError("data URI 中的 base64 无效")


def _read_source(source: Any) -> tuple[bytes, str, int | None, int | None, str]:
    """把各种来源归一为 (原始字节, 格式, 宽, 高, 来源描述)。

    支持：路径、原始字节、文件对象、data URI、PIL Image、带 width/height 的映射。
    原始字节会被完整保留，不做任何压缩/缩放。
    """
    if isinstance(source, ImageRecord):
        return source.data, source.format, source.width, source.height, source.source

    if isinstance(source, Mapping):
        raw = source.get("data", source.get("bytes"))
        if isinstance(raw, str):
            raw = _decode_data_uri(raw) or base64.b64decode(raw)
        if isinstance(raw, bytearray):
            raw = bytes(raw)
        if not isinstance(raw, (bytes, bytearray)):
            raise ImageQAError("映射来源缺少 data/bytes 字段")
        raw = bytes(raw)
        w = source.get("width")
        h = source.get("height")
        fmt = source.get("format")
        label = str(source.get("source") or source.get("name") or "mapping")
        if w is None or h is None:
            w, h, probed = _probe(raw)
            fmt = fmt or probed
        return raw, str(fmt or "bin"), w, h, label

    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        w, h, fmt = _probe(raw)
        return raw, fmt, w, h, "bytes"

    if hasattr(source, "read") and not isinstance(source, (str, bytes, Path)):
        raw = source.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        w, h, fmt = _probe(raw)
        return raw, fmt, w, h, getattr(source, "name", "stream")

    if isinstance(source, (str, os.PathLike)):
        text = os.fspath(source)
        uri = _decode_data_uri(text)
        if uri is not None:
            w, h, fmt = _probe(uri)
            return uri, fmt, w, h, "data-uri"
        path = Path(text)
        if path.is_file():
            raw = path.read_bytes()
            w, h, fmt = _probe(raw)
            return raw, fmt, w, h, str(path)
        raise ImageQAError(f"图片路径不存在: {text}")

    # 已打开的 Pillow 图像：导出为无损 PNG，尺寸保持原样。
    if _PILImage is not None and isinstance(source, _PILImage.Image):
        buf = io.BytesIO()
        fmt = "PNG"
        source.save(buf, format=fmt, optimize=False)
        raw = buf.getvalue()
        return raw, fmt, source.size[0], source.size[1], "pil-image"

    raise ImageQAError(f"不支持的图片来源: {type(source).__name__}")


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------


@dataclass
class _Event:
    seq: int
    type: str
    payload: dict[str, Any]

    def redacted(self) -> dict[str, Any]:
        payload = {
            k: v for k, v in self.payload.items() if k not in {"data_b64", "data"}
        }
        return {"seq": self.seq, "type": self.type, **payload}


@dataclass
class Answer:
    """一条已绑定到具体图片的回答。"""

    trace_id: str
    question: str
    refs: list[str]
    segments: list[dict[str, Any]]
    expired: list[dict[str, Any]]
    text: str
    status: str

    def as_dict(self, session: "ImageQASession | None" = None) -> dict[str, Any]:
        trace = []
        for seg in self.segments:
            rec = session.get(seg["id"]) if session else None
            trace.append(
                {
                    **seg,
                    "known": rec is not None,
                    "currently_active": bool(rec and rec.active),
                    "sha_matches_original": bool(rec and rec.sha256 == seg["sha256"]),
                }
            )
        return {
            "trace_id": self.trace_id,
            "question": self.question,
            "refs": list(self.refs),
            "segments": trace,
            "expired_refs": [dict(x) for x in self.expired],
            "text": self.text,
            "status": self.status,
        }


class ImageQASession:
    """按图片标识管理的多图会话。"""

    def __init__(self, session_id: str = "session-1") -> None:
        self.session_id = session_id
        self._images: dict[str, ImageRecord] = {}
        self._by_number: dict[int, str] = {}
        self._active_numbers: dict[int, str] = {}
        self._retired_numbers: dict[int, str] = {}
        self._next_number = 1
        self._events: list[_Event] = []
        self._answers: list[Answer] = []
        self._seq = 0
        self._answer_seq = 0
        self._context_ids: list[str] = []

    # -- 内部 -------------------------------------------------------------

    def _emit(self, type_: str, **payload: Any) -> None:
        # 保留事件时刻的快照：payload 中的可变容器必须复制，
        # 否则之后对会话列表的追加会篡改历史事件（回放不再确定）。
        self._seq += 1
        snapshot = {
            key: (list(value) if isinstance(value, list) else dict(value) if isinstance(value, dict) else value)
            for key, value in payload.items()
        }
        self._events.append(_Event(self._seq, type_, snapshot))

    def _find_free_id(self, base: str) -> tuple[str, int]:
        if base not in self._images:
            return base, 1
        gen = 1
        while True:
            gen += 1
            candidate = f"{base}-g{gen}"
            if candidate not in self._images:
                return candidate, gen

    def _assign_number(self) -> int:
        number = self._next_number
        self._next_number += 1
        return number

    # -- 图片载入/解析 -----------------------------------------------------

    def add_image(self, source: Any, *, name: str | None = None) -> ImageRecord:
        """载入一张图片；相同内容的活动图片会被复用而非重复登记。"""
        raw, fmt, width, height, label = _read_source(source)
        digest = _sha256(raw)
        base_id = f"img_{digest[:12]}"

        existing = self._images.get(base_id)
        if existing is not None and existing.active:
            # 内容完全相同：沿用原 id 与原编号，维护“编号按会话唯一”。
            self._emit(
                "image_reused",
                id=existing.id,
                number=existing.number,
                sha256=digest,
            )
            self._context_ids.append(existing.id)
            return existing

        image_id, generation = self._find_free_id(base_id)
        number = self._assign_number()
        record = ImageRecord(
            id=image_id,
            number=number,
            sha256=digest,
            width=width,
            height=height,
            format=fmt,
            data=raw,
            source=name or label,
            generation=generation,
        )
        self._images[image_id] = record
        self._by_number[number] = image_id
        self._active_numbers[number] = image_id
        self._context_ids.append(image_id)
        self._emit(
            "image_added",
            id=image_id,
            number=number,
            sha256=digest,
            width=width,
            height=height,
            format=fmt,
            source=record.source,
            data_b64=base64.b64encode(raw).decode("ascii"),
        )
        return record

    def get(self, image_id: str) -> ImageRecord | None:
        return self._images.get(image_id)

    def resolve(self, ref: Any) -> ImageRecord | None:
        """按标识解析引用。

        接受：ImageRecord、图片 id、``#编号`` / 数字编号、含 id/number 的映射。
        编号是会话内唯一且稳定的，因此用编号不会因插入顺序变化而错位。
        已删除的图片仍可解析（状态为 expired），但绝不回退到其它图片。
        """
        if isinstance(ref, ImageRecord):
            rec = self._images.get(ref.id)
            return rec if rec is not None else ref
        if isinstance(ref, Mapping):
            if "id" in ref and ref["id"] is not None:
                return self.get(str(ref["id"]))
            ref = ref.get("number")
        if isinstance(ref, str):
            text = ref.strip()
            if text.startswith("#"):
                text = text[1:]
            if text in self._images:
                return self._images[text]
            if text.isdigit():
                image_id = self._by_number.get(int(text))
                return self._images.get(image_id) if image_id else None
            return None
        if isinstance(ref, int) and not isinstance(ref, bool):
            image_id = self._by_number.get(ref)
            return self._images.get(image_id) if image_id else None
        return None

    def resolve_identity(self, ref: Any) -> dict[str, Any]:
        rec = self.resolve(ref)
        if rec is None:
            return {
                "status": "not_found",
                "ref": _safe_ref(ref),
                "id": None,
                "number": None,
                "resolved_by": "image_id",
            }
        return rec.identity()

    # -- 删除与失效 --------------------------------------------------------

    def delete(self, ref: Any) -> dict[str, Any]:
        rec = self.resolve(ref)
        if rec is None:
            return {
                "status": "not_found",
                "ref": _safe_ref(ref),
                "deleted": False,
            }
        if not rec.active:
            return {
                "status": "expired",
                "id": rec.id,
                "number": rec.number,
                "deleted": True,
                "was_already_deleted": True,
                "stale_refs": self._stale_refs(rec.id),
            }
        rec.active = False
        self._active_numbers.pop(rec.number, None)
        self._retired_numbers[rec.number] = rec.id
        self._emit("image_deleted", id=rec.id, number=rec.number, sha256=rec.sha256)
        return {
            "status": "expired",
            "id": rec.id,
            "number": rec.number,
            "deleted": True,
            "was_already_deleted": False,
            "stale_refs": self._stale_refs(rec.id),
            "retired_number": rec.number,
        }

    def _stale_refs(self, image_id: str) -> list[dict[str, Any]]:
        stale = []
        for answer in self._answers:
            if image_id in answer.refs:
                stale.append({"trace_id": answer.trace_id, "question": answer.question})
        return stale

    # -- 上下文 ------------------------------------------------------------

    def active_images(self) -> list[ImageRecord]:
        return [rec for rec in self._images.values() if rec.active]

    def deleted_images(self) -> list[ImageRecord]:
        return [rec for rec in self._images.values() if not rec.active]

    def build_context(self, refs: Iterable[Any] | None = None) -> dict[str, Any]:
        """构建上下文字面量：默认包含全部活动图片，多图并存。"""
        if refs is not None and not isinstance(refs, (list, tuple, set, frozenset)):
            refs = [refs]
        if refs is None:
            records = self.active_images()
            unresolved: list[dict[str, Any]] = []
            missing: list[Any] = []
        else:
            records = []
            unresolved = []
            missing = []
            for ref in refs:
                rec = self.resolve(ref)
                if rec is None:
                    missing.append(_safe_ref(ref))
                elif not rec.active:
                    unresolved.append(rec.identity())
                else:
                    records.append(rec)

        entries = [rec.context_entry() for rec in records]
        self._context_ids = [rec.id for rec in records]
        self._emit(
            "context_built",
            ids=self._context_ids,
            count=len(entries),
            unresolved=len(unresolved),
            missing=len(missing),
            supersedes_previous=False,
        )
        return {
            "session_id": self.session_id,
            "status": "ok" if not missing and not unresolved else "partial",
            "count": len(entries),
            "images": entries,
            "refs": [rec.id for rec in records],
            "unresolved_refs": unresolved,
            "missing_refs": missing,
            "coexists": True,
            "supersedes_previous": False,
            "scaled": False,
            "delivery": "native-resolution",
        }

    def render(self, refs: Iterable[Any] | None = None) -> dict[str, Any]:
        context = self.build_context(refs)
        parts = []
        for entry in context["images"]:
            rec = self.get(entry["id"])
            assert rec is not None
            parts.append(
                {
                    "type": "image",
                    "id": rec.id,
                    "number": rec.number,
                    "width": rec.width,
                    "height": rec.height,
                    "format": rec.format,
                    "bytes": len(rec.data),
                    "sha256": rec.sha256,
                    "scaled": False,
                    "delivery": "native-resolution",
                    "data_uri": entry["data_uri"],
                }
            )
        self._emit("context_rendered", ids=[p["id"] for p in parts], scaled=False)
        return {
            "session_id": self.session_id,
            "parts": parts,
            "unresolved_refs": context["unresolved_refs"],
            "missing_refs": context["missing_refs"],
        }

    # -- 回答与追溯 --------------------------------------------------------

    def ask(
        self,
        question: str,
        refs: Iterable[Any] | None = None,
        answers: Mapping[Any, str] | None = None,
        answer: str | None = None,
    ) -> Answer:
        """记录一条回答，并把每个文本片段绑定到具体图片 id。

        ``answers`` 以图片 id / 编号为键；``answer`` 仅在恰好一张活动图片时
        才允许使用，避免把某张图的内容错记到另一张图。
        """
        if refs is not None and not isinstance(refs, (list, tuple, set, frozenset)):
            refs = [refs]
        if refs is None:
            refs = [rec.id for rec in self.active_images()]
        active: list[ImageRecord] = []
        expired: list[dict[str, Any]] = []
        missing: list[Any] = []
        for ref in refs:
            rec = self.resolve(ref)
            if rec is None:
                missing.append(_safe_ref(ref))
            elif not rec.active:
                expired.append(
                    {
                        "ref": _safe_ref(ref),
                        "id": rec.id,
                        "number": rec.number,
                        "status": "expired",
                    }
                )
            else:
                active.append(rec)

        if missing:
            raise ImageQAError(f"引用无效：{missing}")
        if answer is not None and answers is not None:
            raise ImageQAError("answer 与 answers 不能同时给出")
        if answer is not None and len(active) != 1:
            raise ImageQAError(
                "单文本回答只能绑定一张活动图片；多图请用 answers={ref: text}"
            )

        segments: list[dict[str, Any]] = []
        for rec in active:
            text = None
            if answers is not None:
                for key in (rec.id, rec.number, f"#{rec.number}"):
                    if key in answers:
                        text = answers[key]
                        break
            elif answer is not None:
                text = answer
            if text is None:
                continue
            segments.append(
                {
                    "id": rec.id,
                    "number": rec.number,
                    "sha256": rec.sha256,
                    "width": rec.width,
                    "height": rec.height,
                    "text": text,
                }
            )

        text_parts = [f"[#{seg['number']}] {seg['text']}" for seg in segments]
        for item in expired:
            text_parts.append(
                f"[#{item['number']}] 图片已删除，引用失效，无法引用其内容。"
            )
        status = "ok"
        if expired:
            status = "expired_refs"
        if missing:
            status = "invalid_refs"
        if not segments and not expired:
            status = "no_content"
        self._answer_seq += 1
        trace_id = f"ans-{self._answer_seq:03d}"
        ans = Answer(
            trace_id=trace_id,
            question=question,
            refs=[rec.id for rec in active] + [item["id"] for item in expired],
            segments=segments,
            expired=expired,
            text=" ".join(text_parts),
            status=status,
        )
        self._answers.append(ans)
        self._emit(
            "answer_recorded",
            trace_id=trace_id,
            question=question,
            refs=list(ans.refs),
            status=status,
            segment_ids=[seg["id"] for seg in segments],
            expired_ids=[item["id"] for item in expired],
        )
        return ans

    def answers(self) -> list[Answer]:
        return list(self._answers)

    def trace(self, answer: Any) -> dict[str, Any]:
        if answer is None and self._answers:
            answer = self._answers[-1]
        if isinstance(answer, str):
            for candidate in self._answers:
                if candidate.trace_id == answer:
                    answer = candidate
        if isinstance(answer, Answer):
            payload = answer.as_dict(self)
        elif isinstance(answer, Mapping) and "trace_id" in answer:
            payload = dict(answer)
            if "segments" in payload:
                fixed = []
                for seg in payload["segments"]:
                    rec = self.get(seg.get("id", ""))
                    fixed.append(
                        {
                            **seg,
                            "known": rec is not None,
                            "currently_active": bool(rec and rec.active),
                            "sha_matches_original": bool(
                                rec and rec.sha256 == seg.get("sha256")
                            ),
                        }
                    )
                payload["segments"] = fixed
        else:
            raise ImageQAError("不是可追溯的回答")
        return {
            "status": "traceable",
            "session_id": self.session_id,
            "answer": payload,
            "resolution_key": "image_id",
            "numbers_stable": True,
            "valid": all(
                seg.get("currently_active", False) and seg.get("sha_matches_original", True)
                for seg in payload.get("segments", [])
            ),
        }

    def invalidations(self) -> list[dict[str, Any]]:
        result = []
        for answer in self._answers:
            expired_segments = [
                seg for seg in answer.segments if not self.get(seg["id"]).active
            ]
            if expired_segments:
                result.append(
                    {
                        "trace_id": answer.trace_id,
                        "invalidated_ids": [seg["id"] for seg in expired_segments],
                        "status": "invalidated",
                    }
                )
        return result

    # -- 审计/回放 ---------------------------------------------------------

    def events(self, *, include_data: bool = False) -> list[dict[str, Any]]:
        if include_data:
            return [{"seq": e.seq, "type": e.type, **e.payload} for e in self._events]
        return [e.redacted() for e in self._events]

    def metrics(self) -> dict[str, Any]:
        active = self.active_images()
        deleted = self.deleted_images()
        return {
            "session_id": self.session_id,
            "images_total": len(self._images),
            "images_active": len(active),
            "images_deleted": len(deleted),
            "numbers_issued": self._next_number - 1,
            "numbers_retired": len(self._retired_numbers),
            "numbers_unique": len(self._by_number) == self._next_number - 1,
            "answers": len(self._answers),
            "context_entries": len(self._context_ids),
            "total_bytes": sum(len(rec.data) for rec in self._images.values()),
            "native_resolution_images": sum(
                1 for rec in self._images.values() if rec.native_resolution
            ),
            "events": len(self._events),
            "invalidated_answers": len(self.invalidations()),
        }

    def fingerprint(self) -> str:
        canonical = {
            "session_id": self.session_id,
            "images": sorted(
                (
                    {
                        "id": rec.id,
                        "number": rec.number,
                        "sha256": rec.sha256,
                        "width": rec.width,
                        "height": rec.height,
                        "format": rec.format,
                        "generation": rec.generation,
                        "active": rec.active,
                    }
                    for rec in self._images.values()
                ),
                key=lambda item: item["number"],
            ),
            "numbers": sorted(self._by_number.items()),
            "next_number": self._next_number,
                "events": [
                {
                    "ordinal": index,
                    "type": e.type,
                    "id": e.payload.get("id"),
                    "number": e.payload.get("number"),
                    "trace_id": e.payload.get("trace_id"),
                    "ids": sorted(e.payload.get("ids", []))
                    if isinstance(e.payload.get("ids"), list)
                    else e.payload.get("ids"),
                }
                for index, e in enumerate(self._events, 1)
            ],
        }
        blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def validate(self) -> dict[str, Any]:
        problems: list[str] = []
        numbers = [rec.number for rec in self._images.values()]
        if len(numbers) != len(set(numbers)):
            problems.append("存在重复编号")
        if set(self._by_number.values()) != set(self._images):
            problems.append("编号索引与图片索引不一致")
        if self._next_number - 1 != len(self._by_number):
            problems.append("编号分配计数不一致（可能重复或复用）")
        for number in self._active_numbers:
            if number in self._retired_numbers:
                problems.append(f"编号 {number} 同时处于活动与退役状态")
        for rec in self._images.values():
            if not rec.native_resolution:
                problems.append(f"{rec.id} 缺少原始尺寸")
            if _sha256(rec.data) != rec.sha256:
                problems.append(f"{rec.id} 原始字节被改写，校验和不匹配")
            if rec.active and rec.number not in self._active_numbers:
                problems.append(f"{rec.id} 活动状态与编号索引不一致")
            if not rec.active and rec.number in self._active_numbers:
                problems.append(f"{rec.id} 已删除但编号仍活跃")
        for answer in self._answers:
            for seg in answer.segments:
                rec = self.get(seg["id"])
                if rec is None or rec.sha256 != seg["sha256"]:
                    problems.append(f"回答 {answer.trace_id} 片段引用无法追溯")
        return {
            "ok": not problems,
            "problems": problems,
            "session_id": self.session_id,
            "checks": [
                "编号唯一",
                "删除后编号退役",
                "原分辨率可用",
                "原始字节校验和匹配",
                "回答片段可追溯",
            ],
        }

    def replay(self, events: Iterable[Mapping[str, Any]] | None = None) -> dict[str, Any]:
        """从审计事件回放重建会话，用于确定性校验。"""
        events = list(events) if events is not None else self.events(include_data=True)
        rebuilt = ImageQASession(session_id=self.session_id)
        for event in events:
            type_ = event.get("type")
            if type_ == "image_added" or type_ == "image_reused":
                payload = dict(event)
                data_b64 = payload.get("data_b64")
                if data_b64 is None:
                    # 审计事件被脱敏，无法重建字节；复用当前会话记录。
                    rec = self.get(payload.get("id", ""))
                    if rec is None:
                        continue
                    rebuilt.add_image(rec)
                else:
                    rebuilt.add_image(base64.b64decode(data_b64))
            elif type_ == "image_deleted":
                rec = rebuilt.resolve(dict(event))
                if rec is not None:
                    rebuilt.delete(rec.id)
            elif type_ == "context_built":
                ids = list(event.get("ids") or [])
                rebuilt._context_ids = ids
                rebuilt._emit("context_built", ids=ids, count=len(ids))
            elif type_ == "context_rendered":
                ids = list(event.get("ids") or [])
                rebuilt._emit(
                    "context_rendered", ids=ids, scaled=event.get("scaled", False)
                )
            elif type_ == "answer_recorded":
                trace_id = event.get("trace_id")
                if trace_id is None:
                    continue
                payload = dict(event)
                seg_ids = list(payload.pop("segment_ids", []) or [])
                exp_ids = list(payload.pop("expired_ids", []) or [])
                segments = []
                for seg_id in seg_ids:
                    rec = rebuilt.get(seg_id)
                    if rec is None:
                        continue
                    segments.append(
                        {
                            "id": rec.id,
                            "number": rec.number,
                            "sha256": rec.sha256,
                            "width": rec.width,
                            "height": rec.height,
                            "text": "",
                        }
                    )
                expired = []
                for exp_id in exp_ids:
                    rec = rebuilt.get(exp_id)
                    if rec is None:
                        continue
                    expired.append(
                        {
                            "ref": rec.id,
                            "id": rec.id,
                            "number": rec.number,
                            "status": "expired",
                        }
                    )
                rebuilt._answers.append(
                    Answer(
                        trace_id=trace_id,
                        question=str(payload.get("question", "")),
                        refs=list(payload.get("refs") or []),
                        segments=segments,
                        expired=expired,
                        text="",
                        status=str(payload.get("status", "ok")),
                    )
                )
                rebuilt._emit(
                    "answer_recorded",
                    trace_id=trace_id,
                    question=payload.get("question", ""),
                    refs=list(payload.get("refs") or []),
                    status=payload.get("status", "ok"),
                    segment_ids=seg_ids,
                    expired_ids=exp_ids,
                )
        return {
            "status": "ok",
            "session_id": rebuilt.session_id,
            "fingerprint": rebuilt.fingerprint(),
            "matches_source": rebuilt.fingerprint() == self.fingerprint(),
            "images": [rec.identity() for rec in rebuilt._images.values()],
            "events": rebuilt.events(),
        }


def _safe_ref(ref: Any) -> Any:
    if isinstance(ref, ImageRecord):
        return {"id": ref.id, "number": ref.number}
    return ref


# ---------------------------------------------------------------------------
# 模块级入口
# ---------------------------------------------------------------------------

_DEFAULT_SESSION: ImageQASession | None = None


def get_default_session() -> ImageQASession:
    global _DEFAULT_SESSION
    if _DEFAULT_SESSION is None:
        _DEFAULT_SESSION = ImageQASession()
    return _DEFAULT_SESSION


def reset_default_session() -> ImageQASession:
    global _DEFAULT_SESSION
    _DEFAULT_SESSION = ImageQASession()
    return _DEFAULT_SESSION


def new_session(session_id: str = "session-1") -> ImageQASession:
    return ImageQASession(session_id)


def _split(arg: Any, kwargs: Mapping[str, Any]) -> tuple[ImageQASession, Any]:
    """解析 (session, ref)。第一个位置参数可以是会话，否则当作 ref。"""
    session = kwargs.get("session")
    if isinstance(arg, ImageQASession):
        session = arg
        ref = kwargs.get("ref")
    else:
        ref = kwargs.get("ref", arg)
        if session is None:
            session = get_default_session()
    return session, ref


def iqa_image_identity(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """按图片标识（而非位置）解析引用。"""
    session, ref = _split(arg, kwargs)
    if ref is None:
        ref = kwargs.get("id", kwargs.get("number"))
    if ref is None:
        return {
            "status": "unbound",
            "id": None,
            "number": None,
            "resolution_key": "image_id",
            "note": "未提供图片引用；引用不会按位置猜测。",
        }
    return {
        **session.resolve_identity(ref),
        "resolution_key": "image_id",
        "numbers_stable": True,
    }


def iqa_multi_context(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """返回多图并存的上下文；新上传只追加，不覆盖旧图。"""
    session, refs = _split(arg, kwargs)
    if refs is None:
        refs = kwargs.get("refs")
    context = session.build_context(refs)
    context["supersedes_previous"] = False
    context["note"] = "上下文始终包含全部活动图片，后上传的图片不会覆盖先前图片。"
    return context


def iqa_native_resolution(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """以原始分辨率交付图片，绝不使用缩略图。"""
    session, ref = _split(arg, kwargs)
    if ref is None:
        active = session.active_images()
        rec = active[0] if active else None
    else:
        rec = session.resolve(ref)
    if rec is None:
        return {
            "status": "missing",
            "ref": _safe_ref(ref),
            "scaled": False,
            "delivery": "native-resolution",
        }
    return {
        "status": "active" if rec.active else "expired",
        "id": rec.id,
        "number": rec.number,
        "sha256": rec.sha256,
        "width": rec.width,
        "height": rec.height,
        "format": rec.format,
        "bytes": len(rec.data),
        "scaled": False,
        "delivery": "native-resolution",
        "data_uri": _data_uri(rec.data, rec.format),
    }


def iqa_delete_expire(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """删除图片；指向它的全部旧引用随即失效，不再返回其中内容。"""
    session, ref = _split(arg, kwargs)
    if ref is not None and kwargs.get("delete", True):
        result = session.delete(ref)
        result["policy"] = "references_expire"
        return result
    active = [rec.identity() for rec in session.active_images()]
    deleted = [rec.identity() for rec in session.deleted_images()]
    return {
        "status": "ok",
        "active": active,
        "expired": deleted,
        "invalidated_answers": session.invalidations(),
        "policy": "references_expire",
    }


def iqa_unique_number(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """返回会话内唯一编号映射；编号不重复、不复用。"""
    session, extra = _split(arg, kwargs)
    source = kwargs.get("add", kwargs.get("source"))
    if source is None and isinstance(extra, (bytes, bytearray, os.PathLike, Mapping)):
        if not isinstance(extra, int):
            source = extra
    if source is not None:
        session.add_image(source)
    numbers = {str(rec.number): rec.id for rec in session._images.values()}
    return {
        "status": "ok",
        "session_id": session.session_id,
        "numbers": numbers,
        "active_numbers": {
            str(n): i for n, i in session._active_numbers.items()
        },
        "retired_numbers": {
            str(n): i for n, i in session._retired_numbers.items()
        },
        "next_number": session._next_number,
        "unique": len(numbers) == session._next_number - 1,
        "reused": False,
        "note": "编号在会话内唯一且稳定；删除后编号退役，不会被新图片复用。",
    }


def iqa_traceable(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """返回回答的引用来源；可校验每个片段仍指向原始图片。"""
    session, ref = _split(arg, kwargs)
    if isinstance(arg, (Answer, Mapping)):
        # 传入回答本身（而非会话）
        session = kwargs.get("session") or session
        answer = kwargs.get("answer", arg)
    else:
        answer = kwargs.get("answer", kwargs.get("trace_id", ref))
    if answer is None:
        return {
            "status": "no_answers",
            "session_id": session.session_id,
            "answers": [],
        }
    try:
        return session.trace(answer)
    except ImageQAError:
        return {
            "status": "not_traceable",
            "session_id": session.session_id,
            "note": "该回答没有绑定图片标识。",
        }


def load_imageqa(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """载入一张或多张图片到会话，返回其稳定标识（不覆盖已有图片）。"""
    session = kwargs.get("session")
    if isinstance(arg, ImageQASession) and session is None:
        session = arg
        arg = None
    if session is None:
        session = get_default_session()
    sources = kwargs.get("sources")
    source = kwargs.get("source", arg)
    if sources is None:
        sources = source if isinstance(source, (list, tuple)) else [source]
        single = not isinstance(source, (list, tuple))
    else:
        single = False
    loaded = []
    errors = []
    for item in sources:
        if item is None:
            continue
        try:
            rec = session.add_image(item, name=kwargs.get("name"))
        except ImageQAError as exc:
            errors.append({"source": _safe_ref(item), "error": str(exc)})
            continue
        loaded.append(rec.identity())
    if not loaded and errors:
        return {
            "status": "unsupported_source",
            "loaded": [],
            "errors": errors,
            "note": "未载入任何图片；引用不会被伪造。",
        }
    if single and loaded:
        return {**loaded[0], "status": "loaded", "loaded": loaded, "errors": errors}
    return {"status": "loaded", "count": len(loaded), "loaded": loaded, "errors": errors}


def build_imageqa(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """构建上下文（默认包含全部活动图片）。"""
    session = kwargs.get("session")
    refs = kwargs.get("refs")
    sources = kwargs.get("sources", kwargs.get("source"))
    if isinstance(arg, ImageQASession):
        session = arg
        arg = None
    elif isinstance(arg, (list, tuple)) and arg and isinstance(arg[0], (bytes, bytearray, str, os.PathLike, Mapping)):
        sources = arg
    if session is None:
        session = get_default_session()
    if sources:
        if not isinstance(sources, (list, tuple)):
            sources = [sources]
        for source in sources:
            session.add_image(source)
    return session.build_context(refs)


def render_imageqa(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """渲染带原分辨率图片的请求负载。"""
    session = kwargs.get("session")
    refs = kwargs.get("refs")
    if isinstance(arg, ImageQASession):
        session = arg
    if session is None:
        session = get_default_session()
    return session.render(refs)


def validate_imageqa(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """校验会话不变量：标识唯一、编号唯一、删除失效、字节完整可追溯。"""
    session = kwargs.get("session")
    if isinstance(arg, ImageQASession):
        session = arg
    if session is None:
        session = get_default_session()
    return session.validate()


def metrics_imageqa(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """会话计数指标。"""
    session = kwargs.get("session")
    if isinstance(arg, ImageQASession):
        session = arg
    if session is None:
        session = get_default_session()
    return session.metrics()


def audit_imageqa(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """审计事件；默认脱敏图片字节，只保留可追溯元数据。"""
    session = kwargs.get("session")
    if isinstance(arg, ImageQASession):
        session = arg
    if session is None:
        session = get_default_session()
    return {
        "status": "ok",
        "session_id": session.session_id,
        "events": session.events(include_data=kwargs.get("include_data", False)),
        "fingerprint": session.fingerprint(),
    }


def fallback_imageqa(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """引用失效时的兜底响应：明确告知删除/找不到，绝不返回残留内容。"""
    session, ref = _split(arg, kwargs)
    rec = session.resolve(ref) if ref is not None else None
    if rec is None:
        return {
            "status": "not_found",
            "ref": _safe_ref(ref),
            "replacement": None,
            "content": None,
            "message": "未找到该图片引用，不生成任何图片相关回答。",
        }
    if not rec.active:
        alternatives = [
            other.identity()
            for other in session.active_images()
            if other.sha256 == rec.sha256
        ]
        return {
            "status": "expired",
            "ref": {"id": rec.id, "number": rec.number},
            "replacement": alternatives[0] if alternatives else None,
            "content": None,
            "invalidated_answers": session._stale_refs(rec.id),
            "message": (
                f"图片 #{rec.number} 已删除，引用已失效；"
                "不会回退引用，也不会返回该图残留的识别结果。"
            ),
        }
    return {
        "status": "active",
        "ref": {"id": rec.id, "number": rec.number},
        "replacement": None,
        "identity": rec.identity(),
        "message": "引用有效。",
    }


def determinism_imageqa(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """给出会话的确定性指纹，并说明重放是否一致。"""
    session = kwargs.get("session")
    if isinstance(arg, ImageQASession):
        session = arg
    if session is None:
        session = get_default_session()
    fingerprint = session.fingerprint()
    replay = kwargs.get("replay")
    if replay is None:
        replay_result = session.replay()
    else:
        replay_result = session.replay(replay)
    return {
        "status": "ok",
        "session_id": session.session_id,
        "fingerprint": fingerprint,
        "replay_fingerprint": replay_result["fingerprint"],
        "deterministic": replay_result["fingerprint"] == fingerprint,
        "rules": [
            "图片 id 由内容哈希派生",
            "编号按载入顺序单调分配",
            "删除后编号退役不复用",
            "事件使用逻辑序号而非墙钟时间",
        ],
    }


def replay_imageqa(arg: Any = None, **kwargs: Any) -> dict[str, Any]:
    """从审计事件回放会话状态。"""
    session = kwargs.get("session")
    events = kwargs.get("events")
    if isinstance(arg, ImageQASession):
        session = arg
    elif isinstance(arg, (list, tuple)):
        events = arg
    if session is None:
        session = get_default_session()
    result = session.replay(events)
    result["deterministic"] = result["matches_source"]
    return result
