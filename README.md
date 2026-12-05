# pairwise-image-qa-context

## 领域

应用开发

## 主题

图片问答与多轮引用

## 说明

引用按图片标识、上下文按多图并存、传图按原分辨率。

## 目录

- `ai/__init__.py`
- `ai/imageqa.py`：会话引擎与 15 个模块入口（引用、上下文、渲染、删除、编号、追溯、校验、回放）
- `tests/test_imageqa.py`：15 个契约用例
- `tests/test_imageqa_behaviors.py`：六个故障场景的回归用例（需要 Pillow）
- `conftest.py`：把仓库根目录加入 `sys.path`

## 设计

- 图片以内容哈希获得稳定 `id`（`img_<sha256 前 12 位>`），引用一律按 `id` 解析；
  `#编号` 只作为会话内唯一编号的快捷方式，不按下标取图。
- 上下文默认包含全部活动图片，后上传只追加、不覆盖先前图片。
- 字节原样保存并按原分辨率交付（data URI），不生成缩略图。
- 删除只把引用标记为失效：旧回答与新追问都返回 `expired`，不回退到其它图片、
  也不返回残留答案。
- 编号会话内单调分配、不重复、不复用；删除后编号退役；重复上传相同内容沿用原编号。
- 每条回答带 `trace_id` 与逐图片段（id/编号/sha256），`iqa_traceable` 可审计来源，
  `validate_imageqa` 校验引用完整，`replay_imageqa` 从审计事件确定性重建。

## 运行

```bash
python -m pytest -q
```

需要 Pillow 才能从图片字节探测原始尺寸；无 Pillow 时仍接受带
`width`/`height`/`format` 的映射来源。

