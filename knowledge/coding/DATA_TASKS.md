# 5 道数据与评测题：纯标准库实现与自测

> **运行状态**：本文件的实现与断言只依赖 Python 标准库，已在 Python 3.9.5 实际运行通过（40 个 unittest 用例，0 失败）；完整命令与输出见 [reference/TEST_OUTPUT.txt](reference/TEST_OUTPUT.txt)。完整代码见 [reference/data_tasks.py](reference/data_tasks.py)，完整断言见 [reference/test_data_tasks.py](reference/test_data_tasks.py)。

数据题不该被当作“比模型题低一档”的题：它们同样在考接口契约、边界、口径和是否能自测。这 5 道题覆盖常见的数据清洗、采样、分位数、变长 batch 和评测指标；每题都给出与实现一致的边界约定，方便在空白文件里默写后逐条验证。

## 0. 读法与约定

- **运行环境**：Python 3.9+，只用标准库。不要安装依赖。
- **运行全部断言**（在 coding 目录下）：
  ```bash
  python reference/test_data_tasks.py -v
  python reference/check_static.py
  ```
- **题面与代码的边界以本文为准**。例如“空输入返回 None 还是报错”“全 ignore 的 loss 是 0 还是 NaN”，没有唯一正确答案，但必须明确声明并测试。
- **所有示例数据为自己构造的虚构数据**：邮箱用 `example.com`，电话用 `555-0100` 号段，指标/延迟数字仅用于演示。
- 通用原则：不修改调用方输入；坏行/坏值按约定计数或拒绝；确定性的输入 + seed 得到确定性的输出；不把“没测过的路径”写进结论。

### 本包采用的公共约定

| 约定 | 含义 |
|---|---|
| 布尔 mask | `True` 表示保留 / 有效 / 允许 |
| `None` | 在 `latency_summary`、`classification_metrics` 的空结果里表示“没有样本可算”，不是 0 |
| 忽略项 | 不进入分子，也不进入分母 |
| 随机性 | 只使用局部 `random.Random(seed)`，不触碰全局随机状态 |
| 输入 | 不修改；输出为普通 dict / list |

---

## D1 · 流式 JSONL 清洗与按请求聚合

**题意**：日志逐行是 JSON 事件，要求流式读取、容错、按 `(request_id, event_id)` 去重、对 `text` 做最小脱敏，并聚合每个请求的端到端延迟与工具失败数。坏行不能中断全批。

**接口与约束**

```text
clean_and_aggregate_jsonl(lines: Iterable[str]) -> dict
# 返回 {"events": [...], "requests": [...], "stats": {...}}
```

- `lines` 是任意字符串可迭代对象（文件句柄可直接传入），逐行消费，不要求一次性读入内存。
- 每行按以下顺序分类，且只归入一类：空行 → `blank_lines`；`json.loads` 失败 → `bad_json`；不是 dict 或字段不合法 → `bad_schema`；`(request_id, event_id)` 已出现 → `duplicate`。
- 必填字段：`request_id`、`event_id`（非空 str），`ts_ms`（有限、非负的 int/float；**bool 不算数值**），`kind`（非空 str）。
- 可选字段：`text`（str 或 None/缺省；其它类型算 schema 错，缺失按空串处理），`tool_ok`（bool 或 None/缺省；其它类型算 schema 错）。
- 去重发生在 schema 校验之后；先到的合法记录生效，后面的重复行只计数。跨不同 `request_id` 的相同 `event_id` 不冲突。
- 聚合：`request_end_ms` / `first_response_ms` 分别取该请求对应 `kind` 的最早 `ts_ms`（输入乱序也成立）。`e2e_ms = first_response_ms - request_end_ms`；若为负，`e2e_ms` 为 None 且 `stats["negative_latency"] += 1`；缺任一端也是 None，但不算负延迟。
- 只有 `kind == "tool"` 计入 `tool_calls`，其中 `tool_ok is False` 计入 `tool_failures`。其它未知 `kind` 仍保留在 `events` 中，但不影响延迟与失败计数。
- `events` 保留合法去重后的最小字段（脱敏 text）；`requests` 按 `request_id` 排序；`stats` 包含 `total_lines`、`blank_lines`、`bad_json`、`bad_schema`、`duplicate`、`negative_latency`。

**思路**

1. 一次逐行扫描：parse → 校验 → 去重 → 脱敏 → 追加事件；所有失败只递增对应计数。
2. 第二次遍历已清洗事件做聚合：用 `dict` 保存每个请求的最早两个时间戳和工具计数；`min` 而不是“第一次看到”。
3. 输出层按 `request_id` 排序；负延迟单独计数，**不要**用 `max(0, diff)` 悄悄改数。
4. 文本脱敏只覆盖演示用的邮箱和 3-3-4 电话格式，并先邮箱后电话；生产环境应替换为更完整的 PII 方案并抽样验收。

**参考实现**（依赖：Python 标准库）

```python
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\d)"
)

def redact_text(text: str) -> str:
    """Redact emails and common 3-3-4 phone numbers in a short string."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    return PHONE_RE.sub("[PHONE]", EMAIL_RE.sub("[EMAIL]", text))

def _is_valid_timestamp(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )

def clean_and_aggregate_jsonl(lines: Iterable[str]) -> dict[str, Any]:
    """Clean request-event JSONL lines and aggregate per-request metrics.

    Required event fields:
      ``request_id``, ``event_id`` (non-empty strings), ``ts_ms`` (finite,
      non-negative int/float; bool is rejected) and ``kind`` (non-empty string).
    Optional fields:
      ``text`` (string; emails/phones are redacted, missing/None becomes ""),
      ``tool_ok`` (bool; any other value makes the row schema-invalid).

    Aggregation:
      * ``request_end_ms`` / ``first_response_ms`` are the earliest ``ts_ms``
        of the matching ``kind`` (input order does not matter).
      * ``e2e_ms = first_response_ms - request_end_ms`` when both exist and the
        difference is non-negative; a negative difference is counted in
        ``stats["negative_latency"]`` and ``e2e_ms`` stays None.
      * ``tool_calls`` counts clean ``kind == "tool"`` events and
        ``tool_failures`` those with ``tool_ok is False``.

    Each line is classified once, in this order: blank, bad JSON, bad schema,
    duplicate. Duplicates use the key ``(request_id, event_id)``; the first
    schema-valid row wins. A bad row never aborts the call. The input is
    consumed line by line, so a file handle can be passed directly.
    """
    stats = {
        "total_lines": 0,
        "blank_lines": 0,
        "bad_json": 0,
        "bad_schema": 0,
        "duplicate": 0,
        "negative_latency": 0,
    }
    seen: set[tuple[str, str]] = set()
    clean_events: list[dict[str, Any]] = []

    for line in lines:
        stats["total_lines"] += 1
        if not isinstance(line, str):
            stats["bad_json"] += 1
            continue
        if not line.strip():
            stats["blank_lines"] += 1
            continue
        try:
            event = json.loads(line)
        except (TypeError, ValueError):
            stats["bad_json"] += 1
            continue
        if not isinstance(event, dict):
            stats["bad_schema"] += 1
            continue

        request_id = event.get("request_id")
        event_id = event.get("event_id")
        ts_ms = event.get("ts_ms")
        kind = event.get("kind")
        text = event.get("text", "")
        tool_ok = event.get("tool_ok")
        if (
            not isinstance(request_id, str)
            or not request_id
            or not isinstance(event_id, str)
            or not event_id
            or not _is_valid_timestamp(ts_ms)
            or not isinstance(kind, str)
            or not kind
            or (text is not None and not isinstance(text, str))
            or (tool_ok is not None and not isinstance(tool_ok, bool))
        ):
            stats["bad_schema"] += 1
            continue

        identity = (request_id, event_id)
        if identity in seen:
            stats["duplicate"] += 1
            continue
        seen.add(identity)

        clean_events.append(
            {
                "request_id": request_id,
                "event_id": event_id,
                "ts_ms": float(ts_ms),
                "kind": kind,
                "text": redact_text(text or ""),
                "tool_ok": tool_ok,
            }
        )

    per_request: dict[str, dict[str, Any]] = {}
    for event in clean_events:
        request_id = event["request_id"]
        rec = per_request.setdefault(
            request_id,
            {
                "request_end_ms": None,
                "first_response_ms": None,
                "tool_calls": 0,
                "tool_failures": 0,
            },
        )
        kind = event["kind"]
        ts_ms = event["ts_ms"]
        if kind == "request_end":
            current = rec["request_end_ms"]
            rec["request_end_ms"] = ts_ms if current is None else min(current, ts_ms)
        elif kind == "first_response":
            current = rec["first_response_ms"]
            rec["first_response_ms"] = ts_ms if current is None else min(current, ts_ms)
        elif kind == "tool":
            rec["tool_calls"] += 1
            if event["tool_ok"] is False:
                rec["tool_failures"] += 1

    requests: list[dict[str, Any]] = []
    for request_id in sorted(per_request):
        rec = per_request[request_id]
        end_ms = rec["request_end_ms"]
        first_ms = rec["first_response_ms"]
        e2e_ms: Optional[float] = None
        if end_ms is not None and first_ms is not None:
            if first_ms < end_ms:
                stats["negative_latency"] += 1
            else:
                e2e_ms = first_ms - end_ms
        requests.append(
            {
                "request_id": request_id,
                "request_end_ms": end_ms,
                "first_response_ms": first_ms,
                "e2e_ms": e2e_ms,
                "tool_calls": rec["tool_calls"],
                "tool_failures": rec["tool_failures"],
            }
        )

    return {"events": clean_events, "requests": requests, "stats": stats}
```

**最小自测（可直接运行）**

```python
import json
from reference.data_tasks import clean_and_aggregate_jsonl


def ev(**fields):
    row = {"request_id": "r1", "event_id": "e1", "ts_ms": 100, "kind": "request_end"}
    row.update(fields)
    return json.dumps(row)


report = clean_and_aggregate_jsonl(
    [
        ev(text="mail a@example.com or +1 415-555-0100"),
        ev(event_id="e2", ts_ms=180, kind="first_response"),
        ev(event_id="e3", ts_ms=190, kind="tool", tool_ok=False),
        ev(event_id="e3", ts_ms=190, kind="tool", tool_ok=False),
        "not-json",
    ]
)
assert report["stats"]["duplicate"] == 1
assert report["stats"]["bad_json"] == 1
assert report["requests"][0]["e2e_ms"] == 80.0
assert report["requests"][0]["tool_failures"] == 1
assert report["events"][0]["text"] == "mail [EMAIL] or [PHONE]"
print("D1 example passed")
```

完整断言还覆盖：空行与各类 schema 错（bool 时间戳、NaN、缺字段、`text`/`tool_ok` 类型错）、重复键“先到先得”、坏行不占用去重键、乱序取最早时间、0ms 延迟不算负、负延迟计数、缺可选字段、生成器输入、全坏输入。见 `reference/test_data_tasks.py` 的 `JsonlCleanAggregateTests`。

**复杂度**：期望 `O(N)` 时间（`N` 为行数；JSON 解析按行长计），`O(U + R)` 内存（`U` 为去重后事件数，`R` 为请求数）。要严格常数内存必须放弃保存 `events` 或外部排序/落盘。

**常见错**

- 用 `json.load(file)` 或 `readlines()` 一次读完整文件；要求“流式”时要能直接传文件句柄。
- 一条坏行抛出异常，整批任务失败；或把坏行静默丢弃却不计数。
- **先去重后校验**：坏行占用了 `(request_id, event_id)`，把后面真正的合法行当成重复。
- 只用 `event_id` 去重，误删另一个请求里的同号事件。
- 把 `bool` 当整数时间戳；把 `NaN`/`Infinity` 当合法时间（Python 的 `json.loads` 默认会接受 `NaN`）。
- 乱序事件用“第一次出现”的时间；或把负延迟 `max(0, ...)` 洗成 0。
- `json.loads("[]")` 也成功，但结果不是 dict；没检查容器类型。
- 把 `text` 原文或全部原始字段写进输出；或以为两个正则就是完整脱敏方案。
- 有重复事件时把 `tool_calls` 也统计两遍（去重应发生在聚合之前）。

**追问**

- 如果事件会迟到（watermark），何时能确定一个请求已经完整？批量版取 min 是最简单的离线语义；真流式需要窗口、允许迟到和重算策略。
- 重复键冲突时保留哪条？本实现先到先得；生产里通常还要记录冲突率或校验 payload 是否一致。
- 如何做到严格幂等 / 至少一次？需要唯一键、版本号或 checkpoint；不能只靠“看起来重复”。
- 内存能否再降？`seen` 和 `events` 都是随数据增长的状态；只输出聚合时可以去掉 `clean_events`，但仍需 `seen` 或外部去重。
- 为什么先脱敏再聚合？最小化敏感字段进入下游与日志；同时注意脱敏可能破坏数值/格式。
- 复杂度与并行：按 `request_id` hash 分区可以并行；但“最早时间”需要保证同一请求落到同一分区。

---

## D2 · 可复现的分层采样

**题意**：按 `(language, device, failure_type)` 建桶，为每个要评测的 slice 指定配额，从中不放回地抽样；要求可复现、处理重复 id、桶不足时不重复凑数，并报告缺口。

**接口与约束**

```text
stratified_sample(
    rows: Iterable[dict[str, Any]],
    quotas: dict[tuple[str, str, str], int],
    seed: int = 0,
) -> dict
# 返回 {"rows": [...], "buckets": [...], "requested": int, "selected": int, "duplicates_removed": int}
```

- 桶键：`(language, device, failure_type)`；字段缺失或为 None 时分别落到 `"unknown"`、`"unknown"`、`"none"`，其它值转成字符串。
- 每行必须有 `id`；第二次出现的同一 `id` 被跳过并计入 `duplicates_removed`（**先到先得**，跨桶也按全局 id 去重）。
- 只采样 `quotas` 中列出的桶；其它桶无论有多少行都不进入结果。
- `quotas` 的键必须是三个字符串的 tuple，值必须是非负整数（bool 不算）；非法输入抛 `ValueError`。
- 单个桶内用一个局部 `random.Random(seed)` 打乱后取前 `quota` 条；桶不足时取全部，`shortfall = requested - selected`，**不放回、不重复凑数**。
- 遍历桶键按字典序排序后再消耗随机流，因此**同一输入顺序 + 同一 seed** 的结果与 `quotas` 的插入顺序无关；换输入顺序可能不同。
- `buckets` 报告按桶键排序：`key`、`available`、`requested`、`selected`、`shortfall`。

**思路**

1. 先校验配额，避免采样到一半才失败。
2. 单遍建桶并做全局 id 去重。
3. 新建局部 `rng = random.Random(seed)`；按排序后的 quota key 依次 `rng.shuffle(candidates)` 再切片。
4. 记录可用量、实际抽中量与缺口；所有统计与抽样在同一个报告里返回，便于确认“没凑满”。

**参考实现**（依赖：Python 标准库）

```python
def _bucket_key(row: dict[str, Any]) -> tuple[str, str, str]:
    def pick(name: str, default: str) -> str:
        value = row.get(name, default)
        return default if value is None else str(value)

    return (
        pick("language", "unknown"),
        pick("device", "unknown"),
        pick("failure_type", "none"),
    )

def stratified_sample(
    rows: Iterable[dict[str, Any]],
    quotas: dict[tuple[str, str, str], int],
    seed: int = 0,
) -> dict[str, Any]:
    """Sample at most ``quota`` rows from each requested slice.

    Bucket key is ``(language, device, failure_type)``; missing or None fields
    fall back to ``unknown``/``unknown``/``none`` and other values are
    stringified.

    Contract:
      * every row must have an ``id``; later rows with a seen id are skipped
        and counted (first occurrence wins);
      * only buckets listed in ``quotas`` are sampled; other buckets are ignored;
      * each bucket is shuffled with one local ``random.Random(seed)`` and
        sliced; a short bucket returns all its rows, with no replacement and
        no silent padding;
      * the same input order + seed gives the same result, independent of the
        insertion order of ``quotas``;
      * quotas must be non-negative integers (bool is rejected).

    Returns ``rows``, a per-bucket report (``key``, ``available``,
    ``requested``, ``selected``, ``shortfall``), and the totals
    ``requested`` / ``selected`` plus ``duplicates_removed``.
    """
    for key, quota in quotas.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 3
            or not all(isinstance(part, str) for part in key)
        ):
            raise ValueError("quota keys must be 3-tuples of strings")
        if isinstance(quota, bool) or not isinstance(quota, int) or quota < 0:
            raise ValueError("quota must be a non-negative integer")

    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[Any] = set()
    duplicates = 0
    for row in rows:
        if "id" not in row:
            raise ValueError("every row needs an 'id'")
        row_id = row["id"]
        if row_id in seen_ids:
            duplicates += 1
            continue
        seen_ids.add(row_id)
        buckets[_bucket_key(row)].append(row)

    rng = random.Random(seed)
    selected_rows: list[dict[str, Any]] = []
    bucket_reports: list[dict[str, Any]] = []
    requested_total = 0
    for key in sorted(quotas):
        quota = quotas[key]
        candidates = list(buckets.get(key, []))
        rng.shuffle(candidates)
        chosen = candidates[:quota]
        selected_rows.extend(chosen)
        requested_total += quota
        bucket_reports.append(
            {
                "key": key,
                "available": len(candidates),
                "requested": quota,
                "selected": len(chosen),
                "shortfall": quota - len(chosen),
            }
        )

    return {
        "rows": selected_rows,
        "buckets": bucket_reports,
        "requested": requested_total,
        "selected": len(selected_rows),
        "duplicates_removed": duplicates,
    }
```

**最小自测（可直接运行）**

```python
from reference.data_tasks import stratified_sample

rows = [
    {"id": i, "language": "en", "device": "web", "failure_type": "none"}
    for i in range(5)
]
quotas = {("en", "web", "none"): 2}
first = stratified_sample(rows, quotas, seed=7)
second = stratified_sample(rows, quotas, seed=7)
assert first["rows"] == second["rows"] and first["selected"] == 2

short = stratified_sample(rows, {("en", "web", "none"): 9}, seed=7)
assert short["selected"] == 5 and short["buckets"][0]["shortfall"] == 4
print("D2 example passed")
```

完整断言还覆盖：多桶配额与缺失桶、配额顺序无关、不同 seed 会产生不同选择、缺字段/None 默认桶、重复 id（含跨桶）、全局随机状态不被污染、生成器输入、不改输入、非法配额与非法 key。见 `StratifiedSampleTests`。

**复杂度**：建桶与去重 `O(N)`；排序 quota key `O(K log K)`；各桶 shuffle `O(available)`、切片 `O(selected)`。总时间 `O(N + K log K)`，空间 `O(N + selected)`。

**常见错**

- 用全局 `random.shuffle`：不可复现，还会污染调用方的随机状态；用局部 `random.Random(seed)`。
- 按 `quotas` 的插入顺序消耗随机流，导致同一 seed 因字典顺序不同结果不同。
- 桶不足时用 `random.choices`（有放回）或复制行补齐配额，导致重复样本进入评测。
- 先 shuffle 后按 id 去重：重复 id 占用了名额、结果还被随机性影响。
- 去重只在桶内做：同一 id 出现在两个桶时被抽两次。
- 把未知桶当作报错还是缺口没有声明——本实现统一记入 `shortfall`，不抛错。
- 把分层采样后的分布当成线上自然分布；没有记录 weight / 原始分布 / seed / 数据版本。
- 在训练/评测切分时按行随机切，同一会话/用户的相关记录同时出现在两边（泄露）。

**追问**

- 配额怎么定？可以按自然分布抽样来估计指标，也可以过采样稀有失败类来 debug；两者要分开报告，不能把过采样结果当成线上分布。
- 采样后的偏差怎么修正？记录 sample weight，或者另建自然分布评测集；不要只在报告里说“已分层”。
- 为什么固定 seed 还不够可复现？还要固定数据版本、过滤规则、配额、桶定义和代码版本。
- 流式场景如何不放回地均匀抽？蓄水池采样（reservoir sampling）；要精确分层配额需要每桶状态或两遍扫描。
- 桶很稀有时怎么办？合并相近桶、提高配额，或明确报告缺口；不要静默改名。
- 训练/评测怎么切？按 call/用户/时间分组切分，避免同一来源跨集合泄露；分层也应在分组切分之后检查。

---

## D3 · 延迟分位数与 summary

**题意**：手写线性插值分位数和延迟摘要。空输入返回“无值”，坏 telemetry（负数、NaN、Inf）直接拒绝；报告 count、mean、p50、p90、p95、p99。

**接口与约束**

```text
quantile_linear(values: Iterable[float], q: float) -> float | None
latency_summary(values: Iterable[float]) -> dict[str, float | int | None]
```

- `q` 必须在 `[0, 1]`（bool 与字符串不算数值）；空输入返回 `None`；输入不修改。
- 分位数定义：对升序样本 `x[0..n-1]`，位置 `pos = q * (n - 1)`；`lo = floor(pos)`、`hi = ceil(pos)`，两端按 `pos - lo` 线性插值；`pos` 为整数时直接取 `x[pos]`。`[0, 10]` 的 p50 = 5；`[0, 10, 20, 30]` 的 p95 = 28.5。
- `quantile_linear` 只拒绝非有限/非数值，不拒绝负数（它是通用分位数函数）；`latency_summary` 额外拒绝负数，因为负延迟是坏数据。
- `latency_summary` 先物化并排序一次，四个分位数共用同一个已排序列表；空输入返回 `{"count": 0, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None}`。
- 布尔、字符串、NaN、Inf 等非法输入要么 `TypeError` 要么 `ValueError`，不能静默变 0。

**思路**

1. 把值逐个转成有限 float（统一类型校验）；对 latency 额外要求 ≥ 0。
2. 排序；用 `pos = q*(n-1)` 与 `floor/ceil` 两个索引做线性插值；空列表返回 None。
3. summary 对排好序的列表只调内部 helper，避免四个分位数各排一次；同时报告 count 和 mean，避免平均值掩盖长尾。

**参考实现**（依赖：Python 标准库）

```python
def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be int or float")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number

def _quantile_sorted(ordered: Sequence[float], q: float) -> Optional[float]:
    if not ordered:
        return None
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

def quantile_linear(values: Iterable[float], q: float) -> Optional[float]:
    """Linear-interpolated quantile: position ``q * (n - 1)``, then lerp.

    This is the usual "linear" definition (also the default in NumPy).
    Empty input returns None. Negative values are allowed here; use
    ``latency_summary`` when negative latencies must be rejected.
    """
    if isinstance(q, bool) or not isinstance(q, (int, float)):
        raise TypeError("q must be a number in [0, 1]")
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    numbers = [_finite_float(value, "value") for value in values]
    if not numbers:
        return None
    numbers.sort()
    return _quantile_sorted(numbers, q)

def latency_summary(values: Iterable[float]) -> dict[str, Any]:
    """Return count, mean and p50/p90/p95/p99 for non-negative latencies.

    An empty input returns count 0 and None for every statistic: "no samples"
    is not "0 ms". Negative, non-numeric or non-finite values raise, so bad
    telemetry cannot silently look like a performance regression. The list is
    sorted once and all quantiles share the same linear interpolation rule.
    """
    numbers = [_finite_float(value, "latency") for value in values]
    if any(value < 0 for value in numbers):
        raise ValueError("latencies must be non-negative")
    if not numbers:
        return {
            "count": 0,
            "mean": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
        }
    numbers.sort()
    return {
        "count": len(numbers),
        "mean": sum(numbers) / len(numbers),
        "p50": _quantile_sorted(numbers, 0.50),
        "p90": _quantile_sorted(numbers, 0.90),
        "p95": _quantile_sorted(numbers, 0.95),
        "p99": _quantile_sorted(numbers, 0.99),
    }
```

**最小自测（可直接运行）**

```python
from reference.data_tasks import latency_summary, quantile_linear

assert quantile_linear([0, 10], 0.5) == 5.0
assert quantile_linear([], 0.95) is None

summary = latency_summary([30, 0, 10, 20])
assert summary["count"] == 4 and summary["mean"] == 15.0
assert abs(summary["p95"] - 28.5) < 1e-9
assert latency_summary([])["p95"] is None
print("D3 example passed")
```

完整断言还覆盖：排序无关、单值、`q=0/1/0.25/0.9/0.99`、空输入、非法 q、NaN/Inf、bool 与字符串输入、重复调用不改输入、负数拒绝、分位数单调性与 min/max 边界。见 `LatencySummaryTests`。

**复杂度**：`quantile_linear` 排序 `O(n log n)`、空间 `O(n)`；`latency_summary` 一次排序 `O(n log n)`、空间 `O(n)`。输入是生成器时也会先物化一次。

**常见错**

- 用 `int(q * n)` 直接索引：`q=1` 越界，`q=0.95` 的插值口径也会与声明不一致；必须把“用哪种分位数定义”写清楚。
- 空输入返回 0，或平均值为 `None` 时仍算出 p95。
- 把 `-1`、NaN、Inf 当正常样本算进分位数；或把 bool 当 0/1。
- 在函数里 `values.sort()`，修改了调用方列表；或忘记 `float()` 导致字符串比较。
- 只报平均值；或只报 p95 不报样本数（小样本的 p99 极不稳定）。
- 没说明分位数定义就和别的工具对比（不同库的 `percentile` 插值方法不同）。

**追问**

- 小样本下 p99 有意义吗？至少报告 n；更严谨可以给 bootstrap 置信区间（重采样也固定 seed）。
- 线上为什么不全量排序？全量排序 `O(n log n)` 且占内存；流式系统用 t-digest、DDSketch 等近似结构，需要说明误差界。
- 为什么同时看 p50 和 p95/p99？p50 代表典型体验，p95/p99 暴露长尾；SLO 常约定“p95 < X ms”，但要说清楚窗口和样本量。
- 为什么负延迟要拒绝？时钟回拨/乱序/单位错误会让负值出现；静默截断为 0 会掩盖数据质量问题。
- 如何分 slice 比较？按版本、模型、地区或入口分别算 summary，并报告各组 n；不要拿样本量差 100 倍的两组 p99 直接下结论。
- p95 回归怎么判断？比较同一口径、同一窗口，并看置信区间或分布变化，而不是只看单个数字。

---

## D4 · 变长序列的 padding / unpadding 与 masked pooling

**题意**：把变长的 `[T_i, D]` 特征序列组成矩形 batch，返回 `padded [B, Tmax, D]`、mask `[B, Tmax]` 和 lengths `[B]`；能从 padded 恢复原序列，并展示 mask 如何保护 mean pooling。本题用纯 Python 列表实现，PyTorch 对应物见追问。

**接口与约束**

```text
pad_sequences(sequences, pad_value=0.0) -> (padded, mask, lengths)
unpad_sequences(padded, lengths) -> list[list[list[float]]]
masked_mean_pool(padded, mask) -> list[list[float]]
```

- `sequences` 非空；每个元素是 `[T_i, D]` 的行列表；允许 `T_i = 0` 的空序列，但至少要有一行非空特征用于推断 `D`，否则 `ValueError`。
- 所有特征行宽度必须一致；特征与 `pad_value` 必须是有限数值（bool 不算）；否则 `TypeError`/`ValueError`。
- `padded` 在 `t >= T_i` 的位置填 `pad_value`，对应 `mask[b][t] = False`；有效位置为 `True`。`lengths[b] = T_i`。
- `unpad_sequences` 只按 `lengths` 切片并复制行（不返回 padded 的 view）；长度越界/负数/bool/批大小不匹配会报错。注意：它只能校验 `length <= padded 的 Tmax`，**不能**发现“比真实长度长但仍在 Tmax 内”的错误——真实长度的来源必须可信。
- `masked_mean_pool`：对每个样本只累加 `mask=True` 的行；`count == 0`（整段被 mask 或 `T_i=0`）时输出全 0 向量，而不是除零；进入 loss 前仍要决定这些样本是否应被排除。
- 不改输入；`padded`/`mask`/`lengths` 三件套要能单独保存和传递；`unpad` 结果与 padded 不共享可变行。

**思路**

1. 先扫一遍求 `Tmax` 与 `D`，同时校验宽度和值。
2. 用 `pad_value` 预填 `[B][Tmax][D]`，mask 全 False；再逐条把有效行写入并置 True。
3. `unpad` 用 `lengths[i]` 切片、复制每行；`masked_mean_pool` 只对 mask True 的行求和并以有效数作分母。

PyTorch 里的对应形状：

```text
padded : Tensor [B, Tmax, D]   float
mask   : Tensor [B, Tmax]      bool, True = real token
lengths: Tensor [B]            long
unpad  : padded[i, :lengths[i]].clone()   # 不要用 padded[mask] 展平成 1D
```

**参考实现**（依赖：Python 标准库）

```python
def pad_sequences(
    sequences: Iterable[Sequence[Sequence[float]]],
    pad_value: float = 0.0,
) -> tuple[list[list[list[float]]], list[list[bool]], list[int]]:
    """Pad ``[T_i, D]`` feature sequences into a rectangular batch.

    Returns ``(padded [B][Tmax][D], mask [B][Tmax], lengths [B])`` where the
    mask is True for real timesteps. An empty sequence (``T_i == 0``) is
    allowed and keeps length 0; at least one non-empty feature row must exist
    so that ``D`` can be inferred. Positions beyond a sequence's length store
    ``pad_value`` and mask False. Inputs are not modified.
    """
    sequences = list(sequences)
    if not sequences:
        raise ValueError("sequences must be non-empty")
    pad_value = _finite_float(pad_value, "pad_value")

    lengths: list[int] = []
    feature_dim: Optional[int] = None
    for seq in sequences:
        if not isinstance(seq, (list, tuple)):
            raise TypeError("each sequence must be a list or tuple of rows")
        lengths.append(len(seq))
        for row in seq:
            if not isinstance(row, (list, tuple)):
                raise TypeError("each timestep must be a list or tuple of features")
            if feature_dim is None:
                feature_dim = len(row)
            elif len(row) != feature_dim:
                raise ValueError("all feature rows must share the same width")
    if feature_dim is None or feature_dim == 0:
        raise ValueError("at least one non-empty row is required to infer feature width")

    max_len = max(lengths)
    padded = [
        [[pad_value for _ in range(feature_dim)] for _ in range(max_len)]
        for _ in sequences
    ]
    mask = [[False] * max_len for _ in sequences]
    for i, seq in enumerate(sequences):
        for t, row in enumerate(seq):
            padded[i][t] = [_finite_float(value, "feature") for value in row]
            mask[i][t] = True
    return padded, mask, lengths

def unpad_sequences(
    padded: Sequence[Sequence[Sequence[float]]],
    lengths: Sequence[int],
) -> list[list[list[float]]]:
    """Slice each batch item back to ``lengths[i]`` timesteps.

    Returned rows are fresh lists, so mutating the result cannot corrupt the
    padded batch (and vice versa). A length outside ``[0, T]``, a negative
    length, or a batch-size mismatch raises ValueError.
    """
    if len(padded) != len(lengths):
        raise ValueError("padded and lengths must have the same batch size")
    result: list[list[list[float]]] = []
    for i, (example, length) in enumerate(zip(padded, lengths)):
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError("lengths must be integers")
        if length < 0 or length > len(example):
            raise ValueError(f"length {length} is outside [0, {len(example)}] for item {i}")
        rows: list[list[float]] = []
        for row in example[:length]:
            rows.append([_finite_float(value, "feature") for value in row])
        result.append(rows)
    return result

def masked_mean_pool(
    padded: Sequence[Sequence[Sequence[float]]],
    mask: Sequence[Sequence[bool]],
) -> list[list[float]]:
    """Mean-pool valid timesteps per batch item; all-invalid items give zeros.

    ``padded [B][T][D]`` and ``mask [B][T]`` with True = real token. This is
    the point of carrying a mask: padded values must never enter the mean. If
    an item has no valid timestep (or T == 0), its output is all zeros rather
    than ``ZeroDivisionError``; downstream loss must still mask such items if
    they should not contribute.
    """
    if len(padded) != len(mask):
        raise ValueError("padded and mask must have the same batch size")
    if not padded:
        return []
    outputs: list[list[float]] = []
    for i, (example, flags) in enumerate(zip(padded, mask)):
        if len(example) != len(flags):
            raise ValueError(f"item {i}: padded and mask time lengths differ")
        if not example:
            outputs.append([])
            continue
        width = len(example[0])
        totals = [0.0] * width
        count = 0
        for row, keep in zip(example, flags):
            if not isinstance(keep, bool):
                raise TypeError("mask entries must be bool")
            if len(row) != width:
                raise ValueError(f"item {i}: all rows must share the same width")
            if keep:
                count += 1
                for j, value in enumerate(row):
                    totals[j] += _finite_float(value, "feature")
        outputs.append([total / count if count else 0.0 for total in totals])
    return outputs
```

**最小自测（可直接运行）**

```python
from reference.data_tasks import masked_mean_pool, pad_sequences, unpad_sequences

sequences = [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0]], []]
padded, mask, lengths = pad_sequences(sequences, pad_value=-1.0)
assert lengths == [2, 1, 0]
assert padded[1] == [[5.0, 6.0], [-1.0, -1.0]]
assert mask[2] == [False, False]
assert unpad_sequences(padded, lengths) == sequences
assert masked_mean_pool(padded, mask) == [[2.0, 3.0], [5.0, 6.0], [0.0, 0.0]]
print("D4 example passed")
```

完整断言还覆盖：空 batch、全空无法推断 D、宽度不一致、NaN/Inf、bool 特征、生成器输入、`pad_value` 自定义、unpad 长度越界/负数/bool、返回行是副本、mask 值类型、masked pooling 中巨大 pad 值不泄漏。见 `PaddingTests`。

**复杂度**：`pad_sequences` 时间与空间 `O(B · Tmax · D)`；`unpad` 与 pooling 都是 `O(有效元素数)`。

**常见错**

- padding 位置参与了 pooling / attention / loss（必须用 mask）。
- `unpad` 直接 `padded[mask]`：会得到展平的一维 token 列表，丢掉样本边界；应按 `lengths[i]` 逐条切。
- 切片不 `clone`，后续 in-place 修改污染源 tensor；或返回的 padded 与输入共享行。
- 把 `lengths` 放在 CPU/GPU 不一致的位置，或当 float 用；注意 dtype/device。
- 以为 `pad_value` 等于“安全值”：只要 mask 没生效，0 或 -100 都会进计算。
- 把 padded query 行也当成有效：key-side mask 只能防“读到 padding”，query 的输出要另用 query-side mask 或 loss mask 处理。
- 混淆 right padding 与 left padding：自回归生成常用 left padding，此时位置 id、因果 mask 和取 last token 的索引都要重新对齐。
- 认为 attention 里 mask 完就万事大吉：平均 pooling、loss、指标的分母同样要 mask。
- 把“可变长”错做成固定 `Tmax` 全局常量，换 batch 就变形；或忘记在 batch 内按长度 bucket 以减少 padding。

**追问**

- mask 的形状怎么传？这里 `[B, Tmax]`；key padding 进 attention 时用 `mask[:, None, None, :]` 扩成 `[B, 1, 1, Tmax]` 再广播；query 侧需要时用 `mask[:, :, None]` 或等价写法。
- `pack_padded_sequence` / nested tensor / varlen attention 与 mask 方案的区别？前者避免算 padding 的 FLOPs，后者实现简单但算全量矩阵。
- 怎么处理全 padding 样本？pooling 输出零只是数值保护，loss 和指标里要把它排除或单独报告。
- 动态 padding / length bucketing 为什么能省算力？把长度相近的样本放同一个 batch；要减少“短样本被长样本拖累”。
- 生成为什么常用 left padding？让最后一个位置始终是真实 token，方便取 hidden state；但要配套 position_ids 与 attention mask。
- PyTorch 里 `pad_sequence` 返回什么？默认 right padding 且 `batch_first=False`；要显式设置 `batch_first=True` 或自己拼。

---

## D5 · 带 ignore 的多分类评测指标

**题意**：实现单标签多分类的 accuracy、每类 precision/recall/F1 与 macro-F1；支持 `ignore_index` 和显式 `labels`。要处理分母为 0、未出现的类别、非法标签，并把口径写清楚。

**接口与约束**

```text
classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    ignore_index: Any = None,
    labels: Optional[Sequence[Any]] = None,
) -> dict
```

- `y_true` 与 `y_pred` 长度必须相同。`y_true == ignore_index` 的位置从两列中**整体剔除**（`ignore_index=None` 表示不剔除）；若有效位置上的 `y_pred == ignore_index`，抛 `ValueError`。
- `labels=None` 时取“观测到的 y_true ∪ y_pred”的排序结果；显式传入 `labels` 时，所有观测值必须在其中，否则 `ValueError`；重复 label 也报错。
- 有效样本数为 0、长度不等、label 无法比较排序 → `ValueError`。
- 对每个 label：`support = TP + FN`、`predicted = TP + FP`、`precision = TP/predicted`、`recall = TP/support`、`F1 = 2TP/(2TP+FP+FN)`；分母为 0 时一律记 `0.0`（不抛错、不产生 NaN）。
- `macro_f1` 是对**所有被报告的 label** 的未加权平均，**包括 support=0 的 label**（其 F1 记 0 并参与平均）；这与常见评测库在 `labels` 包含未出现类别时的默认行为一致。
- 返回 `count`、`ignored`、`accuracy`、`macro_f1`、`labels`（排序后）、`per_class`（按 label 顺序，含 `label/support/predicted/tp/fp/fn/precision/recall/f1`）。单标签多分类下 micro-F1 等于 accuracy，不单独重复。
- 浮点不提前四舍五入；只在展示层决定小数位。

**思路**

1. 先按 `ignore_index` 过滤；统计 `ignored`。若有效集合为空直接报错。
2. 确定 label 列表并校验；单遍扫描把每个位置归入 `tp[truth]` 或 `fp[pred] / fn[truth]`。
3. 对每个 label 用计数算 P/R/F1（注意零分母）；macro 对所有 reported label 求平均；accuracy 用 `correct / count`。
4. 返回前确保所有计数为 int、指标为 float；`labels` 排序以稳定输出。

**参考实现**（依赖：Python 标准库）

```python
def classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    ignore_index: Any = None,
    labels: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    """Accuracy, per-class precision/recall/F1 and macro-F1 for single labels.

    Contract:
      * positions where ``y_true == ignore_index`` are removed from both
        arrays (``ignore_index=None`` disables filtering);
      * a remaining position whose ``y_pred == ignore_index`` is invalid and
        raises ValueError;
      * ``labels=None`` uses the sorted union of observed y_true and y_pred;
        an explicit ``labels`` list must contain every observed value;
      * precision/recall/F1 are 0.0 when their denominator is 0;
      * macro-F1 is the unweighted mean over **all reported labels**, including
        labels with zero support whose F1 is 0.0 (the common library default);
      * ValueError is raised when there are no valid samples, lengths differ,
        or ``labels`` cannot be compared/sorted.

    Returned keys: ``count``, ``ignored``, ``accuracy``, ``macro_f1``,
    ``labels`` (sorted) and ``per_class`` (list in label order, each with
    ``label``, ``support``, ``predicted``, ``tp``, ``fp``, ``fn``,
    ``precision``, ``recall``, ``f1``). In single-label multiclass evaluation
    micro-F1 equals accuracy and is not reported separately.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    kept_true: list[Any] = []
    kept_pred: list[Any] = []
    ignored = 0
    for truth, pred in zip(y_true, y_pred):
        if ignore_index is not None and truth == ignore_index:
            ignored += 1
            continue
        if ignore_index is not None and pred == ignore_index:
            raise ValueError("y_pred contains ignore_index at a non-ignored position")
        kept_true.append(truth)
        kept_pred.append(pred)
    if not kept_true:
        raise ValueError("no valid samples after removing ignore_index")

    if labels is None:
        try:
            label_list = sorted(set(kept_true) | set(kept_pred))
        except TypeError as exc:
            raise ValueError("labels must be mutually comparable; pass labels explicitly") from exc
    else:
        label_list = list(labels)
        if len(set(label_list)) != len(label_list):
            raise ValueError("labels must not contain duplicates")
        allowed = set(label_list)
        if (set(kept_true) | set(kept_pred)) - allowed:
            raise ValueError("observed labels not present in labels")
        try:
            label_list = sorted(label_list)
        except TypeError as exc:
            raise ValueError("labels must be mutually comparable") from exc

    tp: dict[Any, int] = defaultdict(int)
    fp: dict[Any, int] = defaultdict(int)
    fn: dict[Any, int] = defaultdict(int)
    correct = 0
    for truth, pred in zip(kept_true, kept_pred):
        if truth == pred:
            tp[truth] += 1
            correct += 1
        else:
            fp[pred] += 1
            fn[truth] += 1

    per_class: list[dict[str, Any]] = []
    f1_values: list[float] = []
    for label in label_list:
        true_positive = tp.get(label, 0)
        false_positive = fp.get(label, 0)
        false_negative = fn.get(label, 0)
        support = true_positive + false_negative
        predicted = true_positive + false_positive
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        denominator = 2 * true_positive + false_positive + false_negative
        f1 = (2.0 * true_positive / denominator) if denominator else 0.0
        per_class.append(
            {
                "label": label,
                "support": support,
                "predicted": predicted,
                "tp": true_positive,
                "fp": false_positive,
                "fn": false_negative,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
        f1_values.append(f1)

    total = len(kept_true)
    return {
        "count": total,
        "ignored": ignored,
        "accuracy": correct / total,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "labels": label_list,
        "per_class": per_class,
    }
```

**最小自测（可直接运行）**

```python
from reference.data_tasks import classification_metrics

metrics = classification_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 2])
assert abs(metrics["accuracy"] - 4 / 6) < 1e-9
assert abs(metrics["macro_f1"] - (2 / 3 + 1 / 2 + 4 / 5) / 3) < 1e-9
assert metrics["per_class"][1]["precision"] == 0.5

filtered = classification_metrics([0, 1, -100, 2], [0, 2, -100, 2], ignore_index=-100)
assert filtered["count"] == 3 and filtered["ignored"] == 1
assert abs(filtered["accuracy"] - 2 / 3) < 1e-9
print("D5 example passed")
```

完整断言还覆盖：分母为 0、全对/全错、字符串 label、显式 labels 含未出现类别（macro 被 0 稀释）、labels 缺观测值/重复、忽略项上任意预测、有效位置上预测为 ignore、空输入/全 ignore、长度不等、不可比较标签，以及与暴力循环的随机对拍（300 个样本）。见 `ClassificationMetricsTests`。

**复杂度**：`O(n + L)` 期望时间（哈希计数；`L = len(labels)`）；空间 `O(n + L)`（需要保留筛选后的标签做计数；若数据源可迭代，可改为流式累加）。

**常见错**

- 把 `ignore_index` 的位置计入 accuracy / macro 的分母；或只过滤 y_true 不过滤对应 y_pred。
- 把 `ignore_index` 当成合法的预测类别：有效位置上 `y_pred == ignore_index` 必须显式报错。
- 没定义 0/0：precision 在“从未预测该类”时做 0，recall 在“从未出现该类”时做 0；不同库的 `zero_division` 行为不同。
- 混淆 macro / micro / weighted：单标签多分类 micro-F1 = accuracy；weighted-F1 按 support 加权，不能用 macro 代替。
- `labels` 显式包含未出现类别时，误把其 F1 排除在 macro 外（本实现明确包含并记 0）；如果采用别的口径，要在报告里写清楚。
- 预测出的新类别不在 `labels` 中却悄悄丢掉——本实现报错，避免指标静默偏移。
- 在函数内部 `round` 指标：下游再平均/计算 confidence interval 会产生偏差；展示层再格式化。
- 只报 accuracy：类别不平衡时会严重高估模型；至少同时看每类 recall/F1 与 support。

**追问**

- macro 和 weighted 怎么选？macro 给每类同等权重，适合关注少数类；weighted 按 support 加权，接近总体准确率；报告最好两者都给并说明。
- 多标签任务怎么做？每个标签独立二分类（sigmoid + BCE，阈值选择），用 per-label P/R/F1 与 macro/micro；不要直接套单标签 softmax。
- 类别不平衡怎么办？看 per-class recall/confusion matrix、阈值与校准；必要时重采样并同步报告原始分布。
- 指标的不确定性怎么估计？bootstrap 重采样、固定 seed，报告置信区间；小样本不要只报点估计。
- 如何处理模型拒答 / 无效输出？作为单独类别或过滤规则明确声明，不能混进 ignore 里当没发生；同时报告有效率。
- 评测集与线上分布不同时看什么？按 slice 报告每类指标和 support，避免只看总体；混淆矩阵有助于定位系统性错误。

---

## 运行全部自测

```bash
python reference/test_data_tasks.py -v
```

预期：40 个测试全部通过。若修改了 `reference/data_tasks.py` 的边界语义，要同步更新本文与测试，并重跑 `reference/test_data_tasks.py`、`reference/check_static.py`，把新输出写入 [reference/TEST_OUTPUT.txt](reference/TEST_OUTPUT.txt)。PyTorch 模型的对应测试在 [reference/test_torch_drills.py](reference/test_torch_drills.py)；该套件需 PyTorch 环境，**未在当前环境执行**。
