# Dynamo 过期生命周期修复与 CPU 验证

2026-11-09（北京时间）。修复后的 Release 已完成冻结并可供四卡 Weka 使用。修复对象是本地适配器的迟到回调与离线审计；官方 Dynamo v1.1.0 的选择器、300 秒请求年龄阈值、30 秒单 worker 检查节流及接纳时触发过期的语义全部保留，vendor Rust 未修改。因此合法长请求未来仍可能出现过期告警。

## 实现

- `upstream_adapter.rs` 分开维护客户端仍存活的请求和参与上游评分的请求。过期只退出评分跟踪；迟到首 token 不再向已删除的上游记录调用 `mark_prefill_completed().expect(...)`，迟到完成仍正常关闭本地生命周期。正常首 token、完成、重复清理与副本失效清理路径保留。
- 上游接纳 API 不返回过期 ID。本地只在持有 Tracker 锁的同步 `add_request` 范围内，用 scoped tracing subscriber 捕获固定版本实际发出的过期 WARN，并将原事件和 span 按原过滤条件转发。随后按实际 WARN 顺序记录连续编号的 `expire` 事件（schema_version=2），含触发请求、worker 和来源，位于对应 `admit` 之前。没有依据墙钟自行推算、提前删除请求，也没有新增周期扫描。
- subscriber 在构造 Dispatch 前保留现有日志级别上界，至少允许私有 WARN 观察，避免默认无上界把进程 DEBUG/TRACE 快速判断打开。本项目日志只初始化一次、不使用 filter reload；若未来添加动态 reload，需要重新检查此边界。
- 审计分别重建请求与评分 tracker 生命周期。新日志验证显式过期事件；旧日志按实际原始 WARN 所在位置重放，不按 300 秒预估。直接读取 LogPath，支持同一物理行多日志、ANSI 和跨压缩帧，不会因仅提取 DYNAMO_STATE 而遗漏 WARN。

过期捕获依赖已固定 vendor 的 WARN target/message；真实 vendor 行为测试覆盖该接口。升级上游版本时必须重新验证，不能直接假定该观测接口仍兼容。

## 验证结果

- 完整 Release Rust library：42 项通过，0 失败，包含 4 项新增真实适配器受控时钟测试。覆盖严格 300 秒边界、30 秒节流、按 worker 触发、共享前缀保留、迟到首 token、迟到完成、重复清理、副本失效、接纳前后评分时序，以及 WARN 过滤下的捕获与原事件/span 转发。
- Python 审计回归：23 项通过，其中 Dynamo 审计 11 项。负例覆盖缺失/重复/未知/错 worker/错触发过期、错误 tracker 标志和请求尚未结束；跨帧测试使用 17 字节压缩帧拆分 WARN 和 JSON，并覆盖生产直接打开 LogPath 的入口。
- 独立评分 oracle：权重 0、0.25、0.5、1、2、4，各 2000 次生命周期和选卡检查，共 12000 次，0 差异。
- 旧 v9 Dynamo Weka 全量原始状态：3840 个编号事件与 6 次实际 WARN 过期，960 次评分/接纳/释放全部一致，20304 个原始前缀哈希身份通过，最终请求和评分 tracker 均归零。过期请求为 69、70、71、414、517、528。
- 最终冻结审计器重新验证全部提取记录和全部 960 条原始输入。删除过期动作的负对照如预期在请求 165、副本 3 失败：重建 2279 块、记录 1801 块。完整记录见 `results/dynamo_expiry_repair_20261109/historical_state_audit_final.json`，其中审计器 SHA 与最终发布清单一致；提取器源码快照与提取记录各有独立 SHA。

以上历史验证只覆盖 Dynamo 原始状态、评分、原始输入哈希和生命周期；未代替完整 SSE/KV/DECISION 对账，也未修改旧批次验收文件。

## 发布身份与范围

- 发布清单：`results/dynamo_expiry_repair_20261109/release_manifest.json`，`passed=true`、`profile=release`。
- 二进制：`results/dynamo_expiry_repair_20261109/bins/dynamo-q`。
- 二进制 SHA256：`218012877bb517163fe5b40787db1c790b80e56ea92586faff26c13d8534b487`。
- 源码清单：`results/dynamo_expiry_repair_20261109/source_sha256.json`，含 130 个 root 相对路径的 Rust、vendor、依赖和审计/测试文件。公共源与本轮另外三个策略冻结的 `baseline_source_sha256.json` 逐项比较无差异。
- 初次构建因审计文件在构建期间发生集成修正而被源码冻结门禁拒绝，尝试记录保留于 `build_attempt1/`；最终发布来自重新冻结后的稳定源码。

共享 SSE/KV journal 性能路径保持本轮冻结版本。此修复没有声称解决反馈积压，也没有延长官方过期阈值；真实四卡运行仍需验收反馈时效、所有过期事件、客户端结果和最终账本。
