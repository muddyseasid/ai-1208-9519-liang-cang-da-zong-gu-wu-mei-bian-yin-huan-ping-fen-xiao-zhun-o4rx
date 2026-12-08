> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# granary_spoil_stat — 粮仓大宗谷物霉变隐患评分校准与迟到化验回溯对齐

面向大宗储备粮仓（小麦、玉米、稻谷、大豆）的流式粮情统计监测与干预裁决引擎。系统基于 Python 3.11 标准库实现，零第三方依赖，围绕粮堆温湿与二氧化碳传感流、迟到实验室霉菌/黄曲霉毒素化验回执、多粮种量纲归一、风险概率校准、季节滑窗分布漂移监测以及熏蒸通风工单裁决提供可回溯、幂等与版本一致的运行能力。

## 核心能力

- **粮情流式接入与时序隔离**：区分传感事件时间（`event_ts`）与数据到达时间（`arrival_ts`），隔离未采集缺测与传感器卡死哨兵值，防止滞后化验回执向历史决策时点倒灌未来信息。
- **稳健流式统计**：单趟维护粮堆温度、水分、气体均值、方差与跨通道协方差，支持任意分批合并与顺序重排等价，在大偏移量读数与恒定零方差通道下保持数值稳定。
- **异构粮种量纲归一**：自动统一不同仓型温湿气体单位（`°C/°F/K`、`%/g·kg⁻¹/ratio`、`ppm/vol%`），在一致尺度平移变换下保持标准化特征与下游裁决不变。
- **抽检偏置纠偏与低频仓平滑**：对高频告警抽检与低频冷仓抽检进行分层加权校正，并对低样本仓位执行层次收缩平滑；支持迟到化验修订与撤回后的历史回溯对齐。
- **双眼时态回查一致**：迟到更正单只在其到达时刻之后生效，更早时刻的回查严格复现当时的霉变概率；化验撤回自作废业务时刻起生效，修订生效序与回放顺序无关，重启后新指令仍反映已收到的更正。
- **稳健概率校准与异常发酵拒识**：极端原始得分下无上下溢风险，结合版本化校准参数输出可靠霉变概率，并对异常厌氧发酵或传感器矛盾读数触发分布外高置信拒识。
- **季节漂移监测与干预裁决**：按事件时间滑动窗口检测季节切换导致的粮情与评分分布变化，妥善处理空窗与全单类退化桶；基于霉变预期损失与通风熏蒸能耗成本生成幂等工单。
- **换版同版快照**：评估全程持有单一 `(policy_version, state_epoch)` 快照，并发换版时评分与工单必然同版且评分请求照常返回。
- **回执未齐签发分诊**：按"动作对待回执结果不敏感"准则先签发稳健仓的工单，边界仓挂起并给出待回执清单与最早回执时刻。
- **乱序回放等价**：整份到达日志乱序回放后在任意历史时刻的评估结果与逐笔复算严格一致，且回放耗时与峰值内存以该复算基线为上限。
- **SQLite WAL 版本与幂等账本**：通过乐观锁维护参数版本发布与回滚，联动下游缓存失效，持久化化验修订水位与干预工单快照。

## 目录结构

```text
.
├── config/defaults.json              # 默认粮种基线、校准与裁决参数
├── docs/DESIGN.md                    # 系统架构、数据流与版本传播说明
├── docs/SPEC.md                      # 领域数据契约、状态机与 API/CLI 规范
├── src/granary_spoil_stat/
│   ├── bin_sensor_ingestor/          # 粮情传感与迟到化验单接入、时序隔离
│   ├── granary_moment_tracker/       # 单趟温湿气方差与协方差统计
│   ├── grain_norm_transform/         # 异构粮种含水率与温湿量纲归一
│   ├── assay_delay_corrector/        # 化验滞后因果对齐与抽检纠偏平滑
│   ├── spoilage_prob_calib/          # 霉变概率稳健校准与异常发酵告警
│   ├── storage_drift_monitor/        # 季节滑窗分布漂移监测与退化防护
│   ├── ventilation_arbiter/          # 霉变损失与通风能耗权衡裁决
│   ├── granary_version_wal/          # SQLite WAL 版本账本与幂等持久化
│   ├── coordinator.py                # 端到端业务编排协调器（含换版读写门与签发分诊）
│   ├── replay_harness.py             # 乱序回放与逐笔复算等价性/资源预算校验
│   ├── cli.py                        # demo / bench / fuzz / replay-check / serve 命令行入口
│   └── http_api.py                   # 标准库 ThreadingHTTPServer REST 服务
└── tests/                            # 分模块独立单元测试与 CLI/HTTP 集成测试
```

## 快速运行

仅需 Python 3.11+（无需安装任何第三方依赖）：

```bash
# 运行完整单元测试套件
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 执行端到端业务演示（默认数据写入系统临时目录，不污染源码目录）
PYTHONPATH=src python3 -m granary_spoil_stat.cli demo

# 执行流式吞吐、P95 时延与峰值内存基准
PYTHONPATH=src python3 -m granary_spoil_stat.cli bench --items 600

# 执行随机切分、极值、乱序与版本回滚模糊校验
PYTHONPATH=src python3 -m granary_spoil_stat.cli fuzz --seed 42 --iterations 40

# 校验乱序回放与逐笔复算等价，且回放耗时/峰值内存不超过复算基线
PYTHONPATH=src python3 -m granary_spoil_stat.cli replay-check --items 600

# 启动 HTTP API 服务（默认端口 8000）
PYTHONPATH=src python3 -m granary_spoil_stat.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18348/healthz
curl -fsS http://127.0.0.1:18348/routes
```

服务数据目录通过环境变量 `DATA_DIR` 指定（容器内默认挂载卷 `/data`），支持只读挂载源码目录安全运行。
