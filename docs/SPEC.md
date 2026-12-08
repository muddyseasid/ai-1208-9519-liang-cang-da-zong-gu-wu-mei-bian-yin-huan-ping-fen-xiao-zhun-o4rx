# 领域契约与接口规范

## 1. 核心数据契约

### 1.1 粮情传感记录（`TelemetryReading`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `bin_id` | `str` | 仓房编号（如 `BIN-N01`） |
| `grain_type` | `GrainType` | 粮种枚举：`wheat` / `corn` / `paddy_rice` / `soybean` |
| `event_ts` | `float` | 探头采样发生的 Unix 时间戳（秒） |
| `arrival_ts` | `float` | 服务端接收该记录的 Unix 时间戳（秒，满足 `arrival_ts >= event_ts`） |
| `layer_depth_m` | `float` | 粮堆测温深度（米） |
| `temp_raw` | `float \| None` | 温度原始值，支持 `C` / `F` / `K` |
| `moisture_raw` | `float \| None` | 含水率原始值，支持 `pct` / `g_per_kg` / `ratio` |
| `co2_raw` | `float \| None` | 气体浓度原始值，支持 `ppm` / `vol_pct` |
| `sensor_status` | `str` | 终端上报状态码（`ok` / `missing` / `fault` / `stuck`） |

### 1.2 实验室迟到化验回执（`AssayReceipt`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `assay_id` | `str` | 化验单唯一编号 |
| `bin_id` | `str` | 对应仓房编号 |
| `grain_type` | `GrainType` | 粮种 |
| `sample_event_ts` | `float` | 现场扦样时间 |
| `lab_arrival_ts` | `float` | 化验报告回传时间（常滞后 24-96 小时） |
| `mold_cfu_g` | `float` | 霉菌菌落总数（CFU/g） |
| `aflatoxin_ppb` | `float` | 黄曲霉毒素含量（ppb） |
| `spoilage_confirmed` | `bool` | 是否确认存在霉变阳性 |
| `stratum_propensity` | `float` | 该抽检分层被抽中的先验概率 `(0, 1]` |
| `revision_no` | `int` | 修订版本号（从 1 递增） |
| `retracted` | `bool` | 是否已撤回作废 |

### 1.3 干预裁决工单（`InterventionOrder`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `ticket_id` | `str` | 工单流水号 |
| `idempotency_key` | `str` | 基于仓号、事件时间、策略版本与修订纪元的幂等键 |
| `bin_id` | `str` | 仓房编号 |
| `action` | `InterventionAction` | `hold_monitor` / `aerate_low` / `aerate_intensive` / `fumigate_emergency` / `manual_sampling_hold` |
| `calibrated_prob` | `float` | 经校准且包含分布外保护的霉变概率 `[0, 1]` |
| `expected_spoilage_loss_cny` | `float` | 未干预下的预期整仓霉变经济损失（元） |
| `intervention_cost_cny` | `float` | 所选措施的能耗、水分减量与药剂成本（元） |
| `ood_flagged` | `bool` | 是否触发分布外异常发酵或探头故障拒识 |
| `drift_level` | `str` | 当前季节滑窗漂移等级（`stable` / `watch` / `critical` / `insufficient` / `degenerate`） |
| `policy_version` | `int` | 生成该工单时生效的参数版本号 |
| `state_epoch` | `int` | 生成该工单时的全局修订纪元 |
| `replayed` | `bool` | 是否命中幂等账本复现 |

## 2. 核心运行不变量

1. **因果截断不变量**：在 `as_of_ts` 评估某仓位时，所有 `sample_event_ts > as_of_ts` 或 `lab_arrival_ts > as_of_ts` 的化验回执一律不可见；已撤回化验单不计入有效统计。
2. **双眼时态回查不变量**：迟到更正单（同一 `assay_id` 的新修订）只在其 `lab_arrival_ts` 之后生效；在更早的 `as_of_ts` 回查时，系统按业务时间 `(lab_arrival_ts, revision_no)` 选取当时生效的修订，回查得到的霉变概率与当时逐笔计算的结果严格一致。化验撤回自作废业务时刻 `voided_at_ts` 起生效，此前时刻的回查仍看到原化验单。修订生效序按业务时间排名，与更正单到达（回放）顺序无关。
3. **统计合并与重排等价**：流式通道统计对单条追加、随机打乱顺序与任意分批合并返回一致的均值、方差与协方差；零方差恒定序列不产生除零异常。
4. **量纲与线性平移不变**：对输入温度/水分/气体做一致的单位转换或正向线性缩放平移（连同通道参考量程），标准化输出与风险概率保持一致。
5. **极端得分数值安全**：原始对数几率达到正负极大值时，校准概率、类别分布及对数和运算始终返回有限浮点数，不出现溢出或 `NaN`。
6. **漂移退化防护**：当滑窗为空、样本不足、存在空直方图分桶或全为单一类别标签时，漂移模块返回明确的退化状态码及有限指标值。
7. **版本与幂等一致性**：乐观锁版本冲突必须拒绝写入并报错；版本发布、回滚及化验撤回必须同步推进 `state_epoch` 并失效下游缓存。
8. **换版同版一致性**：单次评估产出的评分与干预工单必须携带同一 `(policy_version, state_epoch)`；并发换版期间评分请求照常返回，不允许出现跨版本拼接或陈旧版本错误。
9. **回执未齐签发分诊**：仅当某仓的通风动作对全部待回执化验的任意结果组合都不敏感（全阴/全阳包络下动作一致）时才先签发工单；否则挂起并给出待回执清单与最早回执时刻。
10. **乱序回放等价与预算**：将同一到达日志乱序回放后，在任意历史时刻回查的结果须与逐笔复算一致；回放的耗时与峰值内存不得超过该逐笔复算基线。

## 3. CLI 命令规范

所有子命令支持 `--data-dir PATH`（默认读取 `DATA_DIR` 环境变量或系统临时目录）并输出 JSON 格式结果：

- `python3 -m granary_spoil_stat.cli demo [--data-dir PATH]`：运行完整多仓粮情监测、迟到化验对齐、参数升版与回滚、异常发酵告警、回执未齐签发分诊和工单落盘演示。
- `python3 -m granary_spoil_stat.cli bench [--items 600] [--data-dir PATH]`：评测吞吐量、P95 单条处理时延与 `tracemalloc` 峰值内存。
- `python3 -m granary_spoil_stat.cli fuzz [--seed 42] [--iterations 40] [--data-dir PATH]`：随机化检验重排分批等价、极值稳定性、因果隔离、退化漂移窗与版本回滚一致。
- `python3 -m granary_spoil_stat.cli replay-check [--items 600] [--seed 2026] [--data-dir PATH]`：将确定性到达日志整体乱序回放，逐仓与逐笔复算基线比对校准概率、动作、漂移等级与先验，并校验回放耗时与峰值内存不超过该基线。
- `python3 -m granary_spoil_stat.cli serve [--host 0.0.0.0] [--port 8000] [--data-dir PATH]`：启动标准库 HTTP 服务。

## 4. HTTP REST API 规范

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 健康检查，返回活跃策略版本号与修订纪元 |
| `GET` | `/routes` | 返回当前已注册的 HTTP 端点清单 |
| `POST` | `/api/v1/telemetry` | 接入单条或批量粮情传感报文 |
| `POST` | `/api/v1/assays` | 登记实验室迟到化验回执 |
| `POST` | `/api/v1/assays/retract` | 撤回指定化验单并触发因果水位与漂移基线失效 |
| `POST` | `/api/v1/evaluate` | 按指定 `as_of_ts` 执行因果校准评估并签发幂等干预工单 |
| `POST` | `/api/v1/triage` | 回执未齐时按"动作对待回执结果不敏感"准则分诊：`sign_now` 仓先签发工单，`await_assays` 仓挂起并给出待回执清单与最早回执时刻 |
| `GET` | `/api/v1/drift` | 查询指定粮种或全部仓群的季节滑窗漂移状态 |
| `GET` | `/api/v1/policy` | 查询当前生效及历史参数版本 |
| `POST` | `/api/v1/policy` | 携带 `expected_version` 乐观锁发布新参数版本 |
| `POST` | `/api/v1/policy/rollback` | 携带 `expected_version` 将参数回滚至指定历史版本 |
| `GET` | `/api/v1/interventions` | 分仓或全量查询已持久化的干预工单账本 |
