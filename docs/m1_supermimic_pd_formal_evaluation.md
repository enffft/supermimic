# CoMotive M1 纯 PD SuperMimic 闭环评测

2026 年 12 月 17 日 06:00（北京时间）启动，12:14:31 因 Actor 梯度范数非有限退出。最后一个完成且有日志的学习周期为 26,523，累计 54,319,104 条真实控制转移、106,064 次 WM 更新及 26,223 次 Actor 更新。最近的完整状态 `latest` 保存于 12:00。本次没有生成 `final` 权重。[训练与测评摘要](results/m1_supermimic_pd_formal/summary.json)

## 独立保留集

两份权重在相同的 100 个保留布局从完整出生做确定性 MuJoCo 闭环评测，1–4 球各 25 场，训练布局重叠为 0。开发集 4 场用于选择 `best`。

| 权重 | 保存步数 | 首球双指接触 | 首球抬升 | 稳定落框 | 完整成功 | 跌倒 | 场均 TCP RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| best | 18,001,920 | 0/100 | 0/100 | 0 | 0/100 | 0/100 | 3.90 cm |
| latest | 52,381,696 | 0/100 | 0/100 | 0 | 0/100 | 100/100 | 17.56 cm |

`best` 的 TCP 到首球最近距离场中位数为 4.92 mm，100 场均在抓取等待阶段超时。其场均腿部和臂部位置 RMSE 分别为 2.37 rad 和 0.62 rad，说明较低 TCP 误差可以与较大的全身关节跟踪偏差同时出现。`latest` 的 100 场均在第 5 个控制步跌倒，所以该权重的 RMSE 只覆盖起步约 0.1 秒，不能作为整个接近阶段的跟踪指标。[200 条逐场记录](results/m1_supermimic_pd_formal/scenes.csv) · [18 次开发集评测](results/m1_supermimic_pd_formal/development.csv)

## 关节合同与抓取失败

- 核对参考生成器、MuJoCo 命名关节、packed state 及 Motor23。腿组为 FAR、FBL、RAR、RBL，每组 ABAD、HIP、KNEE 后接该轮。其后为机械臂 J1–J6 和对称夹爪。MuJoCo 原生执行器编号与 Motor23 逻辑顺序不同，运行时通过关节名和传动索引重排。
- 在 4 个保留布局逐通道施加正负命令，核对受影响的 MuJoCo 控制通道、符号及幅值。最大误差为 1.79×10⁻⁷（rad、rad/s 或 m），夹爪同时驱动两侧。WM 零残差测试中，24 个具名速度通道经过分组及反向重排的最大误差为 0。四个布局各抽 128 个参考帧，MuJoCo TCP FK 与参考归档的最大距离为 0.45 µm，四轮世界轴向量最大误差为 7.45×10⁻⁸。以上是当前资源和已检查的接口的一致性证据。
- 场景 16 中，`best` 超时时 FAR 膝关节参考为 −2.68 rad，策略明确下发 +2.64 rad，实际读数为 +2.61 rad。FBL 与 RBL 膝关节也出现较大的策略目标偏差。关节误差即便做角度环绕仍然显著。观察到的反向动作在策略输出端已经出现。
- 在单球至四球各一场的复跑中，`best` 在抓取超时前的夹爪实际开度为 49.3–49.8 mm，接近 50 mm 全开，参考为 27.5 mm。两指接触读数始终为 0。仅把夹爪输出替换成当前参考开度后，四场都能在不同帧测到两侧接触力，双指同步接触仍为 0，全部抓取超时。这个对照验证了夹爪指令对接触的影响，抓稳和完整任务仍需要验证。

这些结果暂未支持关节通道错配是本次失败的解释。抓取阶段已测到的异常是夹爪没有随参考闭合，腿部策略也明显偏离参考姿态。后期失稳的确切根因仍未确认。第 26,520 周期裁剪前的梯度范数约 2.12×10¹²，想象过程回报约 −1.38×10⁷。最后一个完成周期的平均真实奖励约 −1.77×10⁵，下一次 Actor 梯度范数校验退出。崩溃批次未保存，因此无法仅凭日志定位第一个非有限算子。[逐通道检查及真实物理对照](results/m1_supermimic_pd_formal/joint_contract_probe.json) · [关键训练日志行](results/m1_supermimic_pd_formal/summary.json)

## 播放

以下命令打开 MuJoCo 窗口，运行单球保留场景 16。该场景在无窗口评测与实时播放中都于第 605 个控制步抓取超时。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
logs=logs/m1_multiball
/home/yifeiy/miniconda3/envs/go2_unilab/bin/python scripts/m1_supermimic_training.py play \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$logs/student_bc.VE5O70DU/demos" \
  --checkpoint "$logs/supermimic_pd_20261217_0600.WYi4Prxb/train/best" \
  --episode-id 16 --cpus 0
```
