# RadeonSort

**面向小型仓储的鲁棒机械臂分类分拣与失败恢复系统**

RadeonSort 是一个运行在 AMD Radeon GPU 与 ROCm 上的 Physical AI
机械臂项目。系统将香蕉、柠檬和李子分拣到不同料箱，并在抓取失败时
自动检测、调整策略和重试，而不是直接终止任务。

[▶ 查看 28 秒演示视频](docs/radeon_sort_demo.mp4)

![RadeonSort 多类别机械臂分拣与实时信息面板](docs/panel_contact_sheet.jpg)

## 为什么做这个项目

小型仓储中的物体形状、摩擦力与初始位置存在变化。只展示一次成功抓取
不能说明系统可靠。RadeonSort 将重点放在可验证的鲁棒性：

1. 根据物体类别选择目标料箱；
2. 执行抓取、运输和放置；
3. 检查物体是否到达正确料箱；
4. 失败时送回恢复工位；
5. 调整夹爪角度、夹持力、抓取高度和运输速度后重试；
6. 输出逐次记录与总体成功率。

## 核心亮点

- **多类别自动分拣**：香蕉、柠檬、李子分别进入黄、绿、紫色物理料箱。
- **闭环失败检测**：每次操作后根据物体与目标的空间关系判断成功或失败。
- **分级恢复策略**：最多两次重试，依次改变位置、偏航角、夹持力和高度。
- **高摩擦软指尖**：生成独立的 Franka 夹爪 MJCF 变体，不修改官方机器人资源。
- **针对性运动控制**：对易滑落的柠檬降低运输速度。
- **可复现实验**：记录随机种子、逐次结果、耗时与失败截图。
- **可解释演示面板**：视频实时显示目标料箱、尝试次数、恢复参数和累计统计。

## 实验结果

固定随机种子 `20260728`，每类物体测试 10 次，位置扰动范围为
`±0.025 m`，每次任务最多重试两次：

| 指标 | 结果 |
|---|---:|
| 总试验数 | 30 |
| 首次抓取成功率 | 86.67% |
| 自动重试后成功率 | **96.67%（29/30）** |
| 平均重试次数 | 0.20 |
| 平均任务耗时 | 18.59 秒 |
| 香蕉最终成功率 | 100% |
| 柠檬最终成功率 | 100% |
| 李子最终成功率 | 90% |

在相同 10 次柠檬困难组中，高摩擦软指尖方案将最终成功率从
`80%` 提升至 `100%`。完整 30 次测试相较旧版从 `93.33%`
提升到 `96.67%`。

原始评测数据位于
[`results/reliability_summary.json`](results/reliability_summary.json) 和
[`results/reliability_trials.csv`](results/reliability_trials.csv)。

## 系统流程

```text
物体类别
   ↓
目标料箱路由
   ↓
抓取与运输 ───→ 成功检测 ───→ 写入统计
   ↑                  │
   └── 调整角度/位置/力/高度/速度 ←── 失败
```

## AMD 技术栈

- AMD Radeon Pro W7900 云端 GPU
- ROCm 7.2 / PyTorch ROCm
- Genesis 1.2.3 `gs.amdgpu` 后端
- Franka Panda 机械臂与 YCB 物体
- OpenCV + imageio/FFmpeg H.264 视频输出

场景构建、物理仿真和相机渲染运行在 Radeon GPU 上。日志会显示
`backend gs.amdgpu` 与 GPU 显存信息。

## 快速运行

项目依赖官方赛道三参考项目，云服务器上的默认路径为：

```text
/persistent/projects/reference-franka
```

运行三类分拣：

```bash
cd /persistent/projects/radeon-sort
/workspace/rdna/bin/python radeon_sort.py
```

快速测试单个物体：

```bash
/workspace/rdna/bin/python radeon_sort.py \
  --objects 014_lemon \
  --max-retries 1
```

结果默认保存到：

```text
/persistent/projects/radeon-sort/outputs/latest
```

其中：

- `radeon_sort_demo.mp4`：带实时信息面板的连续演示视频
- `summary.json`：完整运行统计
- `attempts.csv`：逐次尝试记录
- `final_frame.png`：最终场景

首次创建或重启云实例后，可使用：

```bash
cd /persistent/projects/radeon-sort
bash bootstrap_cloud.sh
```

该脚本会检查参考项目，并在需要时自动应用
`patches/reference-soft-gripper.patch`。补丁只为 `build_scene()` 增加可选的
机器人 MJCF 路径；未传入该参数时，官方参考项目的默认行为保持不变。

## 随机可靠性评测

每类运行 10 次，共 30 次：

```bash
cd /persistent/projects/radeon-sort
/workspace/rdna/bin/python evaluate_reliability.py \
  --trials-per-object 10 \
  --seed 20260728
```

快速冒烟测试：

```bash
/workspace/rdna/bin/python evaluate_reliability.py \
  --trials-per-object 2 \
  --output-dir /persistent/projects/radeon-sort/outputs/reliability-smoke
```

评测生成 `summary.json`、`trials.csv`，并将最终失败截图保存到
`failures/`。每次试验的随机种子都会记录，便于复现。

## 项目结构

```text
radeon-sort/
├── radeon_sort.py           # 分拣、恢复策略、统计与视频面板
├── evaluate_reliability.py  # 随机化批量可靠性评测
├── video_contact_sheet.py   # 失败录像诊断工具
├── bootstrap_cloud.sh       # 云实例环境恢复
├── patches/                 # 官方参考场景的最小兼容补丁
├── docs/                    # 演示视频与面板预览
├── results/                 # 可复现的评测结果
└── README.md
```

## 已知限制与下一步

- 当前类别由任务配置提供，下一版将加入相机视觉分类模型。
- 当前只包含三类 YCB 物体，可扩展到更多包装与遮挡场景。
- 李子困难姿态仍存在少量不可恢复失败，后续可加入候选抓取评分。
- 未来可连接真实机械臂，将仿真恢复策略迁移到实体仓储环境。

## 参考与致谢

仿真场景与基础 IK 抓取流程基于 AMD Radeon Hackathon 赛道三参考项目：

<https://github.com/wangxunx/franka_fruit_pick_demo>

RadeonSort 独立实现了多类别调度、物理料箱、失败检测、恢复策略、
软指尖模型、可靠性评测、指标统计和演示信息面板。
