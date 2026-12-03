HumanML3D → AMASS → Unitree G1 Reference Motion
给 Codex 的实施规格（README）
目标：根据 HumanML3D 官方样本索引定位原始 AMASS 动作，严格重现对应片段的时间关系，使用 GMR 重定向到 Unitree G1（29 DoF），导出与原始 HumanML3D 文本、样本 ID、Train/Val/Test Split 对齐的 G1 Reference Motion 数据集。

## 批量转换与逐条视频审查

全量质检入口是 `qc.py`。`arm_twist.py` 从 MSC 移植了手臂筛查规则。命中后调整 GMR 手臂约束并复检。未命中的原动作和通过复检的修正版进入筛后清单。

运行环境沿用下面的 GMR 命令，把 `batch.py --workers 20` 改为 `qc.py --repair-workers 20`。`quality_review/` 保留检测区间、重生成视频和复检结果。数据集根目录的 `quality_review_manifest.jsonl` 可直接交给 Steer-T2M。原始动作和清单留作对照。中断后使用相同的 `--name` 续跑。

`batch.py` 在 `../data/HumanML3D-G1/` 输出 `dataset.json`、`motions/<id>.npy`、`videos/<id>.mp4`、`metadata.jsonl`、官方 `splits/` 和 Steer-T2M 可直接读取的 `manifest.jsonl`。动作是 50 FPS 的 `float32[T,36]` MuJoCo qpos，根位置、wxyz 四元数和 29 个关节角依次排列。每条成功转换的动作有一份 25 FPS 人体与机器人对照视频。

用 `pose_audit.py --all-originals --workers 24 --output <报告.jsonl>` 对原始 G1 批量输出做逐帧人体构型对照。报告包含持续姿态偏差、单帧跳变、与手臂初筛的重叠统计。试验阈值仅用于筛查和排序。

`qc.py --dual-rule --repair-workers 24` 合并手臂初筛和逐帧优先复查名单，对并集运行带时序约束的 GMR 重生成。重生成通过两条规则和关节限位检查后进入 `dual_quality_review_manifest.jsonl`。已有手臂修正版可作为备选，但也必须通过同样的复检。进度、复检结果和通过项视频保存在 `dual_quality_review/`。

元数据按官方 ID 保留全部原始 Caption、词性、原始时间字段和可用的局部范围，也记录缺失源、坐标匹配与质量信息。训练清单中的 `descriptions` 同时支持整段和局部标注。默认 T5 和 Qwen 配置都要求至少 12 帧，短于 12 帧的描述仍保存在完整元数据里。关节超限的动作保留审查视频和质量指标。镜像样本在人体层反射并交换左右关节，再独立重定向。

```bash
conda activate gmr
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
LD_PRELOAD="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/nccl/lib/libnccl.so.2" \
  python batch.py --workers 20 --egl-devices 0 1 2 3 4
```

`--samples 000001 M000001 000292 --output /path/to/review` 可试跑选中的 ID。重复执行会复用同时拥有动作和视频的已完成项，`--retry-failed` 会重试失败项。`progress.json` 持续更新进度。接触优化使用局部支撑点，保留地形高度。视频的网格为参考，场景地形没有重建。

HumanAct12 源轨迹携带采集坐标系的垂直偏移。导出时用 G1 足底几何估计每段的参考原点，再给整段根位置加同一个 Z 平移。偏移记录在 `metrics.vertical_origin`，段内的高度变化保留。

HumanAct12 的足部朝向由踝到脚尖的方向估计。GMR 的腿部 IK 同时跟踪膝部位置和上一帧姿态。腿关节在接触优化前做 7 Hz 零相位滤波。报告保存 IK 配置标识、腿关节最大单帧角位移和角加速度 RMS，方便排查抖动。

## 两条样本试跑

[pilot.py](pilot.py) 处理 `000009`（右手挥手）和 `000014`（绕圈行走）。试跑保持官方 20 FPS 时间网格，分别生成 115 帧和 199 帧。验收目录默认为 `../data/HumanML3D-G1/pilot/`，每条样本生成 `preview.mp4`、临时 `qpos.npy` 和 `report.json`。

默认从原 `motion_refinement` 提炼接地和抑制脚滑的目标，按每段支撑估计局部三维落脚点，用 G1 的 MuJoCo Jacobian 调整双腿。用 `--no-refine-feet` 可关闭腿部优化。只有确认场景是平地时才传 `--floor-z 0`，启用根节点高度校正和足底网格穿地检查。

在项目目录执行。脚本默认从 `.cache/humanml3d/index.csv` 读取官方索引，也可以用 `--index` 指定路径。运行完整试跑需要 AMASS 扩展版的男性 SMPL+H 模型，通常解压为 `smplh/male/model.npz`。[固定版本的官方索引](https://raw.githubusercontent.com/EricGuo5513/HumanML3D/9176e8fb446b71c7d2a725eb5cf6fec1ae3b3c23/index.csv) · [官方模型下载说明](https://github.com/EricGuo5513/HumanML3D/blob/main/README.md#download-smplh-and-dmpl-model)

```bash
conda activate gmr
python pilot.py --check-only

# 用当前环境自带的 NCCL 库解决本机 PyTorch 的加载冲突。
LD_PRELOAD="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/nccl/lib/libnccl.so.2" \
  python pilot.py --smplh-model /path/to/smplh/male/model.npz
```

可用 `--samples 000014 000022 000353` 选择样本。10 条动作的局部接触试验在 `../data/HumanML3D-G1/terrain_validation/`，4 条确认是平地的对照在 `../data/HumanML3D-G1/flat_validation/`。楼梯预览使用 G1 自带的参考网格，实际台阶没有重建。

## 独立用在其他 G1 数据集

[refinement.py](refinement.py) 提供 `refine_motion(model, qpos, fps, contacts=None, *, surface_heights=None, floor_z=None, optimize_legs=True)`，返回 `(qpos_float32, report)`。数据集只需把自己的文件转成与传入 MJCF 关节顺序一致的 `[T,36]`，根节点使用米、Z-up 和 `wxyz`。模块只依赖 NumPy、SciPy 和 MuJoCo。

- 有接触标记时，传 `contacts[T,4]`，顺序为左脚跟、左脚尖、右脚跟、右脚尖。缺省时用 G1 足底的局部高度和速度估计支撑。
- 有地形时，`surface_heights[T,4]` 提供各帧各脚区域对应的世界坐标高度，适用于阶梯等不同标高。未知处填 `NaN`，使用动作本身估计的落脚点。提供表面高度可以减少脚底与表面的差距，复杂地形的完整网格碰撞需要场景几何才能验证。
- 默认按局部落脚点减少接触期的脚滑和竖向漂移，保留根节点轨迹。绝对落脚高度需要地形信息。

```bash
python refinement.py input.npy --mjcf ../GMR/assets/unitree_g1/g1_mocap_29dof.xml \
  --fps 30 --output refined.npy
```

1. 重要约束和事实
1. 原始标注以 HumanML3D 为准：样本 ID、文本、时间区间、训练/验证/测试划分全部保留；不重新随机划分。
2. 动作源以 AMASS 为准：优先从 AMASS 原始 SMPL 家族参数中恢复人体运动再 GMR → G1；不以 HumanML3D 的 263D 特征反向拟合为主路径。
3. 官方映射必须使用 index.csv：HumanML3D/index.csv 含 source_path,start_frame,end_frame,new_name。例如 000004.npy 可映射到 ./pose_data/CMU/80/80_63_poses.npy 的 [516:716] 区间。这里的帧号不是 AMASS 原始高帧率序列中的帧号。
4. 先复现时间语义，再重定向：官方 raw_pose_processing.ipynb 先将 AMASS 人体运动按原始代码的规则降到 20 FPS，部分数据来源先去掉前若干秒，然后再应用 index.csv 中的 start_frame:end_frame。不得直接在原始 60/120 FPS AMASS 上按这些数字切片。
5. 官方包含镜像增强：`M000004` 对应 000004 的左右镜像。必须保留文本中左右的语义；镜像应在人体运动层正确处理（或者采用经严格验证的 G1 对称映射），不得仅改变 Root X 的符号。
6. 不全是 AMASS：HumanML3D 还包含 HumanAct12。对此类样本应标为 unsupported_source / needs_separate_source，单独统计；不能伪造其 AMASS 映射。
7. AMASS 格式可能不兼容：官方 HumanML3D 采用 SMPL+H 数据重建；主线 GMR 的公开示例 scripts/smplx_to_robot.py 针对 SMPL-X。先检查本地 AMASS 是 SMPL+H 还是 SMPL-X，再采用经过验证的兼容路径。不得将 SMPL+H 参数直接当作 SMPL-X 输入，也不得默默做不可靠的参数截断。
8. 统一最终动作格式：输出 MuJoCo G1 qpos36 = [root_xyz(3), root_quat_wxyz(4), g1_joint_angles(29)]，`float32`，形状 [T,36]；以 G1 29-DoF、固定关节顺序和固定机器人模型为准。
9. 默认目标 50 FPS：为了后续与 Movens-Zero 的在线 30 帧预测 / 20 帧执行配置兼容。原始 HumanML3D 标注/索引时间基准仍是 20 FPS。转码必须按真实时间重采样，禁止只改 FPS Metadata。
10. 质量优先：未验证匹配、时间区间、人体骨架/坐标与镜像语义的样本不能进入正式训练集；保留失败报告而不是静默跳过。
2. 输入数据
实施前先扫描本地文件系统并输出审计报告；不要假设某个目录一定存在。

预期输入：
<HumanML3D>/
  new_joint_vecs/          # 官方 263D，仅供对齐检查（若已下载）
  new_joints/              # 官方 22-joint 姿态，仅供对齐检查（若已下载）
  texts/                   # 样本对应的多条描述
  train.txt
  val.txt
  test.txt
  Mean.npy / Std.npy       # 若存在，仅用于官方 263D 体系；不作 G1 归一化

<HumanML3D-source>/
  index.csv                # 官方源动作映射，必要
  raw_pose_processing.ipynb

<AMASS>/                    # 用户已下载；实际结构需扫描
  <dataset>/<subject>/<motion>.npz

<GMR>/                      # 本地检出的 GMR 源码
  ...
需要预先检查和记录：
- HumanML3D、GMR Git Commit 或版本，`index.csv` SHA256；
- AMASS 每个 NPZ 的参数键、格式、FPS、帧数、源数据集；
- 本地 SMPL+H / SMPL-X 身体模型是否完备、许可证是否允许使用；
- GMR G1 的 URDF/MJCF 与关节顺序；
- HumanML3D 三个 Split 和 texts/、`index.csv` 的 ID 覆盖率；
- HumanML3D ID 与镜像 ID 是否被同时分配在不同 Split（如出现，报告泄漏风险，不私自修改官方 Split）。
若缺少 new_joints / new_joint_vecs，可先实现映射和重定向，但应把与官方动作的数值对齐检查标记为 not_verified。
3. 数据处理主流程
Stage A — 建立 HumanML3D → AMASS 可审计映射
1. 按 new_name 将 index.csv 与 HumanML3D/{train,val,test}.txt、`texts/<id>.txt` 关联。
2. 对 Mxxxxxx 先识别镜像关系，找到对应非镜像基本样本 ID；保留原始镜像 ID 和镜像文本。
3. 把 source_path 从官方 pose_data/.../..._poses.npy 转为候选 AMASS 原始 NPZ 路径。应优先同时匹配 子数据集 + subject + clip stem；允许显式的命名别名表（如 _poses / _stageii、子库目录别名），但不能仅靠 basename 模糊匹配后自动取第一项。
4. 建立本地 AMASS 文件索引；候选为 0 / 1 / 多个时分别标记 missing / matched / ambiguous。任何歧义必须生成候选报告，不能静默选取。
5. 对 HumanAct12 等无法用 AMASS 映射的来源，保留为 unsupported_source。
6. 输出 mapping_manifest.jsonl 和覆盖率报告，先抽查 100 个不同子库、镜像和复杂裁剪的样本，再进入重定向。
必须保存：HML3D 原始 ID、基本 ID、镜像标记、原始 index.csv 四列、确定的 AMASS 绝对/相对路径、匹配方法、匹配状态、原始/有效时间范围、原始 FPS、目标 FPS、Split、文本列表。
Stage B — 严格还原 HumanML3D 的时间切片
先阅读并复现官方预处理代码里的时间规则，尤其是 raw_pose_processing.ipynb：
- 先将 AMASS 序列转为官方使用的 20 FPS 时间采样；原 notebook 的降采样步长为 int(source_fps / 20)，需要记录该行为与更精确重采样之间的差异。
- 对特定来源，官方还会在 index.csv 之前截去序列起始片段：`Eyes_Japan_Dataset`、`MPI_HDM05` 为 3 秒；`TotalCapture`、`MPI_Limits` 为 1 秒；`Transitions_mocap` 为 0.5 秒。请以当前检出的官方代码为最终依据。
- 然后执行 data[start_frame:end_frame]；`end_frame=-1` 应按 Python 切片语义处理，而不是解释为“直到最后一帧”。
- 官方生成 joints/ 时，在对应的人体关节位置数组上还执行了 data[..., 0] *= -1（X 轴反射），然后调用 swap_left_right 产生镜像样本。这是 HumanML3D 人体数据坐标约定；不能把 X 反射直接逐维套到 SMPL-X 参数或 G1 qpos。应通过可视化和关键动作语义检查，让 GMR 输出与官方 HumanML3D 样本一致。
- 官方 263D 特征构建可能会相对关节位置序列少一帧（速度差分）；必须与实际 new_joint_vecs/<id>.npy 的有效长度核对，避免 20 FPS 与 50 FPS 转换时出现 1 帧或 1 个时间步偏差。
实现要求：先在源时间轴中算出每条 HML3D 的有效片段及实际帧时间戳，再基于对应的高帧率 AMASS 源动作采样/插值到目标 50 FPS。不得先按 index.csv 帧号剪原始 AMASS 再试图修复。

定义清楚裁剪窗口为半开区间 [t_start, t_end)、边界包含规则、采样时间网格及目标帧数。与官方 20 FPS 的端点约定差异要明确记录，不能暗中改动。优先使用可重现的时间戳方法；不积累帧号整数舍入误差。
Stage C — SMPL 输入与 GMR 重定向
先做一个 AMASS 格式兼容性 Spike：
- 若是 GMR 官方支持的 SMPL-X：使用 GMR 的现成 load_smplx_file / get_smplx_data_offline_fast 和 GeneralMotionRetargeting 逻辑。固定 src_human='smplx'、`tgt_robot='unitree_g1'`；确认源帧、目标帧、坐标系与关节输出顺序。
- 若本地只有 SMPL+H：查找已验证的 GMR SMPL-H 兼容实现或正规 SMPL+H → SMPL-X/统一人体全局运动数据转换。对比人体关键关节轨迹并通过测试后才能批量运行。不能假设官方 smplx_to_robot.py 可以直接读取所有 SMPL+H 文件。
- GMR 官方案例主要用于 Viewer 演示；需要编写 无 GUI、可批处理 的适配器，通过库接口逐帧重定向。不要直接复用演示脚本的循环作为唯一真值：当前示例进入循环后先递增 i，会漏掉首帧；保存的 pickle 又把 Quaternion 转成 xyzw。我们必须在内部保持每帧 qpos 完整、`wxyz`，不漏首帧。
- 初始 Root 位姿、人体身高/尺度、GMR 配置、逆运动学求解设置、是否使用速度限制、场景地面基准，都写入 Metadata。
- 每帧输出 qpos36，按与目标机器人 MJCF 对应的 MuJoCo 关节顺序排列。必要时显式重排 IsaacLab/MuJoCo DoF；不能仅因为最后维度是36就认为数据格式正确。
- Retarget 不代表稳定可执行；本阶段只做离线运动学重定向及质量检查，不训练 Tracker。
镜像流程：原版 HumanML3D 的镜像作用在人体关节位置上并交换左右关节，不是简单翻转 G1 某个关节。首选为镜像后的人体目标轨迹重新执行 GMR；如果选择直接映射已有 G1 qpos，则必须验证左右关节交换、旋转、Root 轨迹以及 FK 一致性。镜像结果必须与 M<id> 的文本方向一致。若尚未验证镜像正确性，先输出未镜像样本并明确标记镜像样本待处理，绝不伪造已完成。
Stage D — 文本处理和 Split 保留
每个 texts/<id>.txt 中每行的格式是：
caption#POS-tagged-text#start_time_seconds#end_time_seconds
- start_time=end_time=0 按官方约定表示整个 Motion 的 Caption。
- 非零区间表示 仅描述当前动作片段的局部 Caption，不是整个动作的 Caption。保留区间及原始行，不要把局部 Caption 当整段动作文本随机采样。
- 第一版可将全片段 Caption 用于训练。局部 Caption 可另外生成独立的 caption_segment 训练实例：在已重定向的 G1 运动中按对应时间裁剪，保留 parent_motion_id、Caption 时间区间和 Split；切片时间应相对 index.csv 截取后的 HumanML3D 样本，而不是原始完整 AMASS。
- 一条 Motion 可对应多条有效 Caption。不要把多个 Caption 硬编码合并为一个复杂 Prompt。
- HumanML3D 官方 Split 应逐 ID 保留（包括 M<id>）；任何因质量失败或非 AMASS 而缺失的样本需要单独记录。报告最终在每个 Split 的有效样本数与覆盖率。
- 如果检测到同一 AMASS 源序列衍生的片段跨越不同 Split，报告潜在源级泄漏，并额外提供一个可选的 source_disjoint 审计/实验协议；不要悄悄篡改官方 Split，也不要把修订 Split 的结果标为“官方 HumanML3D Benchmark”。
Stage E — Quality Assurance（必须完成）
技术正确性：
- [T,36]、`float32`、无 NaN/Inf；Root Quaternion wxyz 且归一化、符号连续。
- G1 29 个关节按目标 MJCF 顺序，限位合法；时间单调、FPS 正确。
- 所有 qpos 可完成 FK，无无效姿态；检测关节突变、角速度异常、Root 跳变。
- 基于 G1 FK 估计足部高度、接触滑动、足底穿透、Root Height；保留逐样本指标。
- 人体原始片段与 G1 输出在动作事件、转向方向、左右手脚语义上基本一致；保存至少 100 个随机/分层样本的并排可视化。
- 对照 HumanML3D 官方 new_joints 或 new_joint_vecs 做 20 FPS 长度、动作节奏与关键方向交叉检查（人体骨架标准化之后不能未经处理直接逐关节逐坐标作数值相等比较）。
质量状态：`pass / warn / fail / not_verified`；阈值通过独立配置文件设定，先统计真实数据分布再最终确定，禁止无依据的硬编码过滤，亦不应通过悄然截断危险动作来“修复”它们。质量报告既显示计数，也保留每条样本的失败原因。

8. 上游参考
- HumanML3D 官方仓库及说明：https://github.com/EricGuo5513/HumanML3D
- HumanML3D 官方 index.csv：https://github.com/EricGuo5513/HumanML3D/blob/main/index.csv
- HumanML3D 原始 AMASS 预处理：https://github.com/EricGuo5513/HumanML3D/blob/main/raw_pose_processing.ipynb
- HumanML3D 263D 特征构建：https://github.com/EricGuo5513/HumanML3D/blob/main/motion_representation.ipynb
- GMR：https://github.com/YanjieZe/GMR
- GMR SMPL-X 示例：https://github.com/YanjieZe/GMR/blob/main/scripts/smplx_to_robot.py
- Movens-Zero（下游训练格式）：https://github.com/wendell0218/Movens-Zero
数据授权注意：AMASS 源数据及其衍生动作的再分发受上游许可限制。仅在有权使用的本地文件上处理，不要将原始或重定向后的 AMASS 大文件直接上传公开仓库；公开发布前应单独核对原始数据许可。
