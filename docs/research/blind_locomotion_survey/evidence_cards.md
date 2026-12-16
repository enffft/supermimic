# 重点论文证据卡

A 为深入比对，B 为专题阅读。编号对应矩阵及 BibTeX。年份取预印本首次提交年，发表渠道另列。项目或代码未核表示缺少确认，不表示未公开。实验栏记录作者报告，最后一栏为本调研判断。

## L07 · B · Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior

Gabriel B Margolis、Pulkit Agrawal · 2022 · CoRL 2022 · Go1。[论文](https://arxiv.org/pdf/2212.03238) · [项目/补充](https://gmargo11.github.io/walk-these-ways/) · [代码](https://github.com/Improbable-AI/walk-these-ways)

- **问题与方法**　能否用一个策略让操作者挑步态和姿态？把步频、相位、站宽、摆高、机体高度和俯仰等放进指令，配合接触时序奖励和自适应命令分布。
- **实验**　Go1 实机展示调整行为。表5和附图11比较平地速度跟踪奖励，移除步态约束有利于部分高速区间。
- **作者边界**　§5 明说组合高速能力和人工调节成本。
- **调研判断**　姿态可控已有强开源基线。行为多样、速度准确和自主选姿三者必须分别测。

## L08 · B · Advanced Skills by Learning Locomotion and Local Navigation End-to-End

Nikita Rudin、David Hoeller、Marko Bjelonic、Marco Hutter · 2022 · IROS 2022 · 四足。[论文](https://arxiv.org/pdf/2209.12827) · [项目/补充](https://sites.google.com/leggedrobotics.com/end-to-end-loco-navigation) · 代码未核

- **问题与方法**　避障和跨沟需要短时偏离匀速。改变目标的定义，在末段奖励到达，并向策略提供剩余时间，与连续位置及速度策略对照。
- **实验**　图4比较单位距离力矩平方，低速时速度策略较差。图6示实机上阶、跳跃等。
- **作者边界**　结论提到训练不稳定、连续路点及定位依赖。
- **调研判断**　低速代价有证据，但力矩平方不等于电池能耗。可用终点管道做进度基线。

## L09 · B · Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots

Simon Chamorro、Victor Klemm、Miguel de la Iglesia Valls、Christopher Pal、Roland Siegwart · 2024 · arXiv（未核定正式版本） · Ascento等。[论文](https://arxiv.org/pdf/2402.06143) · [项目/补充](https://youtu.be/Ec6ar8BVJh4) · 代码未核

- **问题与方法**　接触后才知道有台阶。加入地形布尔量与塑形，诱发抬腿。
- **实验**　Ascento 实机上15 cm，作者讨论借轮地抓力与逐腿上踏的不同失效。
- **作者边界**　Limitations 明示仍需地形标志，阶缘滑移与仿真接触有差异。
- **调研判断**　盲控制仍可能得到模式提示，双轮自平衡不能换算为 Go2-W 高度极限。

## L10 · B · Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots

Joonho Lee、Marko Bjelonic、Alexander Reske、Lorenz Wellhausen、Takahiro Miki、Marco Hutter · 2024 · Science Robotics 2024 · 四轮足。[论文](https://arxiv.org/pdf/2405.01792) · 项目/补充未核 · 代码未核

- **问题与方法**　长程任务中，局部路径跟随会忽略底层跟踪误差。导航图提供子目标，高层学习输出运动命令，低层协调轮腿。
- **实验**　野外统计给出平均速度1.68 m/s和机械COT 0.16。图7D及表S1对照路径跟随与学习导航。
- **作者边界**　讨论指出局部感知与重规划局限，未来可引入语义。
- **调研判断**　价值在全程效率与碰撞，均速不能还原给定指令误差。

## L11 · A · Long-Distance Real-World Navigation of the Legged-Wheeled Robot Go2-W Using Deep Reinforcement Learning

Takaaki Matsuzawa、Kiyoshi Irie、Tomoaki Yoshida、Taro Suzuki、Yoshitaka Hara、Masahiro Tomono · 2026 · arXiv（未核定正式版本） · Go2-W。[论文](https://arxiv.org/pdf/2606.21387) · 项目/补充未核 · 代码未核

- **问题与方法**　电机热限制改变可长期执行的行为。平地和粗地分别学，导航按路线切换。
- **实验**　图7给仿真平地每命令10秒均值与STD。图8以后考察坡阶。实机约2.8 km含台阶。
- **作者边界**　§7.2 未统一热抑制和通过力，人工配置切换。
- **调研判断**　同平台最直接的应用证据。不存在由这组曲线推出的实机毫米每秒需求。

## L12 · B · Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection

Xu Yang、Wei Yang、Kaibo He、Bo Yang、Yanan Sui、Yilin Mo · 2025 · IROS 2025 · 改装Go1。[论文](https://arxiv.org/pdf/2601.10723) · [项目/补充](https://sites.google.com/view/switching-wpg) · 代码未核

- **问题与方法**　固定轮侧向能力弱。预测不同增广标称步态的能耗，选步态再做学习残差。
- **实验**　图5在MuJoCo分三轴测MSE，文中无步态引导的基线侧移不稳。图6实机给轮高、支撑和功率。
- **作者边界**　未核得独立限制声明。
- **调研判断**　图6没有对应三轴实际速度曲线。支持步态耦合假说，不能判定近零阈值。

## L14 · B · C3-LoRM: Unified Multi-Skill Locomotion Control for Wheel-Legged Robots via Contrastive Command-Conditioned Low-Rank Modulation

Xing He、Jiatao Ding、Liang Hu · 2026 · arXiv（未核定正式版本） · TRON-1。[论文](https://arxiv.org/pdf/2612.11178) · 项目/补充未核 · 代码未核

- **问题与方法**　TRON-1如何共享轮行、双足和跳跃？用指令条件化低秩调制和对比约束区分技能。
- **实验**　图5–6、表III分开测1 m/s切换和周期变高，表IV真机混合及楼梯任务各5次。
- **作者边界**　真机段说明每方法仅部署一个代表训练种子。
- **调研判断**　轮态高度MSE与MoE同为0.00005，收益主要看切换。两轮平台不代表四轮侧移。

## L15 · B · PALo: Learning Posture-Aware Locomotion for Quadruped Robots

Xiangyu Miao、Jun Sun、Hang Lai、Xinpeng Di、Jiahang Cao、Yong Yu、Weinan Zhang · 2025 · arXiv（未核定正式版本） · A1。[论文](https://arxiv.org/pdf/2503.04462) · 项目/补充未核 · 代码未核

- **问题与方法**　让姿态命令独立于平面速度。六维采样，按上下楼调整俯仰分布，平地运动先验配非对称PPO。
- **实验**　图4平地仿真6–10秒深蹲与角度冲突时高度跟踪变差。图5实机九类各五次，木梯上行有一次撞阶。
- **作者边界**　正文指出冲突及硬件可行范围。
- **调研判断**　命令采样域不等于笛卡尔积可行域。需要同步记录速度损失和包络余量。

## L16 · A · LuBan: Learned-Dynamics Unrolled Backpropagation with Adversarial Natural-Gait Priors for Quadruped Locomotion

Leihong Xu、Kun Zhang、Zhaoyang Cai、Lei Zhang · 2026 · arXiv（未核定正式版本） · Qua。[论文](https://arxiv.org/pdf/2612.08572) · 项目/补充未核 · 代码未核

- **问题与方法**　从标称高度演示外推至蹲行。学习动力学展开，延迟建模，着地和地形梯度处理，IK重置及风格衰减分离高度与步态，潜变量对齐自适应模式。
- **实验**　§V及表IV–V。仿真40并行，每双模策略1200速度、1440高度、2800地形试验。移除接触梯度处理，速度有效MAE从0.189降至0.161 m/s，触地速度从1.06升到1.62 m/s。Qua硬件展示。
- **作者边界**　结论承认开环偏航漂移、盲策略缺预见，复杂地形主要靠自适应小跑。
- **调研判断**　强反例。多模式共享未验证任意侧移和变高叠加台阶。速度单项最优还可能选出冲击更高者。

## L17 · A · Walking Posture Adaptation for Legged Robot Navigation in Confined Spaces

Russell Buchanan、Tirthankar Bandyopadhyay、Marko Bjelonic、Lorenz Wellhausen、Marco Hutter、Navinda Kottege · 2019 · RA-L 2019 · Weaver。[论文](https://arxiv.org/pdf/1901.10863) · 项目/补充未核 · 代码未核

- **问题与方法**　狭缝中如何同时选路径与形状？机载多层高程，CHOMP优化式1的地图位置、航向与跨度，可变宽包围盒为碰撞代理。
- **实验**　Weaver六足通过低顶、窄口和地障，图12–14含矿道场景。
- **作者边界**　式1后明确未含俯仰和横滚，讨论姿态尺寸相互限制。
- **调研判断**　几何连续联合规划已有先例。没有直接量出四轮滚动时变高滞后。

## L18 · A · Learning to walk in confined spaces using 3D representation

Takahiro Miki、Joonho Lee、Lorenz Wellhausen、Marco Hutter · 2024 · ICRA 2024 · ANYmal-C/D。[论文](https://arxiv.org/pdf/2403.00187) · 项目/补充未核 · 代码未核

- **问题与方法**　上下同时受限时如何选姿？低层PPO接收六维目标，高层教师看球形扫描，学生看含噪体素。地面参考取五处均值。
- **实验**　图4同时改变上方与地面箱体，对比表示方法。ANYmal-C/D搭载深度或雷达，在坍塌场景实测。
- **作者边界**　结论列出动态环境和主动利用机身接触的困难。
- **调研判断**　已覆盖地面加头顶，需证明闭环响应误差带来的不可替代增量。

## L19 · A · HiPAN: Hierarchical Posture-Adaptive Navigation for Quadruped Robots in Unstructured 3D Environments

Jeil Jeong、Minsung Yoon、Seokryun Choi、Heechan Shin、Taegeun Yang、Sung-eui Yoon · 2026 · RA-L 2026 · Go1。[论文](https://arxiv.org/pdf/2604.26504) · [项目/补充](https://sgvr.kaist.ac.kr/~Jeil/project_page_HiPAN/) · 代码未核

- **问题与方法**　低顶抄近路还是绕行？深度高层输出平面运动、高度和横滚，低层学生用历史估计运动及域特征，导航结合探索和课程。
- **实验**　表IV Complex-2成功94.7±1.3%，去姿态73.1±1.6%，走廊仅98.5对98.4。图6为Go1四个场景。
- **作者边界**　结论指出透明与镜面深度失效。
- **调研判断**　姿态价值依环境变化。该消融不能分离高度、横滚与联合探索，也没有给定接触后的可恢复性校准。

## L20 · B · Robot Squid Game: Quadrupedal Locomotion for Traversing Narrow Tunnels

Amir Hossain Raj、Dibyendu Das、Xuesu Xiao · 2026 · arXiv（未核定正式版本） · 四足。[论文](https://arxiv.org/pdf/2605.13665) · 项目/补充未核 · 代码未核

- **问题与方法**　隧道截面不同导致动作冲突。程序化几何上训练专门教师，再蒸馏统一视觉学生。
- **实验**　实机每形状10次，圆形70%、带缝80%、斜三角60%，成功只需无外援走过80%。
- **作者边界**　结论明确排除不规则碎片与紧转弯网络。
- **调研判断**　净空任务有实证，完成口径比全车完整驶出宽松。

## L21 · B · CMP-IRRT*: A Perception-Assisted Height-Adaptive Planner for Quadruped Robots

Mingfan Zhao、Wendong Mao、Zhongfeng Wang · 2026 · ACML 2026 · Go2。[论文](https://arxiv.org/pdf/2610.10470) · 项目/补充未核 · [代码](https://github.com/MingfanZhao/height-adaptive-planner)

- **问题与方法**　如何避免把低矮可跨物全部当墙？顶视估计相对地面障碍高度，地图引导采样并按高度判碰。
- **实验**　表4实机二值10/10、预知高度10/10、预测18/20，两次干预，路径长度只比匹配十条。
- **作者边界**　§5静态顶视标定、深度误判、有限样本。
- **调研判断**　能缩短路径但没有证明连续控制身体高度，地图高度不能充当主动形态基线。

## L22 · B · Locomotion Policy Guided Traversability Learning using Volumetric Representations of Complex Environments

Jonas Frey、David Hoeller、Shehryar Khattak、Marco Hutter · 2022 · IROS 2022 · ANYmal。[论文](https://arxiv.org/pdf/2203.15854) · 项目/补充未核 · 代码未核

- **问题与方法**　如何使通行代价依赖控制器？在随机地形执行局部运动，按到达情况构造监督，以稀疏体素预测。
- **实验**　表II改变网络和输入的回归RMSE，林地和桌下展示规划。
- **作者边界**　结论要求估计网络与运控双重迁移，摩擦和足点质量待补。
- **调研判断**　判别式可行性是必须击败的基线。只需排序时可省下动力学建模。

## L23 · A · Learning Forward Dynamics Model and Informed Trajectory Sampler for Safe Quadruped Navigation

Yunho Kim、Chanyoung Kim、Jemin Hwangbo · 2022 · RSS 2022 · ANYmal-C。[论文](https://arxiv.org/pdf/2204.08647) · [项目/补充](https://awesomericky.github.io/projects/FDM_ITS_navigation/) · 代码未核

- **问题与方法**　如何让导航考虑底层跟踪和碰撞？给定环境与候选速度串，学习闭环轨迹和碰撞，配合有引导的采样器。
- **实验**　表II三种子点目标，指标含成功、时间和DTW。表III安全遥控。
- **作者边界**　结论把实际机器人迁移列为未来工作。
- **调研判断**　无需逐关节可微模型也能筛选指令，需同输入同预算比较。

## L24 · A · Robot-Body-Aware Traversal Risk Graph Planning for Wheeled-Legged Robots in Complex Terrain

Zhiqiao Guo、Bichi Zhang、Sören Schwertfeger · 2026 · arXiv（未核定正式版本） · Go2-W。[论文](https://arxiv.org/pdf/2608.16433) · 项目/补充未核 · [代码](https://github.com/ZhiqiaoGuo/RB-TRG)

- **问题与方法**　中心线通过但车体扫掠危险。沿有向边和转向采足迹，图状态保留前一边以计算转向代价。
- **实验**　四张扫描场景，MuJoCo端到端51.5%→68.5%。表III的170条共同合格样本横轨RMSE 0.383→0.074 m。实机展示集成。
- **作者边界**　结论限定单一形态、固定策略、几何风险，硬件无受控对比。
- **调研判断**　全任务分母和配对轨迹分母不同。低成本几何对照很强。

## L25 · A · Collision-Free Is Not Enough: Passage-Conditioned Navigation for Wheeled-Legged Robots

Wai Ka Sun、Waiyiu Pong、Bowen Wang · 2026 · arXiv（未核定正式版本） · Lynx-S10。[论文](https://arxiv.org/pdf/2611.25788) · [项目/补充](https://drive.google.com/drive/folders/11vMdNe9M40steXCGX3HvS59p3p61cHaC) · 代码未核

- **问题与方法**　绕障后从错误姿态交给楼梯技能。示教路径附入口窗口、横偏航偏门限，允许等待、回接。
- **实验**　附表18–21单独扰动交接。表21台沿航向0–5°跌倒8.9%，30°为18.4%。现场Lynx复行和接触仿真分列。
- **作者边界**　讨论将学习门区、减少误拒和自动选技能列为未来工作。
- **调研判断**　学习一个入口门限已经是作者路线。更强检验是固定入口后，出口能否恢复仍改变前一动作的选择。

## L26 · A · WAVE-Go: World-Model Navigation with Adaptive Execution for Wheel-Legged Robots

Mingyi Li、Ji Li、Zhihao Ouyang、Yage He、Börje F. Karlsson · 2026 · arXiv（未核定正式版本） · Go2-W。[论文](https://arxiv.org/pdf/2609.18193) · 项目/补充未核 · [代码](https://github.com/vigorlee/wave-go)

- **问题与方法**　环境变了还执行多久？联合预测世界和动作，用条件危险率限制前缀，观测更新可中断，姿态切换后确认再规划。
- **实验**　表I–II对比固定K=4，成功提高4个百分点，重规划降51.2%，反应p95从0.18变0.21 s。图3展示Go2-W靠站。
- **作者边界**　执行节指出动作选择率不能解释为控制频率或模型吞吐。
- **调研判断**　表I每格99次与百分比未必能反推整数，沿用作者报告。前缀风险已有先例，需区别终点支撑与后续可恢复性。

## L27 · A · ReCo: Response-Consistent Locomotion with Policy-Aware MPC for Legged Manipulation

Kuankuan Sima、Yichao Gao、Chenxi Gu、Kefan Zhao、Lin Zhao · 2026 · arXiv（未核定正式版本） · Go2-X5。[论文](https://arxiv.org/pdf/2610.01612) · 项目/补充未核 · 代码未核

- **问题与方法**　如何让上层知道底层延迟和步态波动？先将五通道响应整形成限速二阶过程，辨识闭环响应和周期残差，MPC联合求基座命令与手臂。
- **实验**　表IV仿真100次成功75对42，早停保留前缀。图8动捕八轨迹末端均值0.076 m和9.93°。
- **作者边界**　结论指出辨识增大姿态误差，整形未改善高度重复性。
- **调研判断**　极近的低阶替代。预测高度误差降低、改变高度重复性、实际净空安全是三个命题。

## L28 · A · LocoWM: High-Precision Locomotion through World-Model-Guided Residual Adaptation

Zijie Zhao、Shengqian Chen、Xiaoxu Wang、Han Jiang、Yuanheng Zhu、Dongbin Zhao · 2026 · arXiv（未核定正式版本） · Go2-W。[论文](https://arxiv.org/pdf/2609.39179) · [项目/补充](https://zhaozijie2022.github.io/locowm/) · [代码](https://github.com/zhaozijie2022/locowm)

- **问题与方法**　载物时同时追踪速度和稳定平台。基策略给候选动作，模型预测任务子状态，适配器按预测做残差，比较只看当前或重构当前的版本。
- **实验**　表1仿真桥面保留98.1%，凸起87.5%。图5实机调平，附录D另测人形。
- **作者边界**　作者限于一个主要平台和三类预先定义任务，并指出保留载荷与指令误差会冲突。
- **调研判断**　同一Go2-W已有前瞻修正。未检验反传方向是否胜过采样或简单闭环辨识。

## L30 · B · SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model

Qiayuan Liao、Yiyang Shao、Junfeng Long、Kevin Zakka、Roberto Horowitz、Pieter Abbeel、Koushil Sreenath · 2026 · CoRL 2026 · G1。[论文](https://arxiv.org/pdf/2610.28480) · [项目/补充](https://supermimic.github.io) · 代码未核

- **问题与方法**　大规模动作库能否共用动力学？在真实模拟器经验上学习转移，想象展开反传，速度编码器通过共享解码器执行。
- **实验**　图7及G.2用672个阶跃，每点4次，RL编码器在650点误差更低。附录A.8为动作库覆盖。
- **作者边界**　§6仅仿真动力学、平地、无物体，速度奖励没有更新共享解码器。
- **调研判断**　训练计算收益不能迁移为接触边缘梯度保证。比较对象是蒸馏编码器。

## L31 · A · Terrain-Grounded Imagination: A Recipe for Training Perceptive Legged Locomotion through a World Model

Matthias Heyrman、Marco Hutter · 2026 · arXiv（未核定正式版本） · G1/ANYmal-D。[论文](https://arxiv.org/pdf/2611.41771) · 项目/补充未核 · [代码](https://github.com/leggedrobotics/terrain-grounded-imagination)

- **问题与方法**　预测位置变了如何更新感知？每步在已知地形查询，预测机器人状态和接触，遇边缘按触地条件截短梯度。
- **实验**　表VI–VII触地前全梯度对自身差分0.65，截短对自身0.91，对完整目标仅0.19。全起点截短对完整0.87。表II同时报告跌倒。
- **作者边界**　§V稀有接触和冲击低估、软地与负载误差、未比强离策略及可微仿真。
- **调研判断**　差分仍在想象模型内部。对独立物理模拟器候选干预排序是另一层检验。

## L32 · B · Do Differentiable Simulators Give Better Policy Gradients?

H. J. Terry Suh、Max Simchowitz、Kaiqing Zhang、Russ Tedrake · 2022 · ICML 2022 · 数值系统。[论文](https://arxiv.org/pdf/2202.00817) · 项目/补充未核 · 代码未核

- **问题与方法**　接触处解析梯度何时更差？比较平滑目标的路径导数与零阶估计，分析不连续导致的偏差及刚性下样本方差不可靠。
- **实验**　正文接触反例与混合估计实验说明有限样本低方差可误导。
- **作者边界**　讨论指出模型与平滑假设限制。
- **调研判断**　即便动力学已知也需定义扰动尺度。不能把任意模拟器差分当唯一真导数。

## L34 · B · Steady-State Error Compensation in Reference Tracking and Disturbance Rejection Problems for Reinforcement Learning-Based Control

Daniel Weber、Maximilian Schenke、Oliver Wallscheid · 2022 · arXiv（未核定正式版本） · 电驱等。[论文](https://arxiv.org/pdf/2201.13331) · 项目/补充未核 · 代码未核

- **问题与方法**　RL怎样消除恒扰残差？让策略生成直接项及可积累的增量，积分式输出反馈与抗饱和配合。
- **实验**　图13电驱20稳态负载情形，比较DDPG和PI。
- **作者边界**　未核得一般零偏定理，作者报告限定验证情形。
- **调研判断**　被积量是策略输出。其性能不能推导未测地速下的零偏。

## L35 · B · Steady-State Error Compensation for Reinforcement Learning with Quadratic Rewards

Liyao Wang、Zishun Zheng、Yuan Lin · 2024 · arXiv（未核定正式版本） · 车辆。[论文](https://arxiv.org/pdf/2402.09075) · 项目/补充未核 · 代码未核

- **问题与方法**　二次奖励残留偏差怎么办？式7将累计误差的二次代价并入目标，对比不同代价。
- **实验**　跟车与变道仿真，表IV记录稳态误差。
- **作者边界**　未核得单列限制。
- **调研判断**　累计代价已有先例，不能由仿真结果推出对未知轮滑可调节。

## L36 · B · Robust offset-free nonlinear model predictive control for systems learned by neural nonlinear autoregressive exogenous models

Jing Xie、Fabio Bonassi、Marcello Farina、Riccardo Scattolini · 2022 · International Journal of Robust and Nonlinear Control (10.1002/rnc.6883) · 非线性系统。[论文](https://arxiv.org/pdf/2210.06801) · 项目/补充未核 · 代码未核

- **问题与方法**　模型有偏时如何保持常值参考？稳定性约束下学习NNARX，增广输出积分并做鲁棒MPC。
- **实验**　正文稳定性条件与数值热水系统。
- **作者边界**　定理对象为满足假设的系统和常值参考。
- **调研判断**　混杂接触、不可达命令和感知漂移都需另证。

## L37 · B · Two-layer adaptive trajectory tracking controller for quadruped robots on slippery terrains

Despina-Ekaterini Argiropoulos、Dimitrios Papageorgiou、Michael Maravgakis、Drosakis Drosakis、Panos Trahanias · 2023 · arXiv（未核定正式版本） · 四足。[论文](https://arxiv.org/pdf/2304.00804) · 项目/补充未核 · 代码未核

- **问题与方法**　湿滑时如何保住路径？按滑移概率调整各腿负担，必要时放慢参考演化。
- **实验**　图10–12实机周期指令0.4 Hz，对照位置与腿权重。
- **作者边界**　正文明确允许牺牲时间准确性。
- **调研判断**　已有调时思路。轮式需处理持续滚滑和出口到达时窗。

## L38 · B · Contact-Anchored Proprioceptive Odometry for Legged and Wheel-Legged Robots

Minxing Sun、Yao Mao · 2026 · arXiv（未核定正式版本） · Astrall/Go2。[论文](https://arxiv.org/pdf/2602.17393) · 项目/补充未核 · [代码](https://github.com/ShineMinxing/CAPO-LeggedRobotOdometry)

- **问题与方法**　滚动足如何参与里程计？将接触作为几何锚，结合关节和惯导，多接触为航向提供软先验。
- **实验**　三台Astrall与Go2 EDU闭环路线，表I及长程闭合数据。
- **作者边界**　Discussion明确未处理轮滑及固定力阈值。
- **调研判断**　回到起点误差小不能保证任意10秒窗口无偏。

## L39 · B · High-Precision Docking of Differential-Drive Mobile Robots Through LiDAR and Vision Collaboration

Zaide Zhang、Zheyuan Zhang · 2026 · arXiv（未核定正式版本） · 差速车。[论文](https://arxiv.org/pdf/2611.24191) · 项目/补充未核 · 代码未核

- **问题与方法**　末端需要多高底盘精度？差速车分阶段使用激光和视觉工位反馈。
- **实验**　111任务中101一次完成，平面残差RMSE 6.12 mm，P95 9.97 mm。附录近端前进速度0.012 m/s。
- **作者边界**　§E明确缺独立物理终点真值，单站点单日且重复任务相关。
- **调研判断**　证明低速命令确有用例。不能导出四足实际速度RMSE门槛。

## L86 · B · ViTAL: Vision-Based Terrain-Aware Locomotion for Legged Robots

Shamel Fahmi、Victor Barasuol、Domingo Esteban、Octavio Villarreal、Claudio Semini · 2022 · T-RO 2022 · HyQ等。[论文](https://arxiv.org/pdf/2212.01246) · 项目/补充未核 · 代码未核

- **问题与方法**　如果足点偏离计划，身体姿态能否保留替代落点？优化高度、横滚和俯仰以增加每腿安全落足选项，并结合视觉落点选择。
- **实验**　楼梯、沟及粗地对照给定足点后才调姿的策略，附录另验CNN近似安全性。
- **作者边界**　正文讨论实机状态估计问题。
- **调研判断**　已显式优化未来余量，连续滚动时可继续执行的任务集合需要另定义。

## L87 · A · Recovery-Guided Model-Based Diffusion for Safety-Critical Legged Locomotion

Lei Zheng、Shivam Sood、Mithun Vanniasinghe、Guillaume Sartoretti、Armin Lederer · 2026 · arXiv（未核定正式版本） · Go2。[论文](https://arxiv.org/pdf/2611.19775) · [项目/补充](https://zack4417.github.io/rg-mbd/) · 代码未核

- **问题与方法**　如何短视界仍保留安全后续？用固定长时域DIAL恢复器执行标注，训练终态恢复价值，配合候选保留和退火。
- **实验**　Go2仿真表3固定障碍50配对，终端筛选任务成功94%，额外逐步约束66%，空候选步4→493。
- **作者边界**　结论将不平地形和模型不确定性列为后续。
- **调研判断**　恢复价值已有直接反例。理论针对精确恢复值，学习近似和轮足出口任务需另验。
