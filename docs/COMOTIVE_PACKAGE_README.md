# CoMotive 回放包

## 依赖

Linux 桌面（X11 / OpenGL）和 Python 3.10–3.12。解压后在 comotive-motion 目录下运行。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

## MuJoCo 原生回放

~~~bash
# 依次播完全部 125 条 Go2w 示范
python -m tools.interaction_generation.viewer --playlist go2w_playlist.jsonl --speed 1.0

# Go2w + Piper 默认站姿
python -m tools.interaction_generation.viewer --episode examples/go2w/bottle_floor_to_floor --home

# 瓶子搬运和横卧扶正
python -m tools.interaction_generation.viewer --episode examples/go2w/bottle_floor_to_floor --speed 1.0 --once
python -m tools.interaction_generation.viewer --episode examples/go2w/bottle_lying_to_table --speed 1.0 --once

# M1 四球捡取
python -m tools.interaction_generation.viewer --episode examples/m1_ball_collection --speed 1.0 --once
~~~

全量播放到最后一条后退出。空格暂停，Page Up / Page Down 切换样本，Home 回起点，F1 跳转抓取，U 跳转扶正，R 跳转释放。
