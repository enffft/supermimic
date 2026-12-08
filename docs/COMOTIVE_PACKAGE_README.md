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
# Go2w + Piper 默认站姿
python -m tools.interaction_generation.viewer --episode examples/go2w_bottle --home

# 瓶子搬运和横卧扶正
python -m tools.interaction_generation.viewer --episode examples/go2w_bottle --speed 1.0 --once
python -m tools.interaction_generation.viewer --episode examples/go2w_lying_bottle --speed 1.0 --once

# M1 四球捡取
python -m tools.interaction_generation.viewer --episode examples/m1_ball_collection --speed 1.0 --once
~~~

空格暂停，Home 回起点，F1 跳转抓取，U 跳转扶正，R 跳转释放。
