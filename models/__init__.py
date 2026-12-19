# 只选「用哪一个模型文件」。不要在这里关超图。
# 超图 / 时序 / 回复：config 里 use_speaker / use_dialogue / use_temporal / use_reply = 0 或 1
# SCRF 不改这里：main_graph.build_model 读 fusion_mode=scrf 时再加载 model_graph_5_2_scrf。

# from .model_graph_5_2 import HeterogeneousStanceTracerV5
from .model_graph_5_2_rd import HeterogeneousStanceTracerV5RD as HeterogeneousStanceTracerV5
# from .model_graph_5_1 import HeterogeneousStanceTracerV5
