import os
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

results_root = "results"
output_dir = os.path.join(results_root, "comparison_curves")
os.makedirs(output_dir, exist_ok=True)

optimizers = ["DNSGD", "DSGD", "DSGT", "DNASA"]
sample_interval = 5
markers = ['o', 's', '^', 'D', 'v', '*', 'P', 'X']
colors = plt.cm.tab10.colors
smooth_window = 5  # 移动平均窗口

def moving_average(y, window):
    y = np.array(y)
    if len(y) < window:
        return y
    cumsum = np.cumsum(np.insert(y, 0, 0))
    return (cumsum[window:] - cumsum[:-window]) / window

all_data = {}  # 保存 train_grad 和 val_acc
dns_epochs = None  # DNSGD 的 epoch 数

# 读取数据
for opt in optimizers:
    opt_root = os.path.join(results_root, opt)
    if not os.path.exists(opt_root):
        continue

    opt_dirs = [os.path.join(opt_root, d) for d in os.listdir(opt_root) if os.path.isdir(os.path.join(opt_root, d))]
    if not opt_dirs:
        continue

    train_res, val_res = [], []

    # 收集 rank 数据
    for d in opt_dirs:
        rank_dirs = [os.path.join(d, rd) for rd in os.listdir(d) if rd.startswith("rank_")]
        for rank_dir in rank_dirs:
            file_path = os.path.join(rank_dir, "train_val_results.json")
            if not os.path.exists(file_path):
                continue
            with open(file_path, "r") as f:
                data = json.load(f)
            train_res.extend(data.get("train", []))
            val_res.extend(data.get("val", []))

    if not train_res or not val_res:
        continue

    # 聚合每个 epoch
    train_epoch_dict = {}
    val_epoch_dict = {}
    for epoch, grad_norm in train_res:
        train_epoch_dict.setdefault(epoch, []).append(grad_norm)
    for epoch, acc in val_res:
        val_epoch_dict.setdefault(epoch, []).append(acc)

    train_epochs = sorted(train_epoch_dict.keys())
    avg_train_grad = [sum(train_epoch_dict[ep])/len(train_epoch_dict[ep]) for ep in train_epochs]

    val_epochs = sorted(val_epoch_dict.keys())
    avg_val_acc = [sum(val_epoch_dict[ep])/len(val_epoch_dict[ep]) for ep in val_epochs]

    # 保存到 all_data
    all_data[opt] = {
        "train_grad": avg_train_grad,
        "val_acc": avg_val_acc
    }

    if opt == "DNSGD":
        dns_epochs = len(avg_train_grad)  # 记录 DNSGD 的 epoch 数

# 截断所有算法到 DNSGD 的 epoch 数
if dns_epochs is not None:
    for opt in all_data:
        all_data[opt]["train_grad"] = all_data[opt]["train_grad"][:dns_epochs]
        all_data[opt]["val_acc"] = all_data[opt]["val_acc"][:dns_epochs]

from matplotlib.ticker import ScalarFormatter

# ==== 绘图 Train Grad Norm & Val Acc（横轴为 Step，自然整万刻度，带 marker） ====
step_max = 168960
sample_interval = 5
tick_interval = 30000  # 每隔 20000 一个刻度
natural_ticks = np.arange(0, step_max + 1, tick_interval)

for metric in ["train_grad", "val_acc"]:
    fig, ax = plt.subplots(figsize=(6,4))
    for i, (opt, data) in enumerate(all_data.items()):
        y = data[metric]
        steps_axis = np.linspace(0, step_max, len(y))  # 映射到 0~168960

        # 指定固定颜色
        if opt == "DNSGD":
            color = "red"
        elif opt == "DNASA":
            color = "blue"
        elif opt == "DSGT":
            color = "green"
        else:
            color = "orange"

        # 绘制曲线
        ax.plot(steps_axis, y, color=color, linewidth=1)

        # 每隔 sample_interval 绘制 marker（颜色保持一致）
        marker_indices = np.arange(0, len(y), sample_interval)
        ax.plot(
            steps_axis[marker_indices],
            np.array(y)[marker_indices],
            marker=markers[i % len(markers)],
            markersize=5,
            linestyle='None',
            color=color
        )

    # 设置自然刻度
    ax.set_xticks(natural_ticks)

    # 使用科学计数法 10^4
    ax.ticklabel_format(style="sci", axis="x", scilimits=(4,4))
    ax.xaxis.get_offset_text().set_fontsize(12)  # 调整右上角 ×10^4 的字体大小

    # 自定义图例（颜色保持一致）
    legend_elements = []
    for i, opt in enumerate(all_data.keys()):
        if opt == "DNSGD":
            color = "red"
        elif opt == "DNASA":
            color = "blue"
        elif opt == "DSGT":
            color = "green"
        else:
            color = "orange"

        legend_elements.append(
            Line2D([0],[0], color=color, lw=1, marker=markers[i % len(markers)],
                   markersize=5, label=opt)
        )

    ax.set_xlabel("Sample Complexity", fontsize=14)
    ax.set_ylabel("Gradient Norm" if metric=="train_grad" else "Test Accuracy", fontsize=14)
    ax.grid(True)
    ax.legend(handles=legend_elements, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{metric}_vs_steps.pdf"), dpi=300)
    plt.close()

print("✅ Train Grad Norm 和 Val Acc 曲线（点和线颜色保持一致，Step 横轴自然整万刻度，×10^4 标记）已保存")


