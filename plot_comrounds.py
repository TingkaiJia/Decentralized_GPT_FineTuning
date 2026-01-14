import os
import json
import matplotlib.pyplot as plt

results_root = "results"
os.makedirs(results_root, exist_ok=True)
output_dir = os.path.join(results_root, "comparison_curves")
os.makedirs(output_dir, exist_ok=True)

optimizers = ["DNSGD", "DSGD", "DSGT", "DNASA"]
steps_per_comm = {
    "DNSGD": 4,   # K=2
    "DSGD": 1,
    "DSGT": 2,
    "DNASA": 3
}

all_data = {}
training_data = {}   # 保存 step-level 数据（换算成 comm round）
min_comm_train = float("inf")
min_comm_val = float("inf")

for opt in optimizers:
    opt_root = os.path.join(results_root, opt)
    if not os.path.exists(opt_root):
        continue

    opt_dirs = [os.path.join(opt_root, d) for d in os.listdir(opt_root) if os.path.isdir(os.path.join(opt_root, d))]
    if not opt_dirs:
        continue

    train_res = []
    val_res = []
    training_res = []

    # 收集所有 rank 的数据
    for d in opt_dirs:
        rank_dirs = [os.path.join(d, rd) for rd in os.listdir(d) if rd.startswith("rank_")]
        for rank_dir in rank_dirs:
            file_path = os.path.join(rank_dir, "train_val_results.json")
            if not os.path.exists(file_path):
                continue
            with open(file_path, "r") as f:
                data = json.load(f)

            # data["train"], data["val"], data["training"]
            train_res.extend(data.get("train", []))
            val_res.extend(data.get("val", []))
            training_res.extend(data.get("training", []))

    if not train_res or not val_res:
        continue

    # === 按 epoch 聚合 train/val ===
    train_epoch_dict = {}
    val_epoch_dict = {}

    for epoch, grad_norm in train_res:
        train_epoch_dict.setdefault(epoch, []).append(grad_norm)

    for epoch, acc in val_res:
        val_epoch_dict.setdefault(epoch, []).append(acc)

    train_epochs = sorted(train_epoch_dict.keys())
    avg_train_grad = [sum(train_epoch_dict[ep]) / len(train_epoch_dict[ep]) for ep in train_epochs]

    val_epochs = sorted(val_epoch_dict.keys())
    avg_val_acc = [sum(val_epoch_dict[ep]) / len(val_epoch_dict[ep]) for ep in val_epochs]

    # === 展开成通信轮 ===
    expanded_train_grad = []
    expanded_comm_train = []
    for grad in avg_train_grad:
        for _ in range(steps_per_comm[opt]):
            expanded_train_grad.append(grad)
            expanded_comm_train.append(len(expanded_comm_train))

    expanded_val_acc = []
    expanded_comm_val = []
    for acc in avg_val_acc:
        for _ in range(steps_per_comm[opt]):
            expanded_val_acc.append(acc)
            expanded_comm_val.append(len(expanded_comm_val))

    all_data[opt] = {
        "train_grad": expanded_train_grad,
        "comm_train": expanded_comm_train,
        "val_acc": expanded_val_acc,
        "comm_val": expanded_comm_val
    }

    min_comm_train = min(min_comm_train, len(expanded_comm_train))
    min_comm_val = min(min_comm_val, len(expanded_comm_val))

    # === 保存 step-level 训练结果（换算成通信轮） ===
    if training_res:
        step_dict = {}
        for step, loss, grad_norm in training_res:
            if step not in step_dict:
                step_dict[step] = {"loss": [], "grad": []}
            step_dict[step]["loss"].append(loss)
            step_dict[step]["grad"].append(grad_norm)

        steps = sorted(step_dict.keys())
        avg_loss = [sum(step_dict[s]["loss"]) / len(step_dict[s]["loss"]) for s in steps]
        avg_grad = [sum(step_dict[s]["grad"]) / len(step_dict[s]["grad"]) for s in steps]

        # === 根据 steps_per_comm 填充，保证 step 对齐 ===
        expanded_steps = []
        expanded_loss = []
        expanded_grad = []

        for i, s in enumerate(steps):
            repeat = steps_per_comm[opt]  # 当前算法每个点对应多少 step
            for _ in range(repeat):
                expanded_steps.append(len(expanded_steps))  # 统一的 step 轴
                expanded_loss.append(avg_loss[i])
                expanded_grad.append(avg_grad[i])

        training_data[opt] = {
            "steps": expanded_steps,
            "loss": expanded_loss,
            "grad_norm": expanded_grad
        }

# ==== 截断所有算法到最小通信轮长度 ====
for opt in all_data:
    all_data[opt]["train_grad"] = all_data[opt]["train_grad"][:min_comm_train]
    all_data[opt]["comm_train"] = all_data[opt]["comm_train"][:min_comm_train]
    all_data[opt]["val_acc"] = all_data[opt]["val_acc"][:min_comm_val]
    all_data[opt]["comm_val"] = all_data[opt]["comm_val"][:min_comm_val]

# === 绘制 2x2 子图 ===
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Train Gradient Norm vs Communication Rounds
# for opt, data in all_data.items():
#     axes[0, 0].plot(data["comm_train"], data["train_grad"], label=opt)
# axes[0, 0].set_xlabel("Communication Rounds")
# axes[0, 0].set_ylabel("Train Grad Norm")
# axes[0, 0].set_title("Train Gradient Norm vs Communication Rounds")
# axes[0, 0].grid(True)
# axes[0, 0].legend()
# axes[0, 0].set_ylim(0, 40)

# # Validation Accuracy vs Communication Rounds
# for opt, data in all_data.items():
#     axes[0, 1].plot(data["comm_val"], data["val_acc"], label=opt)
# axes[0, 1].set_xlabel("Communication Rounds")
# axes[0, 1].set_ylabel("Validation Accuracy")
# axes[0, 1].set_title("Validation Accuracy vs Communication Rounds")
# axes[0, 1].grid(True)
# axes[0, 1].legend()

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os

sample_interval = 5  # 每隔几个点显示一个 marker
markers = ['o', 's', '^', 'D', 'v', '*', 'P', 'X']  # 不同算法点形状
colors = plt.cm.tab10.colors  # 选择 10 种颜色

max_step = 2640  # 横轴最大训练步数

# 固定算法颜色
opt_colors = {
    "DNSGD": "red",
    "DNASA": "blue",
    "DSGT": "green",
    "DSGD": "orange"
}

# ==== Train Gradient Norm vs Training Steps ====
fig, ax = plt.subplots(figsize=(6, 4))

for i, (opt, data) in enumerate(all_data.items()):
    color = opt_colors.get(opt, "black")  # 默认黑色，防止新算法漏掉
    marker = markers[i % len(markers)]

    # 过滤重复点
    filtered_comm = []
    filtered_grad = []
    last_grad = None
    for c, g in zip(data["comm_train"], data["train_grad"]):
        if g != last_grad:
            filtered_comm.append(c)
            filtered_grad.append(g)
            last_grad = g

    # 映射通信轮到训练步
    steps_axis = [c / max(filtered_comm) * max_step for c in filtered_comm]

    # 绘制完整曲线（不显示 marker）
    ax.plot(steps_axis, filtered_grad, color=color, linewidth=1, linestyle='-')

    # 绘制稀疏点
    ax.plot(
        [steps_axis[j] for j in range(0, len(steps_axis), sample_interval)],
        [filtered_grad[j] for j in range(0, len(filtered_grad), sample_interval)],
        marker=marker, markersize=5, linestyle='None', color=color
    )

# 自定义图例
legend_elements = [
    Line2D([0], [0], color=opt_colors.get(opt, "black"), lw=1, marker=markers[i % len(markers)],
           markersize=5, label=opt)
    for i, opt in enumerate(all_data.keys())
]

ax.set_xlabel("Communication Rounds", fontsize=14)
ax.set_ylabel("Gradient Norm", fontsize=14)
ax.grid(True)
ax.legend(handles=legend_elements, fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "train_grad_vs_steps.pdf"), dpi=300)
plt.close()


# ==== Validation Accuracy vs Training Steps ====
fig, ax = plt.subplots(figsize=(6, 4))

for i, (opt, data) in enumerate(all_data.items()):
    color = opt_colors.get(opt, "black")
    marker = markers[i % len(markers)]

    # 过滤重复点
    filtered_comm = []
    filtered_val = []
    last_val = None
    for c, v in zip(data["comm_val"], data["val_acc"]):
        if v != last_val:
            filtered_comm.append(c)
            filtered_val.append(v)
            last_val = v

    # 映射通信轮到训练步
    steps_axis = [c / max(filtered_comm) * max_step for c in filtered_comm]

    # 绘制完整曲线（不显示 marker）
    ax.plot(steps_axis, filtered_val, color=color, linewidth=1, linestyle='-')

    # 绘制稀疏 marker
    ax.plot(
        [steps_axis[j] for j in range(0, len(steps_axis), sample_interval)],
        [filtered_val[j] for j in range(0, len(filtered_val), sample_interval)],
        marker=marker, markersize=5, linestyle='None', color=color
    )

# 自定义图例
legend_elements = [
    Line2D([0], [0], color=opt_colors.get(opt, "black"), lw=1, marker=markers[i % len(markers)],
           markersize=5, label=opt)
    for i, opt in enumerate(all_data.keys())
]

ax.set_xlabel("Communication Rounds", fontsize=14)
ax.set_ylabel("Test Accuracy", fontsize=14)
ax.grid(True)
ax.legend(handles=legend_elements, fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "val_acc_vs_steps.pdf"), dpi=300)
plt.close()

