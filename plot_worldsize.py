import os
import json
import matplotlib.pyplot as plt
import re

results_root = "results"
os.makedirs(results_root, exist_ok=True)
output_dir = os.path.join(results_root, "worldsize_curves")
os.makedirs(output_dir, exist_ok=True)

optimizer = "DNSGD/world_size"  # 只画 DNSGD
all_data = {}

# 每个 world size 对应的 steps_per_epoch
steps_per_epoch = {
    10: 24,
    8: 30,
    6: 40,
    4: 59,
    2: 118
}

opt_root = os.path.join(results_root, optimizer)
if os.path.exists(opt_root):
    opt_dirs = [os.path.join(opt_root, d) for d in os.listdir(opt_root) if os.path.isdir(os.path.join(opt_root, d))]

    for d in opt_dirs:
        # === 从目录名里解析 world_size ===
        m = re.search(r"(\d+)_agents", os.path.basename(d))
        if not m:
            continue
        world_size = int(m.group(1))
        if world_size not in steps_per_epoch:
            continue

        train_res = []
        val_res = []

        rank_dirs = [os.path.join(d, rd) for rd in os.listdir(d) if rd.startswith("rank_")]
        for rank_dir in rank_dirs:
            file_path = os.path.join(rank_dir, "train_val_results.json")
            if not os.path.exists(file_path):
                continue
            with open(file_path, "r") as f:
                data = json.load(f)

            train_res.extend(data.get("train", []))  # [(epoch, grad_norm)]
            val_res.extend(data.get("val", []))  # [(epoch, acc)]

        if not train_res or not val_res:
            continue

        # === 聚合 ===
        train_epoch_dict = {}
        val_epoch_dict = {}

        for epoch, grad_norm in train_res:
            step = epoch * steps_per_epoch[world_size]  # 转换成 steps
            train_epoch_dict.setdefault(step, []).append(grad_norm)

        for epoch, acc in val_res:
            step = epoch * steps_per_epoch[world_size]  # 转换成 steps
            val_epoch_dict.setdefault(step, []).append(acc)

        train_steps = sorted(train_epoch_dict.keys())
        avg_train_grad = [sum(train_epoch_dict[st]) / len(train_epoch_dict[st]) for st in train_steps]

        val_steps = sorted(val_epoch_dict.keys())
        avg_val_acc = [sum(val_epoch_dict[st]) / len(val_epoch_dict[st]) for st in val_steps]

        all_data[world_size] = {
            "train_steps": train_steps,
            "avg_train_grad": avg_train_grad,
            "val_steps": val_steps,
            "avg_val_acc": avg_val_acc
        }

        # === 聚合完成后 ===
        # 找到所有 world size 的最小 steps
        min_train_step = min(min(data["train_steps"]) if data["train_steps"] else float("inf")
                             for data in all_data.values())
        max_train_step = min(max(data["train_steps"]) if data["train_steps"] else float("inf")
                             for data in all_data.values())

        min_val_step = min(min(data["val_steps"]) if data["val_steps"] else float("inf")
                           for data in all_data.values())
        max_val_step = min(max(data["val_steps"]) if data["val_steps"] else float("inf")
                           for data in all_data.values())

        # 截断到所有曲线的最短长度
        for ws, data in all_data.items():
            data["train_steps"], data["avg_train_grad"] = zip(*[
                (st, val) for st, val in zip(data["train_steps"], data["avg_train_grad"])
                if st <= max_train_step
            ])
            data["val_steps"], data["avg_val_acc"] = zip(*[
                (st, val) for st, val in zip(data["val_steps"], data["avg_val_acc"])
                if st <= max_val_step
            ])

# === 绘图 ===
plt.figure(figsize=(12, 5))

# 左图：Train Gradient Norm
plt.subplot(1, 2, 1)
for ws, data in sorted(all_data.items()):
    plt.plot(data["train_steps"], data["avg_train_grad"], label=f"DNSGD {ws} agents")
plt.xlabel("Steps")
plt.ylabel("Gradient Norm")
plt.title("Train Gradient Norm vs Steps")
plt.legend()

# 右图：Validation Accuracy
plt.subplot(1, 2, 2)
for ws, data in sorted(all_data.items()):
    plt.plot(data["val_steps"], data["avg_val_acc"], label=f"DNSGD {ws} agents")
plt.xlabel("Steps")
plt.ylabel("Validation Accuracy")
plt.title("Validation Accuracy vs Steps")
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"DNSGD_diff_nodes.png"))
plt.close()
