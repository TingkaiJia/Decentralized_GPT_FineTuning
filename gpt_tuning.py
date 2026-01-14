import math
import os
import json
import pickle
import time

import numpy as np

from decentralized_opt import log
import experiment_utils.tuning_utils as utils
import os
from contextlib import nullcontext

import torch

from gpt_model.gpt_model import GPT
torch.set_default_dtype(torch.float64)

parser = utils.get_parser()
args = utils.parse_args(parser)

# === Initialize the distributed environment ===

if 'CUDA_VISIBLE_DEVICES' in os.environ:
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    os.environ['CUDA_VISIBLE_DEVICES'] = devices[args.rank % len(devices)]
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.rank % 8)
args.device = torch.device("cuda")

rank = getattr(args, 'rank', 0)
world_size = getattr(args, 'world_size', 1)
if args.device.type == 'cuda':
    log.info(f"[Rank {args.rank}] CUDA device name: {torch.cuda.get_device_name(args.device)}")

utils.init(args)

torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda'  # for later use in torch.autocast
# note: float16 data type will automatically use a GradScaler
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[args.dtype]
# 开启混合精度，加速训练，降低显存要求
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# poor man's data loader
data_dir = os.path.join('data', args.dataset)
def get_batch(split):
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - args.block_size, (args.batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+args.block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+args.block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(args.device, non_blocking=True), y.pin_memory().to(args.device, non_blocking=True)
    else:
        x, y = x.to(args.device), y.to(args.device)
    return x, y

# attempt to derive vocab_size from the dataset
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

model_args = dict(n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, block_size=args.block_size,
                  bias=args.bias, vocab_size=None, dropout=args.dropout) # start with model_args from command line
print(f"Initializing from OpenAI GPT-2 weights: {args.init_from}")  # 初始化模型，加载 gpt2 参数
# initialize from OpenAI GPT-2 weights
override_args = dict(dropout=args.dropout)
model = GPT.from_pretrained(args.init_from, override_args)
# read off the created config params, so we can store them into checkpoint correctly
for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
    model_args[k] = getattr(model.config, k)
# crop down the model block size if desired, using model surgery
if args.block_size < model.config.block_size:
    model.crop_block_size(args.block_size)
    model_args['block_size'] = args.block_size # so that the checkpoint will have the right value
model.to(args.device)

model, optimizer = utils.wrap_model(model, args)
log.info('Model is on %s, size %d', next(model.parameters()).device, model.flat_parameters.shape[0])

# initialize a GradScaler. If enabled=False scaler is a no-op
# scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
checkpoint = None # free up memory

# compile the model
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model
    model = torch.compile(model) # requires PyTorch 2.0

# helps estimate an arbitrarily accurate loss over either split using many batches
@torch.no_grad()
def estimate_loss():
    out = {}
    # model.eval()
    with torch.no_grad():
        for split in ['train', 'val']:
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                X, Y = get_batch(split)
                with ctx:
                    logits, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()

    return out

# training loop
X, Y = get_batch('train') # fetch the very first batch
t0 = time.time()
local_iter_num = 0 # number of iterations in the lifetime of this process
raw_model = model.module
running_mfu = -1.0

training_res = []
train_res = []
val_res = []

print("!!!!!!!!!!!!!!!!!!!!!!!!!!")

# init these up here, can override if init_from='resume' (i.e. from a checkpoint)
iter_num = 0
best_val_loss = 1e9

while True:
    # evaluate the loss on train/val sets and write checkpoints
    # if iter_num % args.eval_interval == 0 and args.rank == 0:
    #     losses = estimate_loss()
    #     print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    #
    #     if losses['val'] < best_val_loss or args.always_save_checkpoint:
    #         best_val_loss = losses['val']
    #         if iter_num > 0:
    #             checkpoint = {
    #                 'model': raw_model.state_dict(),
    #                 'optimizer': optimizer.state_dict(),
    #                 'model_args': model_args,
    #                 'iter_num': iter_num,
    #                 'best_val_loss': best_val_loss,
    #             }
    #             print(f"saving checkpoint to {args.out_dir}")
    #             torch.save(checkpoint, os.path.join(args.out_dir, 'ckpt.pt'))
    # if iter_num == 0 and args.eval_only:
    #     break

    for micro_step in range(args.gradient_accumulation_steps):
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / args.gradient_accumulation_steps # scale the loss to account for gradient accumulation
        # immediately async prefetch next batch while model is doing the forward pass on the GPU
        X, Y = get_batch('train')
        # backward pass, with gradient scaling if training in fp16
        loss.backward()
    # clip the gradient
    if args.grad_clip != 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

    _, grad = optimizer.step(iter_num)
    optimizer.zero_grad()

    grad_norm = grad.norm(2).item() if grad is not None else 0.0
    training_res.append([iter_num, loss.item(), grad_norm])

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % args.log_interval == 0 and args.rank == 0:
        # get loss as float. note: this is a CPU-GPU sync point
        # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
        lossf = loss.item() * args.gradient_accumulation_steps
        # if local_iter_num >= 5: # let the training loop settle a bit
        #     mfu = raw_model.estimate_mfu(args.batch_size * args.gradient_accumulation_steps, dt)
        #     running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, "
              # f"mfu {running_mfu*100:.2f}%"
              )

    iter_num += 1
    local_iter_num += 1

    # termination conditions
    if iter_num > args.max_iters:
        break
