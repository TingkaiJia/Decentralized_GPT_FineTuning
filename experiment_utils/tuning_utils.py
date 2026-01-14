import argparse
import os
import time
from pprint import pformat
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
import optim
from decentralized_opt.data_parallel import DataParallel
from decentralized_opt.communication_graph import CommunicationGraph
import decentralized_opt.log as log


def get_parser():
    parser = argparse.ArgumentParser()
    # -----------------------------------------------------------------------------
    # default config values designed to train a gpt2 (124M) on OpenWebText
    # I/O
    parser.add_argument('--out_dir', default='out-shakespeare', type=str)
    parser.add_argument('--eval_interval', default=5, type=int)
    parser.add_argument('--log_interval', default=1, type=int)
    parser.add_argument('--eval_iters', default=40, type=int)
    parser.add_argument('--eval_only', default=False, action='store_true',
                        help='if True, script exits right after the first eval')
    parser.add_argument('--always_save_checkpoint', default=False, action='store_true',
                        help='if True, always save a checkpoint after each eval')
    parser.add_argument('--init_from', default='gpt_model/gpt2_124M', type=str, help='scratch or resume or gpt2*')

    # data
    parser.add_argument('--dataset', default='shakespeare', type=str)
    parser.add_argument('--gradient_accumulation_steps', default=1, type=int,
                        help="used to simulate larger batch sizes")  # default=32
    parser.add_argument('--batch_size', default=1, type=int,
                        help="if gradient_accumulation_steps > 1, this is the micro-batch size")
    parser.add_argument('--block_size', default=1024, type=int)

    # model
    parser.add_argument('--n_layer', default=12, type=int)
    parser.add_argument('--n_head', default=12, type=int)
    parser.add_argument('--n_embd', default=768, type=int)
    parser.add_argument('--dropout', default=0., type=float, help="for pretraining 0 is good, for finetuning try 0.1+")
    parser.add_argument('--bias', default=False, action='store_true', help='do we use bias inside LayerNorm and Linear layers?')

    # DDP settings
    parser.add_argument('--backend', default='nccl', type=str, help='Distributed backend',
                        choices=['nccl', 'gloo', 'mpi'])
    parser.add_argument('--graph_type', default='er', type=str)
    parser.add_argument('--graph_params', nargs="+", type=float)
    parser.add_argument('--runs', default=1, type=int, help='Number of runs')

    # system
    parser.add_argument('--device', default='cuda', type=str)
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        print('|| using bfloat16 ||')
        parser.add_argument('--dtype', default='bfloat16', type=str)
    else:
        print('|| using float16 ||')
        parser.add_argument('--dtype', default='float16', type=str)
    parser.add_argument('--compile', default=True, action='store_true',
                        help='use PyTorch 2.0 to compile the model to be faster')
    parser.add_argument('-v', '--verbosity', default='INFO', type=str, help='Verbosity of log',
                        choices=['DEBUG', 'INFO', 'WARN'])

    # optimizer
    parser.add_argument('--optimizer', default='CHOCO_SGD', type=str, help='Optimizer')
    parser.add_argument('--learning_rate', default=3e-5, type=float, help="max learning rate")
    parser.add_argument('--max_iters', default=20, type=int, help="total number of training iterations")
    parser.add_argument('--weight_decay', default=1e-1, type=float)
    parser.add_argument('--grad_clip', default=1.0, type=float, help="clip gradients at this value, or disable if == 0.0")
    # learning rate decay settings
    parser.add_argument('--warmup_iters', default=2000, type=int, help="how many steps to warm up for")
    parser.add_argument('--lr_decay_iters', default=600000, type=int, help="should be ~= max_iters per Chinchilla")
    parser.add_argument('--min_lr', default=6e-5, type=float,
                        help="minimum learning rate, should be ~= learning_rate/10 per Chinchilla")

    # DNSGD
    parser.add_argument('--K', default=10, type=int)
    parser.add_argument('--Khat', default=10, type=int)
    # DNASA
    parser.add_argument('--alpha', default=1, type=float)

    # Training args
    # parser.add_argument('--epochs', default=1, type=int, help='Number of epochs')
    # parser.add_argument('--val_interval', default=10, type=int, help='Number of epochs')
    # parser.add_argument('--batch_size', default=100, type=int, help='Batch size per worker')
    # parser.add_argument('--val_batch_size', default=100, type=int, help='Batch size of validation')
    parser.add_argument('--lr', default=1e-3, type=float, help='Learning rate')
    # parser.add_argument('--momentum', default=0, type=float, help='Momentum')
    # parser.add_argument('--num_workers', default=0, type=int, help='Number of workers for data loader')
    # parser.add_argument('--cpu', default=False, action='store_true', help='Use CPU')
    # parser.add_argument('--deterministic', default=False, action='store_true', help='Use fixed random seed')

    # In single-GPU mode, each iteration step is trained strictly in the order of node numbers.
    # parser.add_argument('--single_gpu_sequential', default=False, action='store_true',
    #                     help='Force single GPU training sequentially across ranks')

    return parser


def parse_args(parser=None):
    if parser is None:
        parser = get_parser()

    args = parser.parse_args()

    # Load options from envs
    for name in ['MASTER_ADDR', 'MASTER_PORT']:
        setattr(args, name.lower(), os.environ[name])
    for name in ['RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'WORLD_LOCAL_SIZE', 'WORLD_NODE_RANK']:
        setattr(args, name.lower(), int(os.environ[name]))
    args.node_rank = args.world_node_rank

    return args


def init(args):
    log.set_rank(args.rank)
    if args.out_dir is not None:
        log.set_directory(args.out_dir)
    log.set_level(args.verbosity)

    # args = validate_args(args)

    log.info('Configurations:\n' + pformat(args.__dict__))

    log.info('world_size = %d, batch_size = %d, device = %s, backend = %s',
             args.world_size, args.batch_size, args.device, args.backend)

    # if args.deterministic:
    #     torch.manual_seed(args.rank)
    #     np.random.seed(args.rank)
    #     torch.backends.cudnn.deterministic = True
    #     torch.cuda.manual_seed(args.rank)

    dist.init_process_group(args.backend, world_size=args.world_size, rank=args.rank)


def wrap_model(model, args):
    graph = CommunicationGraph(args.world_size, rank=args.rank, graph_type=args.graph_type,
                               graph_params=args.graph_params)
    if args.optimizer == 'DNSGD':
        model = DataParallel(model)
        optimizer = optim.DNSGD(model, lr=args.lr, K=args.K, K_hat=args.Khat, world_size=args.world_size,
                                rank=args.rank, G=graph)
    elif args.optimizer == 'DSGD':
        model = DataParallel(model)
        optimizer = optim.DSGD(model, lr=args.lr, world_size=args.world_size, rank=args.rank, G=graph)
    elif args.optimizer == 'DSGT':
        model = DataParallel(model)
        optimizer = optim.DSGT(model, lr=args.lr, world_size=args.world_size, rank=args.rank, G=graph)
    elif args.optimizer == 'DNASA':
        model = DataParallel(model)
        optimizer = optim.DNASA(model, lr=args.lr, alpha=args.alpha, world_size=args.world_size, rank=args.rank,
                                G=graph)
    else:
        raise NotImplementedError(f"Optimizer {args.optimizer} is not implemented")

    return model, optimizer


def train(model, criterion, optimizer, train_loader, args,
          val_loader=None,
          val_train_loader=None,
          scheduler=None,
          single_gpu_sequential=False):
    # Results of the training process, loss and gradient norm for each step.
    training_res = []
    # Train results at the end of each epoch and the gradient norm of each epoch.
    train_res = []
    # Test results at the end of each epoch, validation accuracy of each epoch.
    val_res = []
    i = 0
    val_step = 0

    model.train()
    optimizer.zero_grad()

    grad_norm = validate_norm(model, val_train_loader, args)
    acc = validate_acc(model, val_loader, args)
    train_res.append([0, grad_norm])
    val_res.append([0, acc])

    for r in range(dist.get_world_size()):
        if args.rank == r:
            log.info(f"[Epoch 0 (before training)] Rank{args.rank}: "
                     f"full gradient norm = {grad_norm:.6f}"
                     f" | acc = {acc:.6f}")

        dist.barrier()

    log.set_allowed_ranks(list(range(args.world_size)))
    log.info(f"Rank{args.rank}: Begin Training")

    for epoch in range(1, args.epochs + 1):
        if args.rank == 0:
            log.info(f"Epoch {epoch} Begin")

        dist.barrier()

        for _, (data_cpu, target_cpu) in enumerate(train_loader):
            i += 1

            data = data_cpu.to(device=args.device, non_blocking=True)
            target = target_cpu.to(device=args.device, non_blocking=True)

            output = model(data)
            loss = criterion(output, target)
            loss.backward()

            _, grad = optimizer.step(i)
            optimizer.zero_grad()

            grad_norm = grad.norm(2).item() if grad is not None else 0.0
            training_res.append([i, loss.item(), grad_norm])

            if i % args.val_interval == 0:
                val_step += 1

                grad_norm = validate_norm(model, val_train_loader, args)
                acc = validate_acc(model, val_loader, args)
                train_res.append([val_step, grad_norm])
                val_res.append([val_step, acc])

        for r in range(dist.get_world_size()):
            if args.rank == r:
                log.info(f"[Epoch {epoch}] Rank{args.rank}: "
                         f"full gradient norm = {grad_norm:.6f}"
                         f" | acc = {acc:.6f}")

            dist.barrier()

        if scheduler is not None:
            log.debug('schedule.step() called')
            scheduler.step()

        if args.rank == 0:
            log.info(f"[Epoch {epoch}] Finished Training!")

    return train_res, val_res, training_res


def validate_norm(model, val_train_loader, args):
    # === Calculate the full training set gradient norm once after each epoch ===
    model.zero_grad()
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_samples = 0

    if args.rank == 0:
        log.info(f"Begin calculate full gradient norm...")

    if args.single_gpu_sequential:
        for r in range(dist.get_world_size()):
            if args.rank == r:
                total_samples = 0

                for data_cpu, target_cpu in val_train_loader:
                    data = data_cpu.to(device=args.device, non_blocking=True)
                    target = target_cpu.to(device=args.device, non_blocking=True)

                    output = model(data)
                    loss = criterion(output, target)
                    loss.backward()
                    total_samples += data.size(0)

                for p in model.parameters():
                    if p.grad is not None:
                        p.grad /= total_samples

            dist.barrier()

    else:
        for data_cpu, target_cpu in val_train_loader:
            data = data_cpu.to(device=args.device, non_blocking=True)
            target = target_cpu.to(device=args.device, non_blocking=True)

            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            total_samples += data.size(0)

        for p in model.parameters():
            if p.grad is not None:
                p.grad /= total_samples

    def get_grad_norm(input_model):
        grads = [p.grad.detach().norm() ** 2 for p in input_model.parameters() if p.grad is not None]
        if not grads: return 0.0
        grad_norm = torch.sqrt(torch.sum(torch.stack(grads))).item()
        return grad_norm

    norm = get_grad_norm(model)
    model.zero_grad()

    return norm


def validate_acc(model, val_loader, args):
    # === Validation set statistical accuracy ===
    correct, total = 0, 0

    if args.rank == 0:
        log.info(f"Begin calculate validation accuracy...")

    with torch.no_grad():
        if args.single_gpu_sequential:
            for r in range(dist.get_world_size()):
                if args.rank == r:
                    with torch.no_grad():
                        for data, target in val_loader:
                            data = data.to(args.device, non_blocking=True)
                            target = target.to(args.device, non_blocking=True)

                            output = model(data)
                            _, predicted = torch.max(output, 1)

                            correct += (predicted == target).sum().item()
                            total += target.size(0)

                        acc = correct / total

                dist.barrier()

        else:
            with torch.no_grad():
                for data, target in val_loader:
                    data = data.to(args.device, non_blocking=True)
                    target = target.to(args.device, non_blocking=True)

                    output = model(data)
                    _, predicted = torch.max(output, 1)

                    correct += (predicted == target).sum().item()
                    total += target.size(0)

            acc = correct / total

    return acc
