"""Explicit learner selection. The simulator always stays on the CPU."""

import torch


def options(parser, *, batch=64):
    parser.add_argument("--threads", type=int, default=1, help="PyTorch intra-op CPU threads")
    parser.add_argument("--minibatch", type=int, default=batch, help="Samples per gradient update")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "xpu", "directml"),
        default="cpu",
        help="Learner device. Accelerator backends are experimental and require compatible packages.",
    )


def configure(args, worlds, rollout_steps=64):
    if args.threads < 1 or args.minibatch < 2 or worlds * rollout_steps % args.minibatch:
        raise ValueError(
            "Use positive threads and a minibatch >= 2 dividing worlds * rollout steps"
        )
    torch.set_num_threads(args.threads)
    if args.device == "cpu":
        return torch.device("cpu")
    if args.device == "directml":
        try:
            import torch_directml
        except ImportError as error:
            raise ValueError(
                "DirectML requires torch-directml in a compatible environment"
            ) from error
        if not torch_directml.is_available():
            raise ValueError("DirectML unavailable")
        return torch_directml.device()
    backend = getattr(torch, args.device, None)
    if backend is None or not backend.is_available():
        raise ValueError(f"{args.device} unavailable in this PyTorch installation")
    return torch.device(args.device)
