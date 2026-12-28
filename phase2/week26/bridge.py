"""Differentiate verl's token objective on CPU, then pass dL/dlogq to MLX."""

from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict
from verl.trainer.distillation.fsdp.losses import compute_forward_kl_topk
from verl.trainer.distillation.losses import distillation_loss
from verl.workers.config import DistillationLossConfig


def signal(q, p, ids, prefix, reply, settings):
    student = torch.tensor(q, dtype=torch.float32, requires_grad=True)
    teacher = torch.tensor(p, dtype=torch.float32)
    length = len(reply)
    start = len(prefix) - 1
    n = start + length + 1

    def pack(values):
        z = values.new_zeros
        return torch.cat(
            [z((start, *values.shape[1:])), values, z((1, *values.shape[1:]))]
        )

    cfg = SimpleNamespace(distillation_loss=DistillationLossConfig(**settings))
    actor = SimpleNamespace(
        loss_agg_mode="token-mean", global_batch_info={}, loss_scale_factor=None
    )
    data = TensorDict(
        dict(
            prompts=torch.tensor([prefix]),
            responses=torch.tensor([reply]),
            attention_mask=torch.ones((1, n), dtype=torch.long),
            response_mask=torch.ones((1, length), dtype=torch.bool),
            dp_size=1,
            global_batch_size=1,
            batch_num_tokens=length,
        ),
        batch_size=[],
    )
    if settings["use_policy_gradient"]:
        data["teacher_logprobs"] = pack(teacher)
        data["old_log_probs"] = student.detach().T
        output = dict(log_probs=pack(student[:, 0]))
        gap = student.detach() - teacher
        expected = gap.mean()
        grad = gap / length
        negative = 0
    else:

        def nested(x):
            return torch.nested.nested_tensor([pack(x)], layout=torch.jagged)

        parts = compute_forward_kl_topk(
            None,
            nested(teacher),
            nested(torch.tensor(ids)),
            cfg,
            "thd",
            student_topk_log_probs=pack(student).unsqueeze(0),
        )
        output = {k: v.squeeze(0) for k, v in parts.items()}
        raw = (teacher.exp() * (teacher - student.detach())).sum(-1)
        expected = raw.clamp_min(0).mean()
        negative = int((raw < 0).sum())
        grad = -teacher.exp() * (raw[:, None] >= 0) / length
    value, _ = distillation_loss(actor, cfg, output, data)
    value.backward()
    delta = (student.grad - grad).abs().max().item()
    if (
        not np.isfinite(delta)
        or delta > 1e-6
        or not torch.isclose(value, expected, atol=1e-6)
    ):
        raise RuntimeError("Unexpected verl loss or derivative")
    return value.item(), student.grad.numpy(), delta, negative
