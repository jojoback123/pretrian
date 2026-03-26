import math
import torch
from typing import Iterable


class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay

        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

        # 兼容 param_groups 风格的 lr 设置
        self.param_groups = [{"lr": lr}]

    def step(self):
        self.t += 1
        lr = self.param_groups[0]["lr"]

        with torch.no_grad():
            for p, m, v in zip(self.params, self.m, self.v):
                if p.grad is None:
                    continue
                g = p.grad

                # 一阶动量
                m.mul_(self.beta1).add_((1 - self.beta1) * g)
                # 二阶动量
                v.mul_(self.beta2).add_((1 - self.beta2) * g * g)

                # 偏差修正
                m_hat = m / (1 - self.beta1 ** self.t)
                v_hat = v / (1 - self.beta2 ** self.t)

                # Adam 更新
                p -= lr * m_hat / (torch.sqrt(v_hat) + self.eps)

                # 解耦权重衰减
                p -= lr * self.weight_decay * p

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def state_dict(self):
        return {
            "t": self.t,
            "m": [m.clone() for m in self.m],
            "v": [v.clone() for v in self.v],
        }

    def load_state_dict(self, state):
        self.t = state["t"]
        for m, m_saved in zip(self.m, state["m"]):
            m.copy_(m_saved)
        for v, v_saved in zip(self.v, state["v"]):
            v.copy_(v_saved)


def clip_gradient_norm(parameters: Iterable[torch.nn.Parameter], max_norm: float):
    """全局梯度裁剪"""
    params_with_grad = [p for p in parameters if p.grad is not None]
    if not params_with_grad:
        return 0.0

    total_norm = 0.0
    for p in params_with_grad:
        param_norm = torch.norm(p.grad.detach(), p=2)
        total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5

    if total_norm > max_norm:
        clip_coef = max_norm / (total_norm + 1e-6)
        for p in params_with_grad:
            p.grad.detach().mul_(clip_coef)

    return total_norm


def get_lr_cosine_schedule(it, max_lr, min_lr, warmup_iters, cosine_cycle_iters):
    """带 warmup 的 cosine 学习率调度"""
    if it < warmup_iters:
        return max_lr * it / warmup_iters
    if it > cosine_cycle_iters:
        return min_lr

    decay_ratio = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    coeff = 0.5 * (1 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)
