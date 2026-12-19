import torch


def compute_ppo_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    new_values: torch.Tensor,
    mask: torch.Tensor,
    entropy: torch.Tensor = None,
    ref_log_probs: torch.Tensor = None,
    clip_epsilon: float = 0.2,
    value_coef: float = 0.5,
    beta: float = 0.0,
    entropy_coef: float = 0.0,
    entropy_target: float = 0.5,
):
    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantages
    policy_loss_per_token = -torch.min(surr1, surr2)

    value_loss_per_token = (new_values - returns) ** 2

    total_loss_per_token = policy_loss_per_token + value_coef * value_loss_per_token

    denom = mask.sum()
    kl_mean = torch.zeros((), device=new_log_probs.device)
    if ref_log_probs is not None:
        delta = ref_log_probs - new_log_probs
        kl = torch.exp(delta) - delta - 1.0          # k3 estimator
        total_loss_per_token = total_loss_per_token + beta * kl
        kl_mean = (kl.detach() * mask).sum() / denom

    entropy_mean = torch.zeros((), device=new_log_probs.device)
    if entropy is not None:
        excess = torch.clamp(entropy - entropy_target, min=0.0)   # only penalize overshoot
        total_loss_per_token = total_loss_per_token + entropy_coef * excess
        entropy_mean = (entropy.detach() * mask).sum() / denom

    total_loss = (total_loss_per_token * mask).sum() / denom
    value_loss_mean = (value_loss_per_token.detach() * mask).sum() / denom

    stats = {
        "value_loss": value_loss_mean.item(),
        "kl": kl_mean.item(),
        "entropy": entropy_mean.item(),
    }
    return total_loss, stats