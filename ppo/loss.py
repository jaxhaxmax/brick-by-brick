def compute_ppo_loss(
    new_log_probs: torch.Tensor,      # [B, T]
    old_log_probs: torch.Tensor,      # [B, T]
    ref_log_probs: torch.Tensor,      # [B, T]
    advantages: torch.Tensor,         # [B, T]
    returns: torch.Tensor,            # [B, T]
    value_preds: torch.Tensor,        # [B, T]
    response_mask: torch.Tensor,      # [B, T]
    clip_eps: float = 0.2,
    value_coef: float = 0.5,
    kl_coef: float = 0.1,
):
    ratio=torch.exp(new_log_probs-old_log_probs)
    surr1=ratio*advantages
    surr2=torch.clamp(ratio,1-clip_eps,1+clip_eps)*advantages
    policy_loss_per_token=-torch.min(surr1,surr2)
    value_loss_per_token=(value_preds-returns)**2
    kl_per_token=new_log_probs-ref_log_probs
    total_loss_per_token=policy_loss_per_token+value_coef*value_loss_per_token+kl_coef*kl_per_token
    total_loss=(total_loss_per_token*response_mask).sum()/response_mask.sum()
    return total_loss
