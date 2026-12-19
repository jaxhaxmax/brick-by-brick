def compute_gae(rewards: torch.Tensor, values: torch.Tensor, gamma: float = 0.99, lam: float = 0.95):
    """
    rewards: [B, T]  — reward at each timestep (often 0 everywhere except last token)
    values:  [B, T]  — critic's value prediction at each timestep
    returns: advantages [B, T], returns [B, T]  (returns = advantages + values, used for value loss)
    """
    B, T = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros(B)

    for t in reversed(range(T)):
        if t == T - 1:
            next_value = torch.zeros(B)   # nothing exists after the last timestep
        else:
            next_value = values[:, t + 1]

        delta = rewards[:, t] + gamma * next_value - values[:, t]
        advantages[:, t] = delta + gamma * lam * last_advantage
        last_advantage = advantages[:, t]

    returns = advantages + values
    return advantages, returns