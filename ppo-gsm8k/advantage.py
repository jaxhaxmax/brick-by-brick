import torch


def place_terminal_reward(rewards, mask):
    last_idx = mask.sum(dim=1).long() - 1          
    sparse = torch.zeros_like(mask, dtype=torch.float32)
    row_idx = torch.arange(mask.size(0), device=mask.device)
    sparse[row_idx, last_idx] = rewards
    return sparse


def compute_gae(rewards, values, mask, gamma=0.99, lam=0.95):
    B, T = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros(B, device=rewards.device)

    for t in reversed(range(T)):
        if t == T - 1:
            next_value = torch.zeros(B, device=rewards.device)
        else:
            is_terminal = mask[:, t + 1] == 0
            next_value = torch.where(is_terminal, torch.zeros(B, device=rewards.device), values[:, t + 1])

        delta = rewards[:, t] + gamma * next_value - values[:, t]
        advantages[:, t] = delta + gamma * lam * last_advantage
        last_advantage = advantages[:, t] * mask[:, t]

    returns = advantages + values
    return advantages, returns