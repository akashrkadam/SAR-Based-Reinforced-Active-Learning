
import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    """
    Lightweight Actor-Critic network for SAR candidate acquisition.

    Input:
        states: [N, state_dim]

    Outputs:
        logits: [N]       - one acquisition logit per candidate
        value:  scalar    - estimated value of the candidate pool
    """

    def __init__(
        self,
        state_dim=7,
        hidden_dim=64,
    ):
        super().__init__()

        if state_dim <= 0 or hidden_dim <= 0:
            raise ValueError("Network dimensions must be positive.")

        # Shared candidate feature encoder.
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Actor: candidate-specific acquisition logits.
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        # Critic: pooled representation of the candidate pool.
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, states):
        """
        Args:
            states: Tensor [N, state_dim]

        Returns:
            logits: Tensor [N]
            value: Tensor scalar
        """

        if states.ndim != 2:
            raise ValueError(
                "States must have shape [N, state_dim]."
            )

        if states.shape[0] == 0:
            raise ValueError("Candidate state cannot be empty.")

        if not torch.isfinite(states).all():
            raise ValueError("States contain NaN or Inf.")

        # Encode each candidate independently.
        features = self.encoder(states)

        # Candidate acquisition scores.
        logits = self.actor(features).squeeze(-1)

        # Pool candidate representations for the Critic.
        mean_features = features.mean(dim=0)
        max_features = features.max(dim=0).values

        pooled_features = torch.cat(
            [mean_features, max_features],
            dim=0,
        )

        value = self.critic(pooled_features).squeeze(-1)

        return logits, value
