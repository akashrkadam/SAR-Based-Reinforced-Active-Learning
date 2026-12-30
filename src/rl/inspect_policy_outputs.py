import numpy as np
import torch

from src.rl.rl_agent import PPOAgent


FEATURE_NAMES = [
    "prob_cargo",
    "prob_fishing",
    "prob_tanker",
    "prediction_entropy",
    "resnet18_diversity",
    "msssim_diversity",
    "same_vessel_history",
]


def main():

    print("=" * 65)
    print("TRAINED PPO POLICY DIAGNOSTICS")
    print("=" * 65)

    
    # Load trained policy

    agent = PPOAgent(state_dim=7)

    agent.load(
    "outputs/rl_entropy_fixed/checkpoints/ppo_latest.pt"
    )

    agent.policy.eval()

    
    # Load initial normalized candidate states

    states = np.load(
        "outputs/ral/states/candidate_states_normalized.npy"
    )

    if states.ndim != 2 or states.shape[1] != 7:
        raise ValueError(
            f"Unexpected state shape: {states.shape}"
        )

    print("\nCandidate state shape:", states.shape)

    states_tensor = torch.as_tensor(
        states,
        dtype=torch.float32,
        device=agent.device,
    )

    
    # Analyze input features
    

    print("\nFEATURE DISTRIBUTIONS")
    print("-" * 65)

    for index, name in enumerate(FEATURE_NAMES):

        values = states[:, index]

        print(
            f"{name:25s}"
            f" Mean={values.mean():.6f}"
            f" Std={values.std():.6f}"
            f" Min={values.min():.6f}"
            f" Max={values.max():.6f}"
        )

    
    # Inspect raw actor logits
    

    with torch.no_grad():

        logits, value = agent.policy(
            states_tensor
        )

        probabilities = torch.softmax(
            logits,
            dim=0,
        )

    logits_np = logits.cpu().numpy()
    probabilities_np = probabilities.cpu().numpy()

    print("\nRAW ACTOR LOGITS")
    print("-" * 65)

    print("Mean:", logits_np.mean())
    print("Std:", logits_np.std())
    print("Min:", logits_np.min())
    print("Max:", logits_np.max())
    print("Range:", np.ptp(logits_np))

    
    # Probability diagnostics
    

    entropy = -torch.sum(
        probabilities
        * torch.log(probabilities + 1e-12)
    )

    normalized_entropy = (
        entropy.item() / np.log(len(probabilities))
    )

    print("\nPOLICY DISTRIBUTION")
    print("-" * 65)

    print("Uniform probability:", 1 / len(states))
    print("Probability std:", probabilities_np.std())
    print("Maximum probability:", probabilities_np.max())
    print("Minimum probability:", probabilities_np.min())
    print("Normalized entropy:", normalized_entropy)

    print("\nTOP 10 CANDIDATES")
    print("-" * 65)

    top_indices = np.argsort(
        -probabilities_np
    )[:10]

    for rank, index in enumerate(top_indices, start=1):

        print(
            f"{rank:2d}. Candidate {index:3d}"
            f" | Logit={logits_np[index]:.6f}"
            f" | Probability={probabilities_np[index]:.8f}"
        )

    print("\nCritic value:", value.item())

    print("\nDiagnostics completed.")


if __name__ == "__main__":
    main()