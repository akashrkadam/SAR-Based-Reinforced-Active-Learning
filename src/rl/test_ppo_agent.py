
import numpy as np
import torch

from src.rl.rl_agent import PPOAgent


def main():

    np.random.seed(42)
    torch.manual_seed(42)

    agent = PPOAgent(
        state_dim=7,
        hidden_dim=64,
        learning_rate=3e-4,
    )

    # Simulate 40 candidates belonging to 30 vessels.
    states = np.random.rand(40, 7).astype(np.float32)

    mmsi = [
        f"VESSEL_{i // 2:03d}"
        for i in range(40)
    ]

    observation = {
        "states": states,
        "image_ids": [
            f"SHIP_{i:03d}" for i in range(40)
        ],
        "mmsi": mmsi,
    }

    
    # Test batch selection
    

    action = agent.select_batch(
        observation,
        batch_size=16,
    )

    selected_ids = action["selected_image_ids"]
    selected_mmsi = action["selected_mmsi"]

    assert len(selected_ids) == 16
    assert len(set(selected_ids)) == 16
    assert len(set(selected_mmsi)) == 16

    print("\nBatch selection: PASS")
    print("Selected candidates:", len(selected_ids))
    print("Unique vessels:", len(set(selected_mmsi)))
    print("Joint log probability:", action["log_probability"])
    print("Critic value:", action["value"])

    
    # Test action probability reconstruction
    

    log_prob, value, entropy = agent.evaluate_batch_action(
        states=action["states"],
        mmsi=action["mmsi"],
        selected_indices=action["selected_indices"],
    )

    assert np.isclose(
        log_prob.item(),
        action["log_probability"],
        atol=1e-5,
    )

    assert np.isfinite(value.item())
    assert np.isfinite(entropy.item())

    print("\nProbability reconstruction: PASS")

    
    # Test PPO update with synthetic transitions
    

    transitions = []

    for reward in [0.02, 0.03]:

        sampled_action = agent.select_batch(
            observation,
            batch_size=16,
        )

        transitions.append({
            "states": sampled_action["states"],
            "mmsi": sampled_action["mmsi"],
            "selected_indices": sampled_action[
                "selected_indices"
            ],
            "log_probability": sampled_action[
                "log_probability"
            ],
            "value": sampled_action["value"],
            "reward": reward,
            "next_value": 0.0,
            "done": True,
        })

    result = agent.update(transitions)

    assert np.isfinite(list(result.values())).all()

    print("\nPPO update: PASS")
    print(result)

    print("\nALL PPO AGENT TESTS PASSED.")


if __name__ == "__main__":
    main()
