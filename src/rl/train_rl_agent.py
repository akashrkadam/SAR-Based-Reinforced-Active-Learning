
from pathlib import Path
from datetime import datetime
import csv
import json

import numpy as np
import torch

from src.ral.acquisition_environment import (
    RALAcquisitionEnvironment,
)
from src.ral.classifier_updater import (
    LightweightClassifierUpdater,
)
from src.ral.validation_evaluator import (
    ValidationEvaluator,
)
from src.rl.rl_agent import PPOAgent



# CONFIGURATION


NUM_EPISODES = 10

EPISODES_PER_UPDATE = 5

BATCH_SIZE = 16
ACQUISITION_BUDGET = 80

STATE_DIM = 7
HIDDEN_DIM = 64

LEARNING_RATE = 3e-4

RANDOM_SEED = 42

RESUME_TRAINING = False




# ROUND-WISE DIAGNOSTIC CONFIGURATION


NUM_EPISODES = 10

RESUME_TRAINING = False

# Already-trained PPO checkpoint from corrected experiment.
PRETRAINED_CHECKPOINT = Path(
    "outputs/rl_entropy_fixed/checkpoints/ppo_latest.pt"
)
INITIAL_CHECKPOINT = Path(
    "outputs/rl_entropy_fixed/checkpoints/ppo_latest.pt"
)

# New isolated output directory.
# OUTPUT_DIR = Path(
#     "outputs/rl_ppo_optimization_diagnostics"
# )
OUTPUT_DIR = Path(
    "outputs/rl_critic_diagnostics"
)
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

LATEST_CHECKPOINT = (
    CHECKPOINT_DIR / "ppo_latest.pt"
)

TRAINING_STATE_PATH = (
    OUTPUT_DIR / "training_state.json"
)

EPISODE_LOG_PATH = (
    OUTPUT_DIR / "episode_history.csv"
)

UPDATE_LOG_PATH = (
    OUTPUT_DIR / "ppo_update_history.csv"
)

ROUND_POLICY_LOG_PATH = (
    OUTPUT_DIR / "round_policy_diagnostics.csv"
)

CONFIG_PATH = (
    OUTPUT_DIR / "training_config.json"
)


# DIRECTORY INITIALIZATION


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

# REPRODUCIBILITY


NUM_EPISODES = 10
EPISODES_PER_UPDATE = 5

RESUME_TRAINING = False

INITIAL_CHECKPOINT = Path(
    "outputs/rl_entropy_fixed/checkpoints/ppo_latest.pt"
)


OUTPUT_DIR = Path(
    "outputs/rl_critic_diagnostics"
)
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

LATEST_CHECKPOINT = CHECKPOINT_DIR / "ppo_latest.pt"

TRAINING_STATE_PATH = OUTPUT_DIR / "training_state.json"

EPISODE_LOG_PATH = OUTPUT_DIR / "episode_history.csv"

UPDATE_LOG_PATH = OUTPUT_DIR / "ppo_update_history.csv"

ROUND_POLICY_LOG_PATH = (
    OUTPUT_DIR / "round_policy_diagnostics.csv"
)

CONFIG_PATH = OUTPUT_DIR / "training_config.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

def set_random_seeds(seed):

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



# LOGGING UTILITIES



def append_csv(path, row):

    file_exists = path.exists()

    if file_exists:

        with open(path, "r", newline="") as file:
            reader = csv.DictReader(file)
            existing_fieldnames = reader.fieldnames

        if existing_fieldnames != list(row.keys()):

            raise ValueError(
                f"CSV column mismatch in {path.name}.\n"
                f"Existing columns: {existing_fieldnames}\n"
                f"New columns: {list(row.keys())}\n"
                "Use a new output directory or CSV file."
            )

    with open(path, "a", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(row.keys()),
        )

        if not file_exists or path.stat().st_size == 0:
            writer.writeheader()

        writer.writerow(row)



def save_json(path, data):

    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def load_completed_episodes():

    if not TRAINING_STATE_PATH.exists():
        return 0

    with open(TRAINING_STATE_PATH, "r") as file:
        state = json.load(file)

    return int(state["completed_episodes"])



# TRAINING CONFIGURATION


def get_configuration():

    return {
        "num_episodes": NUM_EPISODES,
        "episodes_per_update": EPISODES_PER_UPDATE,
        "batch_size": BATCH_SIZE,
        "acquisition_budget": ACQUISITION_BUDGET,
        "state_dim": STATE_DIM,
        "hidden_dim": HIDDEN_DIM,
        "learning_rate": LEARNING_RATE,
        "random_seed": RANDOM_SEED,
    }



# SINGLE EPISODE


def collect_round_policy_diagnostics(
    agent,
    action,
    episode,
    acquisition_round,
):
    """
    Record the actual PPO policy distribution at one
    acquisition round.

    Does not change model parameters or selected actions.

    Measures:
        1. Initial candidate logits and probabilities.
        2. Sixteen sequential vessel-masked distributions.
        3. Selected versus unselected state features.
        4. Stored versus reconstructed joint log probability.
    """

    states = np.asarray(
        action["states"],
        dtype=np.float32,
    )

    mmsi = [
        str(x) for x in action["mmsi"]
    ]

    selected_indices = [
        int(x) for x in action["selected_indices"]
    ]

    if states.ndim != 2:
        raise ValueError("Diagnostic states must be 2D.")

    if not np.isfinite(states).all():
        raise ValueError("Diagnostic states contain NaN or Inf.")

    candidate_count = len(states)

    if candidate_count == 0:
        raise ValueError("Cannot diagnose an empty candidate pool.")

    if len(mmsi) != candidate_count:
        raise ValueError("Diagnostic MMSI/state mismatch.")

    if not selected_indices:
        raise ValueError("No selected indices supplied.")

    if len(set(selected_indices)) != len(selected_indices):
        raise ValueError("Duplicate selected indices.")

    if any(
        index < 0 or index >= candidate_count
        for index in selected_indices
    ):
        raise ValueError("Invalid selected index.")

    selected_mmsi = [
        mmsi[index]
        for index in selected_indices
    ]

    if len(set(selected_mmsi)) != len(selected_mmsi):
        raise ValueError("Selected batch contains duplicate MMSIs.")

    feature_names = agent.STATE_FEATURE_NAMES

    if states.shape[1] != len(feature_names):
        raise ValueError(
            "State dimension does not match feature names."
        )

    policy = agent.policy

    # Preserve the original model mode.
    was_training = policy.training

    policy.eval()

    try:

        states_tensor = torch.as_tensor(
            states,
            dtype=torch.float32,
            device=agent.device,
        )

        with torch.no_grad():

            logits, critic_value = policy(
                states_tensor
            )

            # Initial distribution before vessel masking.
            initial_probabilities = torch.softmax(
                logits,
                dim=0,
            )

        logits_np = logits.cpu().numpy()

        initial_probabilities_np = (
            initial_probabilities.cpu().numpy()
        )

        # --------------------------------------------------
        # Initial distribution statistics
        # --------------------------------------------------

        initial_entropy = -np.sum(
            initial_probabilities_np
            * np.log(
                np.maximum(
                    initial_probabilities_np,
                    1e-12,
                )
            )
        )

        initial_normalized_entropy = (
            initial_entropy / np.log(candidate_count)
            if candidate_count > 1
            else 0.0
        )

        diagnostics = {

            "episode": int(episode),

            "round": int(acquisition_round),

            "candidate_count": int(candidate_count),

            "batch_size": int(len(selected_indices)),

            "unique_vessels": int(
                len(set(selected_mmsi))
            ),

            "raw_logit_mean": float(
                logits_np.mean()
            ),

            "raw_logit_std": float(
                logits_np.std()
            ),

            "raw_logit_min": float(
                logits_np.min()
            ),

            "raw_logit_max": float(
                logits_np.max()
            ),

            "raw_logit_range": float(
                np.ptp(logits_np)
            ),

            "initial_probability_mean": float(
                initial_probabilities_np.mean()
            ),

            "initial_probability_std": float(
                initial_probabilities_np.std()
            ),

            "initial_probability_min": float(
                initial_probabilities_np.min()
            ),

            "initial_probability_max": float(
                initial_probabilities_np.max()
            ),

            "initial_entropy": float(
                initial_entropy
            ),

            "initial_normalized_entropy": float(
                initial_normalized_entropy
            ),

            "critic_value": float(
                critic_value.item()
            ),
        }

        # --------------------------------------------------
        # Sequential vessel-masked distributions
        # --------------------------------------------------

        selected_vessels = set()
        selected_indices_seen = set()

        conditional_entropies = []
        conditional_normalized_entropies = []

        conditional_probability_stds = []
        conditional_max_probabilities = []

        selected_action_probabilities = []
        selected_action_ranks = []

        available_candidate_counts = []

        reconstructed_joint_log_probability = 0.0

        for step, action_index in enumerate(
            selected_indices,
            start=1,
        ):

            # Match the masking rules of select_batch().
            available_indices = [
                index
                for index, vessel in enumerate(mmsi)
                if (
                    vessel not in selected_vessels
                    and index not in selected_indices_seen
                )
            ]

            if action_index not in available_indices:
                raise RuntimeError(
                    "Selected action is unavailable during "
                    "conditional probability reconstruction."
                )

            available_candidate_counts.append(
                len(available_indices)
            )

            masked_logits = logits.clone()

            invalid_indices = [
                index
                for index in range(candidate_count)
                if index not in available_indices
            ]

            if invalid_indices:

                masked_logits[
                    invalid_indices
                ] = -1e9

            with torch.no_grad():

                conditional_probabilities = torch.softmax(
                    masked_logits,
                    dim=0,
                )

            valid_probabilities = (
                conditional_probabilities[
                    available_indices
                ].cpu().numpy()
            )

            # ----------------------------------------------
            # Conditional entropy
            # ----------------------------------------------

            conditional_entropy = -np.sum(
                valid_probabilities
                * np.log(
                    np.maximum(
                        valid_probabilities,
                        1e-12,
                    )
                )
            )

            number_available = len(available_indices)

            normalized_entropy = (
                conditional_entropy / np.log(number_available)
                if number_available > 1
                else 0.0
            )

            conditional_entropies.append(
                float(conditional_entropy)
            )

            conditional_normalized_entropies.append(
                float(normalized_entropy)
            )

            # ----------------------------------------------
            # Conditional probability statistics
            # ----------------------------------------------

            conditional_probability_stds.append(
                float(valid_probabilities.std())
            )

            conditional_max_probabilities.append(
                float(valid_probabilities.max())
            )

            # ----------------------------------------------
            # Probability assigned to actual selected action
            # ----------------------------------------------

            selected_probability = float(
                conditional_probabilities[
                    action_index
                ].item()
            )

            selected_action_probabilities.append(
                selected_probability
            )

            reconstructed_joint_log_probability += np.log(
                max(selected_probability, 1e-12)
            )

            # Rank among currently available candidates.
            selected_logit = logits_np[action_index]

            selected_rank = (
                1
                + np.sum(
                    logits_np[available_indices]
                    > selected_logit
                )
            )

            selected_action_ranks.append(
                int(selected_rank)
            )

            # Update masks for the next sequential decision.
            selected_vessels.add(
                mmsi[action_index]
            )

            selected_indices_seen.add(
                action_index
            )

        # --------------------------------------------------
        # Aggregate sequential diagnostics
        # --------------------------------------------------

        diagnostics.update({

            "conditional_entropy_mean": float(
                np.mean(conditional_entropies)
            ),

            "conditional_entropy_std": float(
                np.std(conditional_entropies)
            ),

            "conditional_normalized_entropy_mean": float(
                np.mean(conditional_normalized_entropies)
            ),

            "conditional_normalized_entropy_min": float(
                np.min(conditional_normalized_entropies)
            ),

            "conditional_normalized_entropy_max": float(
                np.max(conditional_normalized_entropies)
            ),

            "conditional_probability_std_mean": float(
                np.mean(conditional_probability_stds)
            ),

            "conditional_max_probability_mean": float(
                np.mean(conditional_max_probabilities)
            ),

            "conditional_max_probability_max": float(
                np.max(conditional_max_probabilities)
            ),

            "selected_action_probability_mean": float(
                np.mean(selected_action_probabilities)
            ),

            "selected_action_probability_min": float(
                np.min(selected_action_probabilities)
            ),

            "selected_action_rank_mean": float(
                np.mean(selected_action_ranks)
            ),

            "available_candidates_min": int(
                np.min(available_candidate_counts)
            ),

            "available_candidates_max": int(
                np.max(available_candidate_counts)
            ),

            "reconstructed_joint_log_probability": float(
                reconstructed_joint_log_probability
            ),

            "stored_joint_log_probability": float(
                action["log_probability"]
            ),

            "joint_log_probability_error": float(
                abs(
                    reconstructed_joint_log_probability
                    - action["log_probability"]
                )
            ),
        })

        # --------------------------------------------------
        # Selected versus unselected state features
        # --------------------------------------------------

        selected_mask = np.zeros(
            candidate_count,
            dtype=bool,
        )

        selected_mask[selected_indices] = True

        selected_states = states[selected_mask]

        unselected_states = states[~selected_mask]

        for feature_index, feature_name in enumerate(
            feature_names
        ):

            pool_values = states[:, feature_index]

            selected_values = selected_states[:, feature_index]

            unselected_values = unselected_states[:, feature_index]

            selected_mean = (
                float(selected_values.mean())
                if len(selected_values)
                else float("nan")
            )

            unselected_mean = (
                float(unselected_values.mean())
                if len(unselected_values)
                else float("nan")
            )

            diagnostics[
                f"pool_{feature_name}_mean"
            ] = float(pool_values.mean())

            diagnostics[
                f"pool_{feature_name}_std"
            ] = float(pool_values.std())

            diagnostics[
                f"selected_{feature_name}_mean"
            ] = selected_mean

            diagnostics[
                f"unselected_{feature_name}_mean"
            ] = unselected_mean

            diagnostics[
                f"selection_{feature_name}_difference"
            ] = (
                selected_mean - unselected_mean
            )

    finally:

        # Do not leave the policy in a changed mode.
        if was_training:
            policy.train()
        else:
            policy.eval()

    return diagnostics


def run_episode(
    episode,
    agent,
    evaluator,
):

    print("\n" + "#" * 65)
    print(f"EPISODE {episode}/{NUM_EPISODES}")
    print("#" * 65)

    ROUND_POLICY_LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ----------------------------------------------
    # Fresh environment and oracle
    # ----------------------------------------------

    env = RALAcquisitionEnvironment(
        batch_size=BATCH_SIZE,
        acquisition_budget=ACQUISITION_BUDGET,
    )

    # ----------------------------------------------
    # Fresh classifier updater
    # ----------------------------------------------

    updater = LightweightClassifierUpdater()

    updater.fit()

    initial_labeled_samples = len(
        updater.training_ids
    )

    # ----------------------------------------------
    # Initial validation
    # ----------------------------------------------

    initial_reward_results = evaluator.evaluate(
        updater,
        stage=f"episode_{episode}_initial",
        subset="reward",
    )

    initial_monitor_results = evaluator.evaluate(
        updater,
        stage=f"episode_{episode}_initial",
        subset="monitor",
    )

    previous_macro_f1 = initial_reward_results["macro_f1"]

    # ----------------------------------------------
    # Initialize candidate predictions
    # ----------------------------------------------

    candidate_ids = (
        env.candidates["image_id"]
        .astype(str)
        .tolist()
    )

    predictions = updater.predict(candidate_ids)

    env.update_candidate_predictions(predictions)

    episode_transitions = []

    acquisition_round = 0

    # ----------------------------------------------
    # Acquisition loop
    # ----------------------------------------------

    while not env.done:

        acquisition_round += 1

        print("\n" + "-" * 60)
        print(
            f"Episode {episode} | "
            f"Round {acquisition_round}"
        )
        print("-" * 60)

        # Current observation
        observation = env.get_observation()

        # ------------------------------------------
        # PPO batch selection
        # ------------------------------------------

        action = agent.select_batch(
            observation,
            batch_size=BATCH_SIZE,
            deterministic=False,
        )

        print(
            "Selected samples:",
            len(action["selected_image_ids"]),
        )

        print(
            "Unique vessels:",
            len(set(action["selected_mmsi"])),
        )

        # ------------------------------------------
        # ROUND-WISE PPO POLICY DIAGNOSTICS
        # ------------------------------------------

        round_diagnostics = (
            collect_round_policy_diagnostics(
                agent=agent,
                action=action,
                episode=episode,
                acquisition_round=acquisition_round,
            )
        )

        append_csv(
            ROUND_POLICY_LOG_PATH,
            round_diagnostics,
        )

        print("\nROUND-WISE POLICY DIAGNOSTICS")

        print(
            "Candidate count:",
            round_diagnostics["candidate_count"],
        )

        print(
            "Raw logit std:",
            round_diagnostics["raw_logit_std"],
        )

        print(
            "Raw logit range:",
            round_diagnostics["raw_logit_range"],
        )

        print(
            "Initial normalized entropy:",
            round_diagnostics["initial_normalized_entropy"],
        )

        print(
            "Mean conditional normalized entropy:",
            round_diagnostics[
                "conditional_normalized_entropy_mean"
            ],
        )

        print(
            "Mean conditional maximum probability:",
            round_diagnostics[
                "conditional_max_probability_mean"
            ],
        )

        print(
            "Mean selected-action probability:",
            round_diagnostics[
                "selected_action_probability_mean"
            ],
        )

        print(
            "Mean selected-action rank:",
            round_diagnostics[
                "selected_action_rank_mean"
            ],
        )

        print(
            "Joint log-probability reconstruction error:",
            round_diagnostics[
                "joint_log_probability_error"
            ],
        )

        # ------------------------------------------
        # Oracle annotation
        # ------------------------------------------

        (
            next_observation,
            annotations,
            _,
            info,
        ) = env.step_selected(
            action["selected_image_ids"]
        )

        # ------------------------------------------
        # Classifier update
        # ------------------------------------------

        update_results = updater.update(annotations)

        print(
            "Labeled samples:",
            update_results["labeled_samples"],
        )

        # ------------------------------------------
        # Refresh candidate predictions
        # ------------------------------------------

        if not env.done:

            remaining_ids = (
                env.candidates["image_id"]
                .astype(str)
                .tolist()
            )

            predictions = updater.predict(remaining_ids)

            env.update_candidate_predictions(predictions)

            next_observation = env.get_observation()

        # ------------------------------------------
        # Calculate reward
        # ------------------------------------------

        reward_results = evaluator.evaluate(
            updater,
            stage=(
                f"episode_{episode}_round_{acquisition_round}"
            ),
            subset="reward",
        )

        current_macro_f1 = reward_results["macro_f1"]

        reward = current_macro_f1 - previous_macro_f1

        previous_macro_f1 = current_macro_f1

        print(f"\nReward: {reward:+.6f}")

        # ------------------------------------------
        # Calculate next critic value
        # ------------------------------------------

        done = bool(env.done)

        if done:

            next_value = 0.0

        else:

            next_value = agent.get_value(
                next_observation
            )

        # ------------------------------------------
        # Store PPO transition
        # ------------------------------------------

        transition = {

            "states": action["states"].copy(),

            "mmsi": action["mmsi"].copy(),

            "selected_indices": action[
                "selected_indices"
            ].copy(),

            "log_probability": action["log_probability"],

            "value": action["value"],

            "reward": float(reward),

            "next_value": float(next_value),

            "done": done,
        }

        episode_transitions.append(transition)

        print("Critic value:", action["value"])
        print("Next value:", next_value)
        print("Terminal:", done)

    # ==================================================
    # FINAL EPISODE EVALUATION
    # ==================================================

    final_monitor_results = evaluator.evaluate(
        updater,
        stage=f"episode_{episode}_final",
        subset="monitor",
    )

    final_reward_results = evaluator.evaluate(
        updater,
        stage=f"episode_{episode}_final",
        subset="reward",
    )

    # ----------------------------------------------
    # Episode summary
    # ----------------------------------------------

    summary = {

        "episode": episode,

        "initial_labeled_samples": initial_labeled_samples,

        "final_labeled_samples": len(updater.training_ids),

        "acquired_samples": int(env.selected_count),

        "acquisition_rounds": acquisition_round,

        "initial_reward_macro_f1": float(
            initial_reward_results["macro_f1"]
        ),

        "final_reward_macro_f1": float(
            final_reward_results["macro_f1"]
        ),

        "reward_improvement": float(
            final_reward_results["macro_f1"]
            - initial_reward_results["macro_f1"]
        ),

        "initial_monitor_macro_f1": float(
            initial_monitor_results["macro_f1"]
        ),

        "final_monitor_macro_f1": float(
            final_monitor_results["macro_f1"]
        ),

        "monitor_improvement": float(
            final_monitor_results["macro_f1"]
            - initial_monitor_results["macro_f1"]
        ),

        "mean_episode_reward": float(
            np.mean([
                transition["reward"]
                for transition in episode_transitions
            ])
        ),

        "transitions": len(episode_transitions),
    }

    append_csv(
        EPISODE_LOG_PATH,
        summary,
    )

    print("\nEPISODE SUMMARY")

    for key, value in summary.items():
        print(f"{key:32s}: {value}")

    return episode_transitions, summary


# MAIN TRAINING




def main():

    print("\n" + "=" * 65)
    print("SAR RAL - PPO OPTIMIZATION DIAGNOSTICS")
    print("=" * 65)

    set_random_seeds(RANDOM_SEED)

    # ----------------------------------------------
    # Verify starting checkpoint
    # ----------------------------------------------

    if not INITIAL_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Initial checkpoint not found: {INITIAL_CHECKPOINT}"
        )

    # ----------------------------------------------
    # Save configuration
    # ----------------------------------------------

    configuration = get_configuration()

    save_json(
        CONFIG_PATH,
        configuration,
    )

    # ----------------------------------------------
    # Initialize PPO
    # ----------------------------------------------

    agent = PPOAgent(
        state_dim=STATE_DIM,
        hidden_dim=HIDDEN_DIM,
        learning_rate=LEARNING_RATE,
    )

    # ----------------------------------------------
    # Load corrected PPO checkpoint
    # ----------------------------------------------

    agent.load(INITIAL_CHECKPOINT)

    print("\nCorrected checkpoint loaded:")
    print(INITIAL_CHECKPOINT)

    # ----------------------------------------------
    # Shared validation evaluator
    # ----------------------------------------------

    evaluator = ValidationEvaluator()

    pending_transitions = []

    update_number = 0
    completed_episodes = 0

    # ----------------------------------------------
    # Training episodes
    # ----------------------------------------------

    for episode in range(1, NUM_EPISODES + 1):

        transitions, episode_summary = run_episode(
            episode=episode,
            agent=agent,
            evaluator=evaluator,
        )

        pending_transitions.extend(transitions)

        completed_episodes = episode

        # ------------------------------------------
        # PPO update
        # ------------------------------------------

        should_update = (
            episode % EPISODES_PER_UPDATE == 0
            or episode == NUM_EPISODES
        )

        if should_update:

            update_number += 1

            print("\n" + "=" * 65)
            print(f"PPO OPTIMIZATION UPDATE {update_number}")
            print("=" * 65)

            ppo_metrics = agent.update(
                pending_transitions
            )

            print("\nPPO OPTIMIZATION DIAGNOSTICS")

            for key, value in ppo_metrics.items():
                print(f"{key:42s}: {value}")

            # --------------------------------------
            # Save PPO update metrics
            # --------------------------------------

            update_record = {
                "update": update_number,
                "completed_episodes": completed_episodes,
                **ppo_metrics,
            }

            append_csv(
                UPDATE_LOG_PATH,
                update_record,
            )

            print(
                "\nPPO update metrics saved:",
                UPDATE_LOG_PATH,
            )

            # --------------------------------------
            # Save checkpoint
            # --------------------------------------

            agent.save(LATEST_CHECKPOINT)

            save_json(
                TRAINING_STATE_PATH,
                {
                    "completed_episodes": completed_episodes,
                    "update_number": update_number,
                    "timestamp": datetime.now().isoformat(),
                },
            )

            print(
                "Checkpoint saved:",
                LATEST_CHECKPOINT,
            )

            # Clear transitions after optimization.
            pending_transitions.clear()

    # ----------------------------------------------
    # Final completion
    # ----------------------------------------------

    print("\n" + "=" * 65)
    print("PPO OPTIMIZATION DIAGNOSTICS COMPLETED")
    print("=" * 65)

    print("Episodes completed:", completed_episodes)
    print("PPO updates:", update_number)

    print("Episode log:", EPISODE_LOG_PATH)
    print("Update log:", UPDATE_LOG_PATH)
    print("Round diagnostics:", ROUND_POLICY_LOG_PATH)

    print("\nExpected PPO updates: 2")
    print("Expected transitions per update: 25")


if __name__ == "__main__":
    main()
