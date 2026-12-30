
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.rl.rl_policy import ActorCritic


class PPOAgent:

    STATE_FEATURE_NAMES = [
        "prob_cargo",
        "prob_fishing",
        "prob_tanker",
        "prediction_entropy",
        "resnet18_diversity",
        "msssim_diversity",
        "same_vessel_history",
    ]

    def __init__(
        self,
        state_dim=7,
        hidden_dim=64,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coefficient=0.5,
        entropy_coefficient=0.01,
        update_epochs=4,
        max_grad_norm=0.5,
        device=None,
    ):

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coefficient = value_coefficient
        self.entropy_coefficient = entropy_coefficient
        self.update_epochs = update_epochs
        self.max_grad_norm = max_grad_norm

        self.policy = ActorCritic(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=learning_rate,
        )

        print("PPO Agent initialized.")
        print("Device:", self.device)

    
    # Convert observations
    

    def _prepare_states(self, states):

        states = np.asarray(states, dtype=np.float32)

        if states.ndim != 2:
            raise ValueError("States must be a 2D matrix.")

        if len(states) == 0:
            raise ValueError("No candidates available.")

        if not np.isfinite(states).all():
            raise ValueError("States contain NaN or Inf.")

        return torch.as_tensor(
            states,
            dtype=torch.float32,
            device=self.device,
        )

    
    # Actor parameter diagnostics
    

    def _get_actor_parameters(self):

        parameters = {}

        for name, parameter in self.policy.named_parameters():

            if name.startswith("actor."):

                parameters[name] = (
                    parameter.detach().clone()
                )

        if not parameters:
            raise RuntimeError(
                "Could not locate Actor parameters. "
                "Check ActorCritic module naming."
            )

        return parameters

    def _calculate_parameter_diagnostics(
        self,
        before,
        after,
    ):

        squared_delta = 0.0
        squared_before = 0.0
        squared_after = 0.0

        for name in before:

            delta = after[name] - before[name]

            squared_delta += torch.sum(
                delta ** 2
            ).item()

            squared_before += torch.sum(
                before[name] ** 2
            ).item()

            squared_after += torch.sum(
                after[name] ** 2
            ).item()

        parameter_delta = float(
            np.sqrt(squared_delta)
        )

        before_norm = float(
            np.sqrt(squared_before)
        )

        after_norm = float(
            np.sqrt(squared_after)
        )

        relative_change = parameter_delta / (
            before_norm + 1e-12
        )

        return {
            "actor_parameter_norm_before": before_norm,
            "actor_parameter_norm_after": after_norm,
            "actor_parameter_delta": parameter_delta,
            "actor_relative_parameter_change": float(
                relative_change
            ),
        }

    
    # Estimate critic value of current observation
    

    def get_value(self, observation):

        states = self._prepare_states(
            observation["states"]
        )

        self.policy.eval()

        with torch.no_grad():

            _, value = self.policy(states)

        return float(value.item())

    
    # Select one complete acquisition batch
    

    def select_batch(
        self,
        observation,
        batch_size=16,
        deterministic=False,
    ):

        states_np = np.asarray(
            observation["states"],
            dtype=np.float32,
        )

        image_ids = [
            str(x) for x in observation["image_ids"]
        ]

        mmsi = [
            str(x) for x in observation["mmsi"]
        ]

        if len(states_np) != len(image_ids):
            raise ValueError(
                "State/image ID count mismatch."
            )

        if len(mmsi) != len(image_ids):
            raise ValueError(
                "State/MMSI count mismatch."
            )

        if len(set(image_ids)) != len(image_ids):
            raise ValueError(
                "Duplicate candidate image IDs."
            )

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive."
            )

        if len(set(mmsi)) < batch_size:
            raise ValueError(
                "Not enough unique MMSIs to construct "
                f"a batch of {batch_size}."
            )

        states = self._prepare_states(states_np)

        self.policy.eval()

        selected_indices = []
        selected_vessels = set()

        log_probability_sum = torch.zeros(
            (),
            dtype=torch.float32,
            device=self.device,
        )

        entropy_sum = torch.zeros_like(
            log_probability_sum
        )

        with torch.no_grad():

            logits, value = self.policy(states)

            for _ in range(batch_size):

                masked_logits = logits.clone()

                invalid_indices = [
                    index
                    for index, vessel in enumerate(mmsi)
                    if (
                        vessel in selected_vessels
                        or index in selected_indices
                    )
                ]

                if invalid_indices:

                    masked_logits[
                        invalid_indices
                    ] = -1e9

                distribution = Categorical(
                    logits=masked_logits
                )

                if deterministic:

                    action = torch.argmax(
                        masked_logits
                    )

                else:

                    action = distribution.sample()

                action_index = int(action.item())

                log_probability_sum += (
                    distribution.log_prob(action)
                )

                entropy_sum += (
                    distribution.entropy()
                )

                selected_indices.append(
                    action_index
                )

                selected_vessels.add(
                    mmsi[action_index]
                )

        selected_ids = [
            image_ids[index]
            for index in selected_indices
        ]

        return {
            "selected_indices": selected_indices,
            "selected_image_ids": selected_ids,
            "selected_mmsi": [
                mmsi[index]
                for index in selected_indices
            ],
            "log_probability": float(
                log_probability_sum.item()
            ),
            "value": float(value.item()),
            "entropy": float(
                (entropy_sum / batch_size).item()
            ),
            "states": states_np.copy(),
            "mmsi": mmsi.copy(),
        }

    
    # Recalculate stored batch action probability
    

    def evaluate_batch_action(
        self,
        states,
        mmsi,
        selected_indices,
    ):

        states = self._prepare_states(states)

        if len(mmsi) != states.shape[0]:
            raise ValueError(
                "MMSI/state count mismatch."
            )

        if not selected_indices:
            raise ValueError(
                "Stored batch is empty."
            )

        if len(set(selected_indices)) != len(
            selected_indices
        ):
            raise ValueError(
                "Duplicate selected indices."
            )

        if any(
            not isinstance(index, (int, np.integer))
            or index < 0
            or index >= states.shape[0]
            for index in selected_indices
        ):
            raise ValueError(
                "Invalid selected candidate index."
            )

        selected_mmsi = [
            str(mmsi[index])
            for index in selected_indices
        ]

        if len(set(selected_mmsi)) != len(
            selected_mmsi
        ):
            raise ValueError(
                "Stored batch contains multiple images "
                "from the same vessel."
            )

        selected_vessels = set()

        self.policy.train()

        logits, value = self.policy(states)

        log_probability_sum = torch.zeros(
            (),
            dtype=torch.float32,
            device=self.device,
        )

        entropy_sum = torch.zeros_like(
            log_probability_sum
        )

        for action_index in selected_indices:

            masked_logits = logits.clone()

            invalid_indices = [
                index
                for index, vessel in enumerate(mmsi)
                if str(vessel) in selected_vessels
            ]

            if invalid_indices:

                masked_logits[
                    invalid_indices
                ] = -1e9

            distribution = Categorical(
                logits=masked_logits
            )

            action = torch.tensor(
                action_index,
                dtype=torch.long,
                device=self.device,
            )

            log_probability_sum += (
                distribution.log_prob(action)
            )

            entropy_sum += (
                distribution.entropy()
            )

            selected_vessels.add(
                str(mmsi[action_index])
            )

        mean_entropy = (
            entropy_sum / len(selected_indices)
        )

        return (
            log_probability_sum,
            value,
            mean_entropy,
        )

    
    # Validate stored transitions
    

    def _validate_transitions(self, transitions):

        required_keys = [
            "states",
            "mmsi",
            "selected_indices",
            "log_probability",
            "value",
            "reward",
            "next_value",
            "done",
        ]

        for transition_number, item in enumerate(
            transitions
        ):

            for key in required_keys:

                if key not in item:
                    raise ValueError(
                        f"Transition {transition_number} "
                        f"missing key: {key}"
                    )

            states = np.asarray(
                item["states"],
                dtype=np.float32,
            )

            if states.ndim != 2 or len(states) == 0:
                raise ValueError(
                    f"Invalid states in transition "
                    f"{transition_number}."
                )

            if not np.isfinite(states).all():
                raise ValueError(
                    f"Non-finite states in transition "
                    f"{transition_number}."
                )

            if len(item["mmsi"]) != len(states):
                raise ValueError(
                    f"MMSI/state mismatch in transition "
                    f"{transition_number}."
                )

            numeric_values = [
                item["log_probability"],
                item["value"],
                item["reward"],
                item["next_value"],
            ]

            if not np.isfinite(
                numeric_values
            ).all():

                raise ValueError(
                    f"Non-finite transition values "
                    f"in transition {transition_number}."
                )

    
    # Analyze candidate probabilities before update
    

    def _analyze_policy_distribution(
        self,
        transitions,
    ):

        probability_stds = []
        maximum_probabilities = []
        normalized_entropies = []

        self.policy.eval()

        with torch.no_grad():

            for item in transitions:

                states = self._prepare_states(
                    item["states"]
                )

                logits, _ = self.policy(states)

                probabilities = torch.softmax(
                    logits,
                    dim=0,
                )

                probability_stds.append(
                    probabilities.std(
                        unbiased=False
                    ).item()
                )

                maximum_probabilities.append(
                    probabilities.max().item()
                )

                entropy = -torch.sum(
                    probabilities
                    * torch.log(
                        probabilities + 1e-12
                    )
                )

                max_entropy = np.log(
                    len(probabilities)
                )

                normalized_entropies.append(
                    (
                        entropy.item()
                        / max_entropy
                    )
                    if max_entropy > 0
                    else 0.0
                )

        return {
            "candidate_probability_std": float(
                np.mean(probability_stds)
            ),
            "candidate_max_probability": float(
                np.mean(maximum_probabilities)
            ),
            "candidate_normalized_entropy": float(
                np.mean(normalized_entropies)
            ),
        }

    
    # Analyze selected versus unselected candidates
    

    def _analyze_selection_statistics(
        self,
        transitions,
    ):

        selected_states = []
        unselected_states = []

        for item in transitions:

            states = np.asarray(
                item["states"],
                dtype=np.float32,
            )

            selected_indices = np.asarray(
                item["selected_indices"],
                dtype=np.int64,
            )

            selected_mask = np.zeros(
                len(states),
                dtype=bool,
            )

            selected_mask[
                selected_indices
            ] = True

            selected_states.append(
                states[selected_mask]
            )

            unselected_states.append(
                states[~selected_mask]
            )

        selected_states = np.concatenate(
            selected_states,
            axis=0,
        )

        unselected_states = np.concatenate(
            unselected_states,
            axis=0,
        )

        results = {}

        for feature_index, feature_name in enumerate(
            self.STATE_FEATURE_NAMES
        ):

            selected_mean = float(
                selected_states[:, feature_index].mean()
            )

            unselected_mean = float(
                unselected_states[:, feature_index].mean()
            )

            results[
                f"selected_{feature_name}_mean"
            ] = selected_mean

            results[
                f"unselected_{feature_name}_mean"
            ] = unselected_mean

            results[
                f"selection_{feature_name}_difference"
            ] = (
                selected_mean - unselected_mean
            )

        return results

    
    # PPO optimization
    

    @staticmethod
    def _calculate_gradient_norm(gradients):
        """
        Calculate L2 norm from a collection of gradient tensors.
        Supports None gradients.
        """

        squared_norm = 0.0

        for gradient in gradients:

            if gradient is not None:

                squared_norm += (
                    gradient.detach()
                    .pow(2)
                    .sum()
                    .item()
                )

        return float(np.sqrt(squared_norm))


    @staticmethod
    def _calculate_parameter_gradient_norm(parameters):
        """
        Calculate L2 norm from parameter.grad values.
        """

        gradients = [
            parameter.grad
            for parameter in parameters
        ]

        return PPOAgent._calculate_gradient_norm(
            gradients
        )

    
    def update(self, transitions):

        if not transitions:
            raise ValueError(
                "No PPO transitions supplied."
            )

        self._validate_transitions(transitions)

        # ----------------------------------------------
        # Capture actor parameters before optimization
        # ----------------------------------------------

        actor_parameters_before = (
            self._get_actor_parameters()
        )

        # ----------------------------------------------
        # Capture initial policy diagnostics
        # ----------------------------------------------

        distribution_diagnostics = (
            self._analyze_policy_distribution(
                transitions
            )
        )

        selection_diagnostics = (
            self._analyze_selection_statistics(
                transitions
            )
        )

        # ----------------------------------------------
        # Identify parameter groups
        # ----------------------------------------------

        named_parameters = dict(
            self.policy.named_parameters()
        )

        encoder_parameters = [
            parameter
            for name, parameter in named_parameters.items()
            if name.startswith("encoder.")
        ]

        actor_parameters = [
            parameter
            for name, parameter in named_parameters.items()
            if name.startswith("actor.")
        ]

        critic_parameters = [
            parameter
            for name, parameter in named_parameters.items()
            if name.startswith("critic.")
        ]

        if not encoder_parameters:
            raise RuntimeError(
                "Shared encoder parameters not found."
            )

        if not actor_parameters:
            raise RuntimeError(
                "Actor parameters not found."
            )

        if not critic_parameters:
            raise RuntimeError(
                "Critic parameters not found."
            )

        # ----------------------------------------------
        # Prepare rollout data
        # ----------------------------------------------

        rewards = np.asarray(
            [
                item["reward"]
                for item in transitions
            ],
            dtype=np.float32,
        )

        dones = np.asarray(
            [
                item["done"]
                for item in transitions
            ],
            dtype=np.float32,
        )

        old_values = np.asarray(
            [
                item["value"]
                for item in transitions
            ],
            dtype=np.float32,
        )

        next_values = np.asarray(
            [
                item["next_value"]
                for item in transitions
            ],
            dtype=np.float32,
        )

        old_log_probs = torch.as_tensor(
            [
                item["log_probability"]
                for item in transitions
            ],
            dtype=torch.float32,
            device=self.device,
        )

        # ----------------------------------------------
        # Generalized Advantage Estimation
        # ----------------------------------------------

        advantages = np.zeros_like(rewards)

        gae = 0.0

        for index in reversed(
            range(len(transitions))
        ):

            delta = (
                rewards[index]
                + self.gamma
                * next_values[index]
                * (1.0 - dones[index])
                - old_values[index]
            )

            gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * (1.0 - dones[index])
                * gae
            )

            advantages[index] = gae

        # Returns are calculated from raw GAE.
        returns = (
            advantages + old_values
        )
        # ----------------------------------------------
        # CRITIC TARGET DIAGNOSTICS
        # ----------------------------------------------

        critic_prediction_diagnostics = {

            "predicted_value_mean": float(
                old_values.mean()
            ),

            "predicted_value_std": float(
                old_values.std()
            ),

            "predicted_value_min": float(
                old_values.min()
            ),

            "predicted_value_max": float(
                old_values.max()
            ),

            "target_return_mean": float(
                returns.mean()
            ),

            "target_return_std": float(
                returns.std()
            ),
        }

        # Value-return correlation.
        if (
            len(old_values) > 1
            and np.std(old_values) > 1e-8
            and np.std(returns) > 1e-8
        ):

            value_return_correlation = np.corrcoef(
                old_values,
                returns,
            )[0, 1]

        else:

            value_return_correlation = 0.0

        # Explained variance.
        return_variance = np.var(returns)

        if return_variance > 1e-8:

            explained_variance = (
                1.0
                - np.var(returns - old_values)
                / return_variance
            )

        else:

            explained_variance = 0.0

        critic_prediction_diagnostics.update({

            "value_return_correlation": float(
                value_return_correlation
            ),

            "critic_explained_variance": float(
                explained_variance
            ),
        })
        # ----------------------------------------------
        # ADVANTAGE DIAGNOSTICS BEFORE NORMALIZATION
        # ----------------------------------------------

        raw_advantage_diagnostics = {

            "raw_advantage_mean": float(
                advantages.mean()
            ),

            "raw_advantage_std": float(
                advantages.std()
            ),

            "raw_advantage_min": float(
                advantages.min()
            ),

            "raw_advantage_max": float(
                advantages.max()
            ),

            "raw_advantage_positive_fraction": float(
                np.mean(advantages > 0)
            ),

            "raw_advantage_negative_fraction": float(
                np.mean(advantages < 0)
            ),

            "raw_advantage_near_zero_fraction": float(
                np.mean(
                    np.abs(advantages) < 1e-8
                )
            ),

            "reward_std": float(
                rewards.std()
            ),

            "return_mean": float(
                returns.mean()
            ),

            "return_std": float(
                returns.std()
            ),
        }

        # ----------------------------------------------
        # Normalize advantages for PPO optimization
        # ----------------------------------------------

        advantages_tensor = torch.as_tensor(
            advantages,
            dtype=torch.float32,
            device=self.device,
        )

        returns_tensor = torch.as_tensor(
            returns,
            dtype=torch.float32,
            device=self.device,
        )

        if len(advantages_tensor) > 1:

            advantages_tensor = (
                advantages_tensor
                - advantages_tensor.mean()
            ) / (
                advantages_tensor.std(
                    unbiased=False
                ) + 1e-8
            )

        normalized_advantages = (
            advantages_tensor.detach().cpu().numpy()
        )

        normalized_advantage_diagnostics = {

            "normalized_advantage_mean": float(
                normalized_advantages.mean()
            ),

            "normalized_advantage_std": float(
                normalized_advantages.std()
            ),

            "normalized_advantage_min": float(
                normalized_advantages.min()
            ),

            "normalized_advantage_max": float(
                normalized_advantages.max()
            ),
        }

        # ----------------------------------------------
        # PPO optimization metrics
        # ----------------------------------------------

        policy_losses = []
        value_losses = []
        entropy_values = []
        approximate_kls = []

        # Probability ratio diagnostics.
        ratio_means = []
        ratio_stds = []
        ratio_mins = []
        ratio_maxes = []

        clip_fractions = []
        lower_clip_fractions = []
        upper_clip_fractions = []

        ratio_approximate_kls = []

        # Gradient diagnostics.
        policy_actor_gradient_norms = []
        policy_encoder_gradient_norms = []

        value_encoder_gradient_norms = []
        value_critic_gradient_norms = []

        combined_actor_gradient_norms = []
        combined_encoder_gradient_norms = []
        combined_critic_gradient_norms = []

        global_gradient_norms = []

        # ----------------------------------------------
        # PPO optimization epochs
        # ----------------------------------------------

        self.policy.train()

        for epoch in range(self.update_epochs):

            new_log_probs = []
            new_values = []
            entropies = []

            for transition in transitions:

                log_prob, value, entropy = (
                    self.evaluate_batch_action(
                        states=transition["states"],
                        mmsi=transition["mmsi"],
                        selected_indices=transition[
                            "selected_indices"
                        ],
                    )
                )

                new_log_probs.append(log_prob)

                new_values.append(value)

                entropies.append(entropy)

            new_log_probs = torch.stack(
                new_log_probs
            )

            new_values = torch.stack(
                new_values
            )

            entropies = torch.stack(
                entropies
            )

            # ------------------------------------------
            # Probability ratios
            # ------------------------------------------

            log_ratios = (
                new_log_probs - old_log_probs
            )

            ratios = torch.exp(log_ratios)

            if not torch.isfinite(ratios).all():
                raise FloatingPointError(
                    "PPO probability ratios contain NaN or Inf."
                )

            # ------------------------------------------
            # PPO clipping diagnostics
            # ------------------------------------------

            lower_bound = (
                1.0 - self.clip_epsilon
            )

            upper_bound = (
                1.0 + self.clip_epsilon
            )

            lower_clipped = (
                ratios < lower_bound
            )

            upper_clipped = (
                ratios > upper_bound
            )

            clipped = (
                lower_clipped | upper_clipped
            )

            ratio_means.append(
                ratios.mean().item()
            )

            ratio_stds.append(
                ratios.std(unbiased=False).item()
            )

            ratio_mins.append(
                ratios.min().item()
            )

            ratio_maxes.append(
                ratios.max().item()
            )

            clip_fractions.append(
                clipped.float().mean().item()
            )

            lower_clip_fractions.append(
                lower_clipped.float().mean().item()
            )

            upper_clip_fractions.append(
                upper_clipped.float().mean().item()
            )

            # Nonnegative PPO approximate KL estimator.
            ratio_approx_kl = (
                ratios - 1.0 - log_ratios
            ).mean()

            ratio_approximate_kls.append(
                ratio_approx_kl.item()
            )

            # ------------------------------------------
            # PPO actor objective
            # ------------------------------------------

            unclipped = (
                ratios * advantages_tensor
            )

            clipped_objective = (
                torch.clamp(
                    ratios,
                    lower_bound,
                    upper_bound,
                )
                * advantages_tensor
            )

            actor_loss = -torch.minimum(
                unclipped,
                clipped_objective,
            ).mean()

            # ------------------------------------------
            # Critic objective
            # ------------------------------------------

            critic_loss = nn.functional.mse_loss(
                new_values,
                returns_tensor,
            )

            # ------------------------------------------
            # Entropy regularization
            # ------------------------------------------

            entropy_bonus = entropies.mean()

            # Separate policy and value objectives.
            policy_objective = (
                actor_loss
                - self.entropy_coefficient
                * entropy_bonus
            )

            value_objective = (
                self.value_coefficient
                * critic_loss
            )

            total_loss = (
                policy_objective
                + value_objective
            )

            self.optimizer.zero_grad(
                set_to_none=True
            )

            # ==========================================
            # ACTOR / ENCODER / CRITIC GRADIENT ANALYSIS
            # ==========================================

            # Policy gradient reaches:
            # Shared encoder + Actor head.

            policy_parameter_groups = (
                encoder_parameters
                + actor_parameters
            )

            policy_gradients = torch.autograd.grad(
                outputs=policy_objective,
                inputs=policy_parameter_groups,
                retain_graph=True,
                allow_unused=True,
            )

            encoder_count = len(
                encoder_parameters
            )

            policy_encoder_gradients = (
                policy_gradients[:encoder_count]
            )

            policy_actor_gradients = (
                policy_gradients[encoder_count:]
            )

            policy_encoder_gradient_norm = (
                self._calculate_gradient_norm(
                    policy_encoder_gradients
                )
            )

            policy_actor_gradient_norm = (
                self._calculate_gradient_norm(
                    policy_actor_gradients
                )
            )

            # Value gradient reaches:
            # Shared encoder + Critic head.

            value_parameter_groups = (
                encoder_parameters
                + critic_parameters
            )

            value_gradients = torch.autograd.grad(
                outputs=value_objective,
                inputs=value_parameter_groups,
                retain_graph=True,
                allow_unused=True,
            )

            value_encoder_gradients = (
                value_gradients[:encoder_count]
            )

            value_critic_gradients = (
                value_gradients[encoder_count:]
            )

            value_encoder_gradient_norm = (
                self._calculate_gradient_norm(
                    value_encoder_gradients
                )
            )

            value_critic_gradient_norm = (
                self._calculate_gradient_norm(
                    value_critic_gradients
                )
            )

            # ------------------------------------------
            # Backpropagate combined objective
            # ------------------------------------------

            total_loss.backward()

            # Measure combined gradients before clipping.
            combined_actor_gradient_norm = (
                self._calculate_parameter_gradient_norm(
                    actor_parameters
                )
            )

            combined_encoder_gradient_norm = (
                self._calculate_parameter_gradient_norm(
                    encoder_parameters
                )
            )

            combined_critic_gradient_norm = (
                self._calculate_parameter_gradient_norm(
                    critic_parameters
                )
            )

            # Preserve original actor gradient diagnostic.
            combined_actor_gradient_norms.append(
                combined_actor_gradient_norm
            )

            # Store separated gradient diagnostics.
            policy_actor_gradient_norms.append(
                policy_actor_gradient_norm
            )

            policy_encoder_gradient_norms.append(
                policy_encoder_gradient_norm
            )

            value_encoder_gradient_norms.append(
                value_encoder_gradient_norm
            )

            value_critic_gradient_norms.append(
                value_critic_gradient_norm
            )

            combined_encoder_gradient_norms.append(
                combined_encoder_gradient_norm
            )

            combined_critic_gradient_norms.append(
                combined_critic_gradient_norm
            )

            # ------------------------------------------
            # Global gradient norm and clipping
            # ------------------------------------------

            global_gradient_norm = (
                nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.max_grad_norm,
                )
            )

            global_gradient_norms.append(
                float(global_gradient_norm.item())
            )

            # ------------------------------------------
            # Optimizer update
            # ------------------------------------------

            self.optimizer.step()

            # ------------------------------------------
            # Existing post-update approximate KL
            # ------------------------------------------

            with torch.no_grad():

                updated_log_probs = []

                for transition in transitions:

                    updated_log_prob, _, _ = (
                        self.evaluate_batch_action(
                            states=transition["states"],
                            mmsi=transition["mmsi"],
                            selected_indices=transition[
                                "selected_indices"
                            ],
                        )
                    )

                    updated_log_probs.append(
                        updated_log_prob
                    )

                updated_log_probs = torch.stack(
                    updated_log_probs
                )

                approx_kl = (
                    old_log_probs - updated_log_probs
                ).mean().item()

            # ------------------------------------------
            # Store epoch metrics
            # ------------------------------------------

            policy_losses.append(
                actor_loss.item()
            )

            value_losses.append(
                critic_loss.item()
            )

            entropy_values.append(
                entropy_bonus.item()
            )

            approximate_kls.append(
                approx_kl
            )

        # ----------------------------------------------
        # Actor parameter changes
        # ----------------------------------------------

        actor_parameters_after = (
            self._get_actor_parameters()
        )

        parameter_diagnostics = (
            self._calculate_parameter_diagnostics(
                actor_parameters_before,
                actor_parameters_after,
            )
        )

        # ----------------------------------------------
        # Final PPO metrics
        # ----------------------------------------------

        results = {

            "actor_loss": float(
                np.mean(policy_losses)
            ),

            "critic_loss": float(
                np.mean(value_losses)
            ),

            "entropy": float(
                np.mean(entropy_values)
            ),

            "approx_kl": float(
                np.mean(approximate_kls)
            ),

            "mean_reward": float(
                rewards.mean()
            ),

            "transitions": len(transitions),

            # Original actor gradient metric.
            "actor_gradient_norm": float(
                np.mean(combined_actor_gradient_norms)
            ),

            # Advantage diagnostics.
            **raw_advantage_diagnostics,

            **normalized_advantage_diagnostics,

            # Probability ratio diagnostics.
            "ratio_mean": float(
                np.mean(ratio_means)
            ),

            "ratio_std": float(
                np.mean(ratio_stds)
            ),

            "ratio_min": float(
                np.min(ratio_mins)
            ),

            "ratio_max": float(
                np.max(ratio_maxes)
            ),

            "clip_fraction": float(
                np.mean(clip_fractions)
            ),

            "lower_clip_fraction": float(
                np.mean(lower_clip_fractions)
            ),

            "upper_clip_fraction": float(
                np.mean(upper_clip_fractions)
            ),

            "approx_kl_ratio_estimator": float(
                np.mean(ratio_approximate_kls)
            ),

            # Separated gradient diagnostics.
            "policy_actor_gradient_norm": float(
                np.mean(policy_actor_gradient_norms)
            ),

            "policy_encoder_gradient_norm": float(
                np.mean(policy_encoder_gradient_norms)
            ),

            "value_encoder_gradient_norm": float(
                np.mean(value_encoder_gradient_norms)
            ),

            "value_critic_gradient_norm": float(
                np.mean(value_critic_gradient_norms)
            ),

            # Combined gradients before clipping.
            "combined_actor_gradient_norm": float(
                np.mean(combined_actor_gradient_norms)
            ),

            "combined_encoder_gradient_norm": float(
                np.mean(combined_encoder_gradient_norms)
            ),

            "combined_critic_gradient_norm": float(
                np.mean(combined_critic_gradient_norms)
            ),

            "global_gradient_norm": float(
                np.mean(global_gradient_norms)
            ),
            **critic_prediction_diagnostics,
        }

        results.update(
            parameter_diagnostics
        )

        results.update(
            distribution_diagnostics
        )

        results.update(
            selection_diagnostics
        )

        return results

    
    # Save and load policy
    

    def save(self, path):

        torch.save(
            {
                "policy_state_dict": (
                    self.policy.state_dict()
                ),
                "optimizer_state_dict": (
                    self.optimizer.state_dict()
                ),
            },
            path,
        )

    def load(self, path):

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True,
        )

        self.policy.load_state_dict(
            checkpoint["policy_state_dict"]
        )

        if "optimizer_state_dict" in checkpoint:

            self.optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )
