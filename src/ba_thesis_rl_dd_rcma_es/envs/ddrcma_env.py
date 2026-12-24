
import gymnasium as gym
import numpy as np

from ..actions import ComplexityAction
from ..features.context import ObservationContext
from ..features.observation_getter import ObservationGetter
from ..optimizer.ddrcma_controlled import DdCma
from ..problems import structural_complexity_target
from ..rewards import FitnessProgressReward, TerminalComplexityReward
from ..rl.expert import original_action


COLD_START_MODE = "before_first_action_min1"


class DdRcmaEnv(gym.Env):
    """Gymnasium environment for controlling dd-RCMA-ES model complexity k."""

    def __init__(
        self,
        func,
        x_opt: np.ndarray,
        xmean0: np.ndarray,
        sigma0: np.ndarray,
        feature_names: list[str],
        provider_classes: list[type],
        max_evals: int,
        target_fitness_gap: float | None = None,
        target_fitness_ratio: float = 1e-12,
        f_opt: float = 0.0,
        optimizer_kwargs: dict | None = None,
        resample_initial_distribution: bool = True,
        problem_factory = None,
        action_interval_scale: float = 0.0,
        alpha_k: float = 0.0,
        expert_guidance: bool = False,
    ):
        super().__init__()

        self.func = func
        self.x_opt = np.asarray(x_opt, dtype=float).copy()
        self.xmean0 = np.asarray(xmean0, dtype=float).copy()
        self.sigma0 = np.asarray(sigma0, dtype=float).copy()

        self.n = len(self.xmean0)
        if self.n < 3:
            raise ValueError("Dimension must be at least 3 for two retained directions.")
        self.max_evals = max_evals
        self.target_fitness_gap = target_fitness_gap
        self.target_fitness_ratio = target_fitness_ratio
        self.f_opt = float(f_opt)
        self.optimizer_kwargs = dict(optimizer_kwargs or {})
        self.resample_initial_distribution = resample_initial_distribution
        self.problem_factory = problem_factory
        self.action_interval_scale = float(action_interval_scale)
        self.alpha_k = float(alpha_k)
        self.expert_guidance = bool(expert_guidance)
        if not np.isfinite(self.alpha_k) or self.alpha_k < 0:
            raise ValueError("alpha_k must be finite and non-negative.")
        if not np.isfinite(self.action_interval_scale) or self.action_interval_scale < 0:
            raise ValueError("action_interval_scale must be finite and non-negative.")

        if self.x_opt.shape != (self.n,) or self.sigma0.shape != (self.n,):
            raise ValueError("Invalid optimizer vector dimensions.")
        if max_evals <= 0:
            raise ValueError("Invalid evaluation budget.")
        if target_fitness_gap is not None and (not np.isfinite(target_fitness_gap) or target_fitness_gap <= 0):
            raise ValueError("Invalid target fitness gap.")
        if not np.isfinite(target_fitness_ratio) or not 0 < target_fitness_ratio < 1:
            raise ValueError("Invalid target fitness ratio.")
        if not np.isfinite(self.f_opt):
            raise ValueError("Invalid optimal fitness.")
        if not np.all(np.isfinite(self.xmean0)) or not np.all(np.isfinite(self.sigma0)):
            raise ValueError("Initial distribution must be finite.")
        if np.any(self.sigma0 <= 0):
            raise ValueError("Initial sigma must be positive.")

        self.observation_getter = ObservationGetter(
            feature_names=feature_names,
            provider_classes=provider_classes,
        )

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_getter.observation_size,),
            dtype=np.float32,
        )

        self.action_space = gym.spaces.MultiDiscrete([3, 3])

        self.es = None
        self.actions = None
        self.reward_tracker = None
        self.complexity_reward = None
        self._finished = False
        self._episode_count = 0

    def _make_context(self, last_action=None, previous_f_values=None):
        es = self.es
        model = es.model

        k_plus = model.klong
        k_minus = model.kshort

        # The same complexity bounds apply during and after cold start.
        # F14/F15 are still zero until a real covariance projection is available.
        q_plus, q_minus = self.actions.candidate_counts(k_plus, k_minus, n=self.n)

        eigenvalues = model.eigenvalues_pre_projection
        gamma_star = model.gamma_star
        projection_available = eigenvalues is not None and es.flg_c_update

        if eigenvalues is None:
            eigenvalues = np.ones(self.n)
            gamma_star = 1.0

        return ObservationContext(
            es=es,
            iteration=es.t,
            n=self.n,
            k_plus=k_plus,
            k_minus=k_minus,
            s_plus=model.S[-k_plus:].copy() if k_plus > 0 else np.empty(0),
            s_minus=model.S[:k_minus].copy(),
            f_values=es.arf.copy() if es.t > 0 else None,
            previous_f_values=previous_f_values,
            last_action=last_action,
            eigenvalues_pre_projection=eigenvalues.copy(),
            gamma_star=gamma_star,
            q_plus=q_plus,
            q_minus=q_minus,
            beta_current=1.0 / es.beta,
            beta_used=es.beta_used,
            d_before=es.d_before.copy(),
            d_after=es.d_after.copy(),
            projection_available=projection_available,
        )

    def reset(self, *, seed=None, options=None, on_iteration=None, on_initial=None):
        super().reset(seed=seed)

        if self.problem_factory is not None:
            problem = self.problem_factory()

            self.func = problem
            self.x_opt = np.asarray(problem.x_opt, dtype=float).copy()
            xmean0, sigma0 = problem.get_initial_distribution()
            self.f_opt = float(problem.f_opt)

        else:
            xmean0 = self.xmean0
            sigma0 = self.sigma0

            if self.resample_initial_distribution and self._episode_count > 0:
                sampler = getattr(self.func, "sample_initial_distribution", None)

                if callable(sampler):
                    xmean0, sigma0 = sampler()

        xmean0 = np.asarray(xmean0, dtype=float)
        sigma0 = np.asarray(sigma0, dtype=float)

        if xmean0.shape != (self.n,) or sigma0.shape != (self.n,):
            raise ValueError("Invalid sampled initial distribution.")
        if not np.all(np.isfinite(xmean0)) or not np.all(np.isfinite(sigma0)):
            raise ValueError("Sampled initial distribution must be finite.")
        if np.any(sigma0 <= 0):
            raise ValueError("Sampled initial sigma must be positive.")
        if self.x_opt.shape != (self.n,) or not np.all(np.isfinite(self.x_opt)):
            raise ValueError("Invalid problem optimum.")
        
        self.initial_fvalue = float(self.func(xmean0.reshape((1, -1)))[0])
        if not np.isfinite(self.initial_fvalue) or self.initial_fvalue <= self.f_opt:
            raise ValueError("Invalid initial fitness.")

        if self.target_fitness_gap is None:
            self.target_fvalue = self.f_opt + self.target_fitness_ratio * (self.initial_fvalue - self.f_opt)
        else:
            self.target_fvalue = self.f_opt + self.target_fitness_gap
        self.best_fitness = float("inf")
        
        self.last_valid_distance = float(np.linalg.norm(xmean0 - self.x_opt))
        if not np.isfinite(self.last_valid_distance):
            raise ValueError("Non-finite initial distance.")

        self.es = DdCma(func=self.func, xmean0=xmean0.copy(), sigma0=sigma0.copy(), **self.optimizer_kwargs)

        if self.max_evals < self.es.lam:
            raise ValueError("max_evals must allow at least one generation.")

        # Match the original: reserve one neutral direction on each side
        # from the start. The optimizer still stalls C decomposition during
        # cold start, but uses the learning rates for k_plus = k_minus = 1.
        model = self.es.model
        self.actions = ComplexityAction(k_max=model.kmax)
        self._expert_last_increase_wait = model.t_wait
        if not self.es.flg_c_update and (model.klong, model.kshort) != (1, 1):
            model.set_complexity(1, 1)
        if min(model.klong, model.kshort) < 1:
            raise ValueError("Initial complexity must be at least one per side.")

        # Reset the target and the averaging state for each sampled problem.
        self.complexity_reward = None
        if self.alpha_k > 0:
            target = structural_complexity_target(
                getattr(self.func, "name", None),
                getattr(self.func, "k_f", None),
                getattr(self.func, "condition_number", None),
                model.kmax,
            )
            self.complexity_reward = TerminalComplexityReward(target, self.alpha_k)

        self.reward_tracker = FitnessProgressReward(
            initial_gap=self.initial_fvalue - self.f_opt,
            target_gap=self.target_fvalue - self.f_opt,
            max_evals=self.max_evals,
        )

        self._finished = False
        self._episode_count += 1

        context = self._make_context()
        self.observation_getter.reset(context)
        observation = self.observation_getter.get()

        if on_initial is not None:
            on_initial()

        # Run the autonomous prefix before exposing the first policy state.
        # Update all observations and reward bookkeeping on every iteration.
        self._cold_start_reward = 0.0
        self._cold_start_terminal = None
        self._cold_start_evals = 0
        self._cold_start_iterations = 0
        terminated = truncated = False
        info = {"n_evals": 0, "distance": self.last_valid_distance, "success": False}
        while not self.es.flg_c_update and not self._finished:
            observation, reward, terminated, truncated, info = self._step_iteration(None)
            self._cold_start_iterations += 1
            self._cold_start_reward += reward
            if on_iteration is not None:
                on_iteration(info, None)
            if terminated or truncated:
                self._cold_start_terminal = (observation.copy(), terminated, truncated, dict(info))
                break

        self._cold_start_evals = self.es.neval
        return observation, {
            **info,
            "cold_start_evals": self._cold_start_evals,
            "cold_start_iterations": self._cold_start_iterations,
            "terminated": terminated,
            "truncated": truncated,
        }


    def step(self, action, *, on_iteration=None):
        if self.es is None:
            raise RuntimeError("Call reset() before step().")

        # Gymnasium reset cannot return a terminal transition. If the target,
        # budget or a numerical failure ended the autonomous prefix, deliver
        # its result exactly once without applying a sampled policy action.
        if self._cold_start_terminal is not None:
            observation, terminated, truncated, info = self._cold_start_terminal
            self._cold_start_terminal = None
            info.update(step_n_evals=0, optimizer_iterations=0, action=None,
                        cold_start_evals=self._cold_start_evals)
            info.update(getattr(self.func, "training_metadata", {}))
            self._record_complexity_reward(info, terminated, truncated)
            if self.expert_guidance:
                info["expert_action"] = None
            return observation, float(self._cold_start_reward), terminated, truncated, info
        if self._finished:
            raise RuntimeError("Call reset() before step().")

        es = self.es
        model = es.model
        # Label the state corresponding to the rollout observation, not the
        # state produced by the sampled PPO action.
        if self.expert_guidance:
            expert_action = original_action(model, model.t_wait - self._expert_last_increase_wait)
        action = self.actions.decode_action(action)

        # apply action once, then keep the resulting complexity fixed
        k_plus, k_minus = self.actions.apply(action, model.klong, model.kshort)
        if self.expert_guidance and (k_plus > model.klong or k_minus > model.kshort):
            self._expert_last_increase_wait = model.t_wait
        model.set_complexity(k_plus, k_minus)

        interval = 1
        if self.action_interval_scale > 0:
            interval = max(1, int(np.ceil(
                self.action_interval_scale * model.t_wait_for_next_decrease
            )))

        evals_before = es.neval
        # The prefix is independent of the policy. Include its reward once
        # so episode returns retain the original full-run definition.
        reward = self._cold_start_reward
        cold_start_evals = self._cold_start_evals
        self._cold_start_reward = 0.0
        self._cold_start_evals = 0
        for i in range(interval):
            # Only the first iteration contains an actual policy decision.
            observation, iteration_reward, terminated, truncated, info = self._step_iteration(
                action if i == 0 else None
            )
            reward += iteration_reward

            if on_iteration is not None:
                on_iteration(info, action if i == 0 else None)

            if terminated or truncated:
                break

        info["step_n_evals"] = es.neval - evals_before
        info["optimizer_iterations"] = i + 1
        info["action"] = action.copy()
        if self.expert_guidance:
            info["expert_action"] = expert_action
        info["cold_start_evals"] = cold_start_evals
        info.update(getattr(self.func, "training_metadata", {}))

        reward += self._record_complexity_reward(info, terminated, truncated)
        return observation, float(reward), terminated, truncated, info

    def _record_complexity_reward(self, info, terminated, truncated) -> float:
        tracker = self.complexity_reward
        if tracker is None:
            return 0.0

        # Actual evaluations after the autonomous cold-start prefix only.
        # All generations in a decision interval use the same retained ranks.
        tracker.record_interval(info["k_plus"], info["k_minus"], info["step_n_evals"])
        bonus = tracker.bonus(episode_end=terminated or truncated,
                              numerical_failure=bool(info["failure_reason"]))
        info.update(target_k_plus=tracker.target[0], target_k_minus=tracker.target[1],
                    mean_complexity_score=tracker.mean_score, complexity_bonus=bonus)
        return bonus

    def _step_iteration(self, action):
        es = self.es
        model = es.model
        k_plus, k_minus = model.klong, model.kshort
        previous_f_values = es.arf.copy() if es.t > 0 else None

        # optimization step
        previous_observation = self.observation_getter.get().copy()

        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                es.onestep()

                for name, values in (
                    ("xmean", es.xmean),
                    ("sigma", es.sigma),
                    ("D", es.D),
                    ("arf", es.arf),
                    ("arx", es.arx),
                    ("pc", es.pc),
                    ("pdc", es.pdc),
                    ("covariance eigenvalues", model.S),
                    ("covariance directions", model.V),
                ):
                    if not np.all(np.isfinite(values)):
                        raise FloatingPointError(f"Non-finite {name}")

                distance = float(np.linalg.norm(es.xmean - self.x_opt))
                if not np.isfinite(distance):
                    raise FloatingPointError("Non-finite distance")

                # update observation
                context = self._make_context(last_action=action, previous_f_values=previous_f_values)
                self.observation_getter.update_after_tell(context)
                observation = self.observation_getter.get()

                if not np.all(np.isfinite(observation)):
                    raise FloatingPointError("Non-finite observation")

                # calculate reward only after successful numerical checks
                best_fitness = min(self.best_fitness, float(np.min(es.arf)))
                # A budget ending between full generations is also terminal
                # for the finite-horizon reward, even when Gym reports truncation.
                episode_end = (best_fitness <= self.target_fvalue
                               or es.neval + es.lam > self.max_evals)
                reward = self.reward_tracker.record_step(
                    best_gap=best_fitness - self.f_opt,
                    n_evals=es.neval,
                    episode_end=episode_end,
                )

        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            reward = self.reward_tracker.record_failure(es.neval)
            self._finished = True

            info = {
                "n_evals": es.neval,
                "iteration": es.t,
                "k_plus": k_plus,
                "k_minus": k_minus,
                "distance": self.last_valid_distance,
                "success": False,
                "failure_reason": f"{type(exc).__name__}: {exc}",
            }

            return previous_observation, float(reward), True, False, info

        self.last_valid_distance = distance

        generation_best = float(np.min(es.arf))
        self.best_fitness = min(self.best_fitness, generation_best)

        terminated = bool(self.best_fitness <= self.target_fvalue)
        truncated = not terminated and es.neval + es.lam > self.max_evals

        info = {
            "n_evals": es.neval,
            "iteration": es.t,
            # Complexity actually used for this generation, including the
            # final diagonal-only generation that activates covariance updates.
            "k_plus": k_plus,
            "k_minus": k_minus,
            "distance": distance,
            "success": terminated,
            "failure_reason": "",
            "best_fitness": self.best_fitness,
        }

        if terminated or truncated:
            self._finished = True

        return observation, float(reward), terminated, truncated, info
