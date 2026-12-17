from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ObservationContext:

    # current optimizer state
    es: Any
    iteration: int
    n: int
    k_plus: int
    k_minus: int
    
    # previous signed PPO action (F3, F4)
    last_action: np.ndarray | None = None
    
    # retained eigenvalues (F7-F12)
    s_plus: np.ndarray | None = None
    s_minus: np.ndarray | None = None

    # population progress (F13)
    f_values: np.ndarray | None = None
    previous_f_values: np.ndarray | None = None

    # projection information and additional candidate directions (F14-F15)
    eigenvalues_pre_projection: np.ndarray | None = None
    gamma_star: float | None = None
    q_plus: int = 0
    q_minus: int = 0

    # optional diagonal adaptation
    beta_current: float | None = None
    beta_used: float | None = None
    d_before: np.ndarray | None = None
    d_after: np.ndarray | None = None

    projection_available: bool = True
