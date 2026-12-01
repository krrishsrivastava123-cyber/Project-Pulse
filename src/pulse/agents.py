
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


TRAIT_NAMES = [
    "susceptibility",
    "trust_propensity",
    "conformity",
    "reactance",
    "cognitive_flexibility",
    "risk_tolerance",
    "empathy",
    "analytical_thinking",
    "openness",
    "patience",
    "impulsivity",
    "identity_strength",
]

MORAL_VALUES = [
    "care",
    "fairness",
    "loyalty",
    "authority",
    "sanctity",
    "liberty",
]


@dataclass
class Agent:

    agent_id: int

    traits: Dict[str, float]

    moral_values: Dict[str, float]

    # Cognitive state
    belief: float = 0.0
    uncertainty: float = 0.5
    evidence_strength: float = 0.0

    # Information awareness
    aware: bool = False
    exposure_count: int = 0

    # Private decision
    privately_adopted: bool = False
    adoption_threshold: float = 0.5
    adoption_attempted: bool = False

    # Intention
    intention: float = 0.0

    # Observable behaviour
    publicly_expressed: bool = False
    shared_information: bool = False
    performed_action: bool = False

    # Behaviour attempt tracking
    expression_attempted: bool = False
    sharing_attempted: bool = False
    action_attempted: bool = False

    # Memory and source evaluation
    memory: List[dict] = field(default_factory=list)
    source_trust: Dict[str, float] = field(default_factory=dict)


def generate_agent(
    agent_id: int,
    rng: np.random.Generator
) -> Agent:

    traits = {
        name: float(rng.beta(2.0, 2.0))
        for name in TRAIT_NAMES
    }

    moral_values = {
        name: float(rng.beta(2.0, 2.0))
        for name in MORAL_VALUES
    }

    adoption_threshold = float(
        rng.uniform(0.35, 0.75)
    )

    return Agent(
        agent_id=agent_id,
        traits=traits,
        moral_values=moral_values,
        adoption_threshold=adoption_threshold,
    )


def generate_population(
    population_size: int,
    seed: int = 42
) -> List[Agent]:

    if population_size < 1:
        raise ValueError(
            "Population size must be positive."
        )

    rng = np.random.default_rng(seed)

    population = [
        generate_agent(i, rng)
        for i in range(population_size)
    ]

    return population
