
from typing import Optional
import numpy as np


def record_exposure(agent, message, time_step: int):
    """
    Record that an agent has encountered a message.
    Each message is stored once per exposure event.
    """

    agent.aware = True
    agent.exposure_count += 1

    agent.memory.append({
        "message_id": message.message_id,
        "source_id": message.source_id,
        "position": message.position,
        "evidence_strength": message.evidence_strength,
        "time_step": time_step,
        "recalled": True,
    })


def get_message_exposure_count(agent, message_id: str) -> int:

    return sum(
        1 for item in agent.memory
        if item["message_id"] == message_id
    )


def recall_probability(agent, message_id: str, current_step: int):
    """
    Estimate recall probability using memory recency,
    repetition and the agent's patience.

    This is a modelling assumption, not a measured
    psychological memory law.
    """

    relevant_memories = [
        item for item in agent.memory
        if item["message_id"] == message_id
    ]

    if not relevant_memories:
        return 0.0

    latest_exposure = max(
        item["time_step"]
        for item in relevant_memories
    )

    repetition_count = len(relevant_memories)
    time_elapsed = max(0, current_step - latest_exposure)

    recency = np.exp(-0.05 * time_elapsed)
    repetition_effect = min(1.0, 0.25 * repetition_count)

    patience_effect = (
        0.75 + 0.25 * agent.traits["patience"]
    )

    probability = (
        recency
        * (0.5 + repetition_effect)
        * patience_effect
    )

    return float(np.clip(probability, 0.0, 1.0))


def remember_or_forget(
    agent,
    message_id: str,
    current_step: int,
    rng: np.random.Generator
):
    """
    Sample whether the agent recalls a previously
    encountered message at the current time step.
    """

    probability = recall_probability(
        agent,
        message_id,
        current_step
    )

    recalled = bool(rng.random() < probability)

    for item in reversed(agent.memory):
        if item["message_id"] == message_id:
            item["recalled"] = recalled
            break

    return recalled


def get_source_trust(agent, source_id: str):

    # Unknown sources begin with neutral trust.
    return float(agent.source_trust.get(source_id, 0.5))


def update_source_trust(
    agent,
    source_id: str,
    perceived_reliability: float,
    learning_rate: float = 0.15
):
    """
    Update trust after the agent receives feedback
    about a source's reliability.

    perceived_reliability must be between 0 and 1.
    """

    if not 0 <= perceived_reliability <= 1:
        raise ValueError(
            "Perceived reliability must be between 0 and 1."
        )

    if not 0 < learning_rate <= 1:
        raise ValueError(
            "Learning rate must be greater than 0 and at most 1."
        )

    old_trust = get_source_trust(agent, source_id)

    new_trust = (
        old_trust
        + learning_rate
        * (perceived_reliability - old_trust)
    )

    agent.source_trust[source_id] = float(
        np.clip(new_trust, 0.0, 1.0)
    )

    return agent.source_trust[source_id]
