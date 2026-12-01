
import math


def sigmoid(value: float) -> float:

    # Prevent numerical overflow.
    value = max(-30.0, min(30.0, value))

    return 1.0 / (1.0 + math.exp(-value))


def clamp(value: float, minimum=0.0, maximum=1.0):

    return max(minimum, min(maximum, value))


def update_belief(
    agent,
    message,
    source_trust: float,
    repetition_discount: float,
    learning_rate: float
):

    # The agent's existing belief is represented on a -1 to +1 scale.
    current_belief = clamp(
        (agent.belief + 1.0) / 2.0
    )

    # Convert belief probability into log odds.
    epsilon = 1e-6

    current_belief = clamp(
        current_belief,
        epsilon,
        1.0 - epsilon
    )

    log_odds = math.log(
        current_belief / (1.0 - current_belief)
    )

    # Repeated exposure is discounted.
    repetition_factor = repetition_discount ** max(
        0,
        agent.exposure_count - 1
    )

    analytical_weight = (
        0.5 + agent.traits["analytical_thinking"]
    )

    flexibility_weight = (
        0.5 + agent.traits["cognitive_flexibility"]
    )

    effective_evidence = (
        message.evidence_strength
        * message.source_credibility
        * source_trust
        * repetition_factor
        * analytical_weight
        * flexibility_weight
    )

    # Contradictory evidence can move belief in the opposite direction.
    direction = message.position

    updated_log_odds = (
        log_odds
        + learning_rate
        * effective_evidence
        * direction
        * 2.0
    )

    updated_probability = sigmoid(updated_log_odds)

    # Convert probability back to -1 to +1.
    updated_belief = (
        2.0 * updated_probability
    ) - 1.0

    # Confidence increases with evidence exposure.
    confidence_gain = (
        effective_evidence * learning_rate
    )

    agent.uncertainty = clamp(
        agent.uncertainty - confidence_gain * 0.5
    )

    agent.belief = clamp(
        updated_belief,
        -1.0,
        1.0
    )

    agent.evidence_strength = clamp(
        agent.evidence_strength + effective_evidence * 0.1
    )

    return agent.belief
