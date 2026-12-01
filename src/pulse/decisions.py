
import math


def clamp(value, minimum=0.0, maximum=1.0):
    return max(minimum, min(maximum, value))


def sigmoid(value):

    value = max(-30.0, min(30.0, value))

    return 1.0 / (1.0 + math.exp(-value))


def calculate_cognitive_score(agent, message):

    # Convert belief from -1..+1 to 0..1.
    # A belief aligned with the message produces a higher score.
    alignment = agent.belief * message.position

    return clamp((alignment + 1.0) / 2.0)


def calculate_identity_score(agent, message):

    alignment = agent.belief * message.position

    identity_strength = agent.traits["identity_strength"]

    return clamp(
        0.5 + 0.5 * alignment * identity_strength
        * message.identity_relevance
    )


def calculate_emotional_score(agent, message):

    susceptibility = agent.traits["susceptibility"]

    return clamp(
        0.5
        + 0.5
        * susceptibility
        * message.emotional_intensity
        * message.position
    )


def calculate_decision_score(
    agent,
    message,
    moral_score: float,
    social_score: float,
    personal_utility: float,
    weights: dict
):
    """
    Calculate the weighted decision score.

    All component scores must be between 0 and 1.
    The weights are normalized automatically.
    """

    components = {
        "cognitive": calculate_cognitive_score(agent, message),
        "moral": clamp(moral_score),
        "social": clamp(social_score),
        "personal": clamp(personal_utility),
        "identity": calculate_identity_score(agent, message),
        "emotional": calculate_emotional_score(agent, message),
    }

    if set(weights.keys()) != set(components.keys()):
        raise ValueError(
            "Decision weights must contain exactly the six components."
        )

    if any(weight < 0 for weight in weights.values()):
        raise ValueError("Decision weights cannot be negative.")

    total_weight = sum(weights.values())

    if total_weight <= 0:
        raise ValueError("Total decision weight must be positive.")

    normalized_weights = {
        key: value / total_weight
        for key, value in weights.items()
    }

    score = sum(
        components[key] * normalized_weights[key]
        for key in components
    )

    return {
        "score": clamp(score),
        "components": components,
        "normalized_weights": normalized_weights,
    }


def adoption_probability(
    agent,
    decision_score: float,
    sensitivity: float = 8.0
):
    """
    Convert the decision score into an adoption probability.

    Individual adoption thresholds differ between agents.
    """

    if sensitivity <= 0:
        raise ValueError("Sensitivity must be positive.")

    difference = (
        decision_score - agent.adoption_threshold
    )

    probability = sigmoid(sensitivity * difference)

    return clamp(probability)
