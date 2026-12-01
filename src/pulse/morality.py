
import math


MORAL_CATEGORIES = [
    "care",
    "fairness",
    "loyalty",
    "authority",
    "sanctity",
    "liberty",
]


def moral_alignment(agent, message):

    if not message.moral_cues:
        return 0.0

    agent_values = []
    message_values = []

    for category in MORAL_CATEGORIES:

        agent_values.append(
            agent.moral_values[category]
        )

        message_values.append(
            message.moral_cues.get(category, 0.0)
        )

    dot_product = sum(
        a * b
        for a, b in zip(agent_values, message_values)
    )

    magnitude_agent = math.sqrt(
        sum(value ** 2 for value in agent_values)
    )

    magnitude_message = math.sqrt(
        sum(value ** 2 for value in message_values)
    )

    if magnitude_agent == 0 or magnitude_message == 0:
        return 0.0

    similarity = (
        dot_product
        / (magnitude_agent * magnitude_message)
    )

    return max(-1.0, min(1.0, similarity))


def moral_conflict(agent, message):

    if not message.moral_cues:
        return 0.0

    alignment = moral_alignment(agent, message)

    return 1.0 - alignment
