
import numpy as np


def clamp(value, minimum=0.0, maximum=1.0):
    return max(minimum, min(maximum, value))


def update_intention(agent, decision_score: float):
    agent.intention = clamp(decision_score)
    return agent.intention


def attempt_adoption(agent, probability, rng: np.random.Generator):
    if not agent.aware:
        return False

    if agent.privately_adopted:
        return True

    if agent.adoption_attempted:
        return False

    agent.adoption_attempted = True
    probability = clamp(probability)

    if rng.random() < probability:
        agent.privately_adopted = True
        return True

    return False


def reconsider_position(agent, contradictory_evidence, rng):
    if not agent.privately_adopted:
        return False

    contradictory_evidence = clamp(contradictory_evidence)
    flexibility = agent.traits["cognitive_flexibility"]

    probability = contradictory_evidence * flexibility * 0.25

    if rng.random() < probability:
        agent.privately_adopted = False
        agent.publicly_expressed = False
        agent.shared_information = False
        agent.performed_action = False
        return True

    return False


def attempt_public_expression(agent, expression_threshold, rng):
    if not agent.privately_adopted:
        return False

    if agent.publicly_expressed:
        return True

    if agent.expression_attempted:
        return False

    agent.expression_attempted = True

    conformity = agent.traits["conformity"]
    reactance = agent.traits["reactance"]
    identity = agent.traits["identity_strength"]

    probability = (
        0.35 * agent.intention
        + 0.30 * conformity
        + 0.35 * identity
        - 0.20 * reactance
    )

    probability = clamp(probability)

    if agent.intention < expression_threshold:
        probability *= 0.25

    if rng.random() < probability:
        agent.publicly_expressed = True
        return True

    return False


def attempt_sharing(agent, sharing_threshold, rng):
    if not agent.privately_adopted:
        return False

    if agent.shared_information:
        return True

    if agent.sharing_attempted:
        return False

    agent.sharing_attempted = True

    impulsivity = agent.traits["impulsivity"]
    openness = agent.traits["openness"]

    probability = (
        0.50 * agent.intention
        + 0.25 * impulsivity
        + 0.25 * openness
    )

    probability = clamp(probability)

    if agent.intention < sharing_threshold:
        probability *= 0.25

    if rng.random() < probability:
        agent.shared_information = True
        return True

    return False


def attempt_action(agent, rng):
    if not agent.privately_adopted:
        return False

    if agent.performed_action:
        return True

    if agent.action_attempted:
        return False

    agent.action_attempted = True

    action_probability = (
        0.60 * agent.intention
        + 0.25 * agent.traits["risk_tolerance"]
        + 0.15 * agent.traits["openness"]
    )

    action_probability = clamp(action_probability)

    if rng.random() < action_probability:
        agent.performed_action = True
        return True

    return False
