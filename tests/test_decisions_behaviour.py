
import numpy as np
import pytest

from src.pulse.agents import generate_population
from src.pulse.messages import InformationMessage

from src.pulse.memory import (
    record_exposure,
    get_message_exposure_count,
    recall_probability,
    get_source_trust,
    update_source_trust,
)

from src.pulse.decisions import (
    calculate_decision_score,
    adoption_probability,
)

from src.pulse.behaviour import (
    attempt_adoption,
    attempt_public_expression,
    attempt_sharing,
    attempt_action,
    reconsider_position,
)


WEIGHTS = {
    "cognitive": 0.25,
    "moral": 0.20,
    "social": 0.20,
    "personal": 0.15,
    "identity": 0.10,
    "emotional": 0.10,
}


def create_message():

    return InformationMessage(
        message_id="MSG001",
        content="Sample information",
        position=1.0,
        evidence_strength=0.8,
        source_id="SOURCE001",
        source_credibility=0.9,
        emotional_intensity=0.7,
        identity_relevance=0.8,
        moral_cues={
            "care": 0.8,
            "fairness": 0.7,
        }
    )


# -----------------------------------------
# MEMORY TESTS
# -----------------------------------------

def test_record_exposure():

    agent = generate_population(1, seed=42)[0]
    message = create_message()

    record_exposure(agent, message, 1)

    assert agent.aware is True
    assert agent.exposure_count == 1
    assert len(agent.memory) == 1


def test_repeated_exposure():

    agent = generate_population(1, seed=42)[0]
    message = create_message()

    record_exposure(agent, message, 1)
    record_exposure(agent, message, 2)

    assert get_message_exposure_count(
        agent, "MSG001"
    ) == 2


def test_recall_probability():

    agent = generate_population(1, seed=42)[0]
    message = create_message()

    assert recall_probability(
        agent, "MSG001", 1
    ) == 0.0

    record_exposure(agent, message, 1)

    probability = recall_probability(
        agent, "MSG001", 1
    )

    assert 0 < probability <= 1


def test_source_trust():

    agent = generate_population(1, seed=42)[0]

    assert get_source_trust(
        agent, "SOURCE001"
    ) == 0.5

    updated = update_source_trust(
        agent,
        "SOURCE001",
        perceived_reliability=1.0
    )

    assert updated > 0.5


def test_invalid_source_reliability():

    agent = generate_population(1, seed=42)[0]

    with pytest.raises(ValueError):

        update_source_trust(
            agent,
            "SOURCE001",
            perceived_reliability=1.5
        )


# -----------------------------------------
# DECISION TESTS
# -----------------------------------------

def test_decision_score():

    agent = generate_population(1, seed=42)[0]
    message = create_message()

    result = calculate_decision_score(
        agent=agent,
        message=message,
        moral_score=0.8,
        social_score=0.7,
        personal_utility=0.6,
        weights=WEIGHTS
    )

    assert 0 <= result["score"] <= 1
    assert len(result["components"]) == 6


def test_adoption_probability():

    agent = generate_population(1, seed=42)[0]

    probability = adoption_probability(
        agent,
        decision_score=0.8
    )

    assert 0 <= probability <= 1


# -----------------------------------------
# ADOPTION TESTS
# -----------------------------------------

def test_unaware_agent_cannot_adopt():

    agent = generate_population(1, seed=42)[0]

    rng = np.random.default_rng(42)

    result = attempt_adoption(
        agent,
        probability=1.0,
        rng=rng
    )

    assert result is False
    assert agent.privately_adopted is False


def test_aware_agent_can_adopt():

    agent = generate_population(1, seed=42)[0]

    agent.aware = True

    rng = np.random.default_rng(42)

    result = attempt_adoption(
        agent,
        probability=1.0,
        rng=rng
    )

    assert result is True
    assert agent.privately_adopted is True


# -----------------------------------------
# BEHAVIOUR TESTS
# -----------------------------------------

def test_behaviour_requires_adoption():

    agent = generate_population(1, seed=42)[0]

    rng = np.random.default_rng(42)

    assert attempt_public_expression(
        agent, 0.5, rng
    ) is False

    assert attempt_sharing(
        agent, 0.5, rng
    ) is False

    assert attempt_action(
        agent, rng
    ) is False


def test_adopted_agent_can_express_and_share():

    agent = generate_population(1, seed=42)[0]

    agent.aware = True
    agent.privately_adopted = True
    agent.intention = 1.0

    # Set traits to make the outcomes deterministic.
    agent.traits["conformity"] = 1.0
    agent.traits["identity_strength"] = 1.0
    agent.traits["reactance"] = 0.0
    agent.traits["impulsivity"] = 1.0
    agent.traits["openness"] = 1.0
    agent.traits["risk_tolerance"] = 1.0

    rng = np.random.default_rng(42)

    assert attempt_public_expression(
        agent, 0.0, rng
    ) is True

    assert attempt_sharing(
        agent, 0.0, rng
    ) is True

    assert attempt_action(
        agent, rng
    ) is True


def test_reconsideration_requires_adoption():

    agent = generate_population(1, seed=42)[0]

    rng = np.random.default_rng(42)

    result = reconsider_position(
        agent,
        contradictory_evidence=1.0,
        rng=rng
    )

    assert result is False
