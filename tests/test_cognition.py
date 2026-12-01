
from src.pulse.agents import generate_population
from src.pulse.messages import InformationMessage
from src.pulse.cognition import update_belief
from src.pulse.morality import moral_alignment


def create_message(position):

    return InformationMessage(
        message_id="MSG001",
        content="A sample information message",
        position=position,
        evidence_strength=0.8,
        source_id="SOURCE001",
        source_credibility=0.9,
        emotional_intensity=0.5,
        identity_relevance=0.5,
        moral_cues={
            "care": 0.8,
            "fairness": 0.7,
            "liberty": 0.6,
        }
    )


def test_message_validation():

    message = create_message(1.0)
    message.validate()


def test_invalid_message_position():

    message = create_message(1.0)
    message.position = 2.0

    try:
        message.validate()
    except ValueError:
        return

    assert False, "Invalid message position was accepted."


def test_belief_changes_with_evidence():

    agent = generate_population(1, seed=42)[0]
    agent.belief = 0.0
    agent.exposure_count = 1

    message = create_message(1.0)

    original_belief = agent.belief

    update_belief(
        agent,
        message,
        source_trust=1.0,
        repetition_discount=0.65,
        learning_rate=0.25
    )

    assert agent.belief > original_belief


def test_opposing_evidence():

    agent = generate_population(1, seed=42)[0]
    agent.belief = 0.0
    agent.exposure_count = 1

    message = create_message(-1.0)

    update_belief(
        agent,
        message,
        source_trust=1.0,
        repetition_discount=0.65,
        learning_rate=0.25
    )

    assert agent.belief < 0.0


def test_moral_alignment_is_bounded():

    agent = generate_population(1, seed=42)[0]
    message = create_message(1.0)

    alignment = moral_alignment(agent, message)

    assert -1.0 <= alignment <= 1.0


def test_empty_moral_cues_are_neutral():

    agent = generate_population(1, seed=42)[0]
    message = create_message(1.0)
    message.moral_cues = {}

    assert moral_alignment(agent, message) == 0.0
