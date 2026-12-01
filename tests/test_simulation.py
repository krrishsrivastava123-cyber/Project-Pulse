
from src.pulse.config import SimulationConfig
from src.pulse.engine import PulseModel


def create_test_config():

    return SimulationConfig(
        population_size=100,
        initial_adoption_rate=0.08,
        simulation_steps=10,
        random_seed=42,
        attachment_edges=3,
        social_influence=0.60,
        base_exposure_probability=0.12,
    )


def test_model_initialization():

    model = PulseModel(create_test_config())

    assert len(model.population) == 100
    assert model.time_step == 0


def test_initial_adopter_count():

    model = PulseModel(create_test_config())

    adopters = [
        agent for agent in model.population
        if agent.privately_adopted
    ]

    assert len(adopters) == 8


def test_initial_adopters_are_aware():

    model = PulseModel(create_test_config())

    adopters = [
        agent for agent in model.population
        if agent.privately_adopted
    ]

    assert all(agent.aware for agent in adopters)


def test_network_population():

    model = PulseModel(create_test_config())

    assert (
        model.network.graph.number_of_nodes()
        == 100
    )


def test_single_simulation_step():

    model = PulseModel(create_test_config())

    metrics = model.step()

    assert model.time_step == 1
    assert metrics["time_step"] == 1


def test_simulation_history():

    model = PulseModel(create_test_config())

    history = model.run(steps=10)

    assert len(history) == 11
    assert history[-1]["time_step"] == 10


def test_metrics_are_bounded():

    model = PulseModel(create_test_config())

    history = model.run(steps=10)

    for record in history:

        assert 0 <= record["aware_rate"] <= 1
        assert 0 <= record["adoption_rate"] <= 1
        assert 0 <= record["expression_rate"] <= 1
        assert 0 <= record["sharing_rate"] <= 1
        assert 0 <= record["action_rate"] <= 1

        assert -1 <= record["mean_belief"] <= 1


def test_awareness_does_not_decrease():

    model = PulseModel(create_test_config())

    history = model.run(steps=10)

    awareness = [
        record["aware_count"]
        for record in history
    ]

    for previous, current in zip(
        awareness,
        awareness[1:]
    ):
        assert current >= previous


def test_reproducibility():

    model_a = PulseModel(create_test_config())
    model_b = PulseModel(create_test_config())

    history_a = model_a.run(steps=10)
    history_b = model_b.run(steps=10)

    assert history_a == history_b


def test_zero_step_run():

    model = PulseModel(create_test_config())

    history = model.run(steps=0)

    assert len(history) == 1
    assert history[0]["time_step"] == 0
