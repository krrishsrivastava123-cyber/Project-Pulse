
from copy import deepcopy

import numpy as np

from src.pulse.config import SimulationConfig
from src.pulse.agents import generate_population
from src.pulse.network import SocialNetwork
from src.pulse.messages import InformationMessage

from src.pulse.memory import (
    record_exposure,
    get_source_trust,
)

from src.pulse.cognition import update_belief
from src.pulse.morality import moral_alignment

from src.pulse.decisions import (
    calculate_decision_score,
    adoption_probability,
)

from src.pulse.behaviour import (
    update_intention,
    attempt_adoption,
    attempt_public_expression,
    attempt_sharing,
    attempt_action,
)

from src.pulse.metrics import calculate_metrics

from src.pulse.transmission import (
    schedule_transmissions,
    group_pending_transmissions,
)

from src.pulse.analytics import (
    detect_communities,
    calculate_population_analytics,
)


class PulseModel:

    def __init__(self, config=None, message=None):

        self.config = config or SimulationConfig()
        self.config.validate()

        self.rng = np.random.default_rng(
            self.config.random_seed
        )

        self.population = generate_population(
            population_size=self.config.population_size,
            seed=self.config.random_seed
        )

        self.network = SocialNetwork(
            population_size=self.config.population_size,
            attachment_edges=self.config.attachment_edges,
            seed=self.config.random_seed
        )

        self.message = message or InformationMessage(
            message_id="PULSE001",
            content="A sample social information message",
            position=1.0,
            evidence_strength=0.8,
            source_id="SOURCE001",
            source_credibility=0.9,
            emotional_intensity=0.6,
            identity_relevance=0.7,
            moral_cues={
                "care": 0.7,
                "fairness": 0.8,
                "loyalty": 0.4,
                "authority": 0.3,
                "sanctity": 0.2,
                "liberty": 0.7,
            }
        )

        self.message.validate()

        self.time_step = 0
        self.history = []

        # Transmission tracking.
        self.pending_transmissions = []
        self.transmission_history = []
        self.next_transmission_id = 0

        # Detect structural communities once because
        # the underlying social network is currently static.
        self.communities = detect_communities(
            self.network.graph
        )

        self.community_by_agent = {}

        for community_id, members in enumerate(self.communities):
            for agent_id in members:
                self.community_by_agent[int(agent_id)] = community_id

        self._initialize_population()

        self.history.append(
            self._collect_metrics()
        )

    # --------------------------------------------------
    # POPULATION INITIALIZATION
    # --------------------------------------------------

    def _initialize_population(self):

        population_size = len(self.population)

        initial_count = round(
            population_size * self.config.initial_adoption_rate
        )

        if initial_count == 0:
            return

        selected_ids = self.rng.choice(
            population_size,
            size=initial_count,
            replace=False
        )

        for agent_id in selected_ids:

            agent = self.population[int(agent_id)]

            agent.aware = True
            agent.belief = self.message.position
            agent.uncertainty = 0.25
            agent.evidence_strength = self.message.evidence_strength
            agent.privately_adopted = True
            agent.intention = 1.0

            record_exposure(
                agent,
                self.message,
                time_step=0
            )

    # --------------------------------------------------
    # SOCIAL INFLUENCE
    # --------------------------------------------------

    def _calculate_social_score(
        self,
        agent_id,
        population_snapshot
    ):

        neighbours = self.network.get_neighbours(agent_id)

        if not neighbours:
            return 0.5

        weighted_support = 0.0
        total_weight = 0.0

        for neighbour_id in neighbours:

            tie_strength = self.network.get_tie_strength(
                agent_id,
                neighbour_id
            )

            neighbour = population_snapshot[neighbour_id]

            support = float(neighbour.privately_adopted)

            weighted_support += tie_strength * support
            total_weight += tie_strength

        if total_weight <= 0:
            return 0.5

        return weighted_support / total_weight

    # --------------------------------------------------
    # BASE INFORMATION EXPOSURE
    # --------------------------------------------------

    def _exposure_probability(
        self,
        agent_id,
        population_snapshot
    ):

        neighbours = self.network.get_neighbours(agent_id)

        if not neighbours:
            social_pressure = 0.0

        else:
            active_neighbours = sum(
                population_snapshot[n].privately_adopted
                for n in neighbours
            )

            social_pressure = active_neighbours / len(neighbours)

        base = self.config.base_exposure_probability

        social_component = (
            self.config.social_influence
            * social_pressure
            * (1.0 - base)
        )

        probability = base + social_component

        return max(0.0, min(1.0, probability))

    # --------------------------------------------------
    # ACTUAL INFORMATION TRANSMISSION
    # --------------------------------------------------

    def _schedule_agent_transmissions(
        self,
        sender_id,
        events
    ):

        scheduled = schedule_transmissions(
            sender_id=sender_id,
            network=self.network,
            time_step=self.time_step,
            rng=self.rng,
            first_event_id=self.next_transmission_id,
        )

        if scheduled:

            self.next_transmission_id += len(scheduled)

            self.pending_transmissions.extend(scheduled)

            self.transmission_history.extend(scheduled)

            events["new_transmissions_scheduled"] += len(scheduled)

        return scheduled

    def _process_incoming_transmission(
        self,
        agent,
        incoming_events,
        events
    ):

        if not incoming_events:
            return False

        # One first-exposure event per agent for the current
        # single-message experiment. Additional simultaneous
        # deliveries are recorded as duplicate attempts.
        selected_event = incoming_events[0]

        selected_event["status"] = "delivered"
        selected_event["delivered_step"] = self.time_step

        events["new_transmissions_delivered"] += 1

        for duplicate in incoming_events[1:]:
            duplicate["status"] = "duplicate_same_step"
            duplicate["delivered_step"] = self.time_step

        agent.aware = True

        record_exposure(
            agent,
            self.message,
            self.time_step
        )

        events["new_exposures"] += 1

        return True

    # --------------------------------------------------
    # BEHAVIOURAL PROCESSING
    # --------------------------------------------------

    def _process_behaviour(
        self,
        agent_id,
        agent,
        old_agent,
        events
    ):

        was_expressed = old_agent.publicly_expressed
        was_shared = old_agent.shared_information
        was_active = old_agent.performed_action

        attempt_public_expression(
            agent,
            self.config.expression_threshold,
            self.rng
        )

        attempt_sharing(
            agent,
            self.config.sharing_threshold,
            self.rng
        )

        attempt_action(
            agent,
            self.rng
        )

        if agent.publicly_expressed and not was_expressed:
            events["new_expressions"] += 1

        if agent.shared_information and not was_shared:

            events["new_shares"] += 1

            # This is the actual point at which information
            # enters the social network.
            self._schedule_agent_transmissions(
                sender_id=agent_id,
                events=events
            )

        if agent.performed_action and not was_active:
            events["new_actions"] += 1

    # --------------------------------------------------
    # MAIN SIMULATION STEP
    # --------------------------------------------------

    def step(self):

        self.time_step += 1

        population_snapshot = self.population

        next_population = deepcopy(population_snapshot)

        events = {
            "new_exposures": 0,
            "new_adoptions": 0,
            "new_expressions": 0,
            "new_shares": 0,
            "new_actions": 0,
            "reconsiderations": 0,
            "new_transmissions_scheduled": 0,
            "new_transmissions_delivered": 0,
        }

        # Only transmissions from earlier steps are delivered
        # during this step. New shares are queued for later.
        incoming_by_receiver = group_pending_transmissions(
            self.pending_transmissions
        )

        self.pending_transmissions = []

        # Close transmission events whose receivers were already aware.
        # IMPORTANT: Both event updates must remain inside the inner loop.
        for receiver_id, receiver_events in incoming_by_receiver.items():

            if population_snapshot[receiver_id].aware:

                for event in receiver_events:
                    event["status"] = "already_aware"
                    event["delivered_step"] = self.time_step

        for agent_id in range(self.config.population_size):

            agent = next_population[agent_id]

            old_agent = population_snapshot[agent_id]

            # Existing adopters receive their behaviour opportunity.
            if old_agent.privately_adopted:

                self._process_behaviour(
                    agent_id,
                    agent,
                    old_agent,
                    events
                )

                continue

            # Already-aware agents do not repeat the first-exposure
            # decision in this single-message experiment.
            if old_agent.aware:
                continue

            # 1. Receive actual network transmission if available.
            incoming_events = incoming_by_receiver.get(
                agent_id,
                []
            )

            received = self._process_incoming_transmission(
                agent,
                incoming_events,
                events
            )

            # 2. Otherwise use baseline/social exposure.
            if not received:

                exposure_probability = self._exposure_probability(
                    agent_id,
                    population_snapshot
                )

                if self.rng.random() >= exposure_probability:
                    continue

                agent.aware = True

                record_exposure(
                    agent,
                    self.message,
                    self.time_step
                )

                events["new_exposures"] += 1

            # 3. Cognitive processing.
            source_trust = get_source_trust(
                agent,
                self.message.source_id
            )

            update_belief(
                agent=agent,
                message=self.message,
                source_trust=source_trust,
                repetition_discount=(
                    self.config.repeated_exposure_discount
                ),
                learning_rate=self.config.base_learning_rate
            )

            # 4. Social influence.
            raw_social_score = self._calculate_social_score(
                agent_id,
                population_snapshot
            )

            social_score = (
                0.5
                + self.config.social_influence
                * (raw_social_score - 0.5)
            )

            # 5. Moral alignment.
            moral_score = moral_alignment(
                agent,
                self.message
            )

            # 6. Individual decision.
            decision = calculate_decision_score(
                agent=agent,
                message=self.message,
                moral_score=moral_score,
                social_score=social_score,
                personal_utility=0.5,
                weights=self.config.decision_weights
            )

            decision_score = decision["score"]

            update_intention(
                agent,
                decision_score
            )

            # 7. Private adoption.
            was_adopted = old_agent.privately_adopted

            adoption_prob = adoption_probability(
                agent,
                decision_score
            )

            attempt_adoption(
                agent,
                adoption_prob,
                self.rng
            )

            if agent.privately_adopted and not was_adopted:
                events["new_adoptions"] += 1

            # 8. Behaviour after adoption.
            if agent.privately_adopted:

                self._process_behaviour(
                    agent_id,
                    agent,
                    old_agent,
                    events
                )

        # Commit all agent updates simultaneously.
        self.population = next_population

        metrics = self._collect_metrics(
            events=events
        )

        self.history.append(metrics)

        return metrics

    # --------------------------------------------------
    # METRICS
    # --------------------------------------------------

    def _collect_metrics(self, events=None):

        metrics = calculate_metrics(
            population=self.population,
            time_step=self.time_step,
            events=events,
            network_summary=self.network.get_network_summary()
        )

        analytics = calculate_population_analytics(
            population=self.population,
            graph=self.network.graph,
            communities=self.communities
        )

        metrics.update(analytics)

        return metrics

    # --------------------------------------------------
    # RUN
    # --------------------------------------------------

    def run(self, steps=None):

        if steps is None:
            steps = self.config.simulation_steps

        if steps < 0:
            raise ValueError(
                "Number of steps cannot be negative."
            )

        for _ in range(steps):
            self.step()

        return self.history
