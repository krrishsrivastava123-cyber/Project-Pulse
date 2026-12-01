
from typing import List, Dict, Any


def schedule_transmissions(
    sender_id: int,
    network,
    time_step: int,
    rng,
    first_event_id: int,
    max_probability: float = 0.50,
) -> List[Dict[str, Any]]:
    """
    Schedule information delivery from one sharing agent
    to its actual network neighbours.

    Delivery probability depends on social tie strength.
    Events are delivered during the next simulation step.
    """

    scheduled = []

    neighbours = network.get_neighbours(sender_id)

    for receiver_id in neighbours:

        receiver_id = int(receiver_id)

        tie_strength = float(
            network.get_tie_strength(sender_id, receiver_id)
        )

        tie_strength = max(0.0, min(1.0, tie_strength))

        # Stronger social ties increase delivery probability.
        delivery_probability = min(
            0.10 + 0.40 * tie_strength,
            max_probability,
        )

        if rng.random() < delivery_probability:

            event = {
                "event_id": first_event_id + len(scheduled),
                "sender_id": int(sender_id),
                "receiver_id": receiver_id,
                "scheduled_step": int(time_step),
                "delivered_step": None,
                "delivery_probability": round(
                    delivery_probability, 4
                ),
                "tie_strength": round(tie_strength, 4),
                "status": "pending",
            }

            scheduled.append(event)

    return scheduled


def group_pending_transmissions(
    transmissions: List[Dict[str, Any]]
) -> Dict[int, List[Dict[str, Any]]]:
    """
    Organise queued transmission events by receiver.
    """

    grouped = {}

    for event in transmissions:

        receiver_id = int(event["receiver_id"])

        grouped.setdefault(receiver_id, []).append(event)

    return grouped
