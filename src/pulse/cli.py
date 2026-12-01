import argparse
import csv
import json
from pathlib import Path
from dataclasses import asdict

from .config import SimulationConfig
from .model import TrendPropagationSimulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Project Pulse experiment")
    parser.add_argument("--config", default="configs/experiment_001.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = SimulationConfig.from_json(args.config)
    simulation = TrendPropagationSimulation(config)
    history = simulation.run()
    output_dir = Path(args.output or f"outputs/{config.experiment_id}")
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(history[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(metric) for metric in history)

    summary = simulation.summary()
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Experiment: {config.experiment_id}")
    print(f"Network: {summary['network']['nodes']} nodes / {summary['network']['edges']} edges")
    print(f"Initial adopters: {summary['initial_adopters']}")
    print(f"Final aware: {summary['final_aware']}")
    print(f"Final private adopters: {summary['final_private_adopters']}")
    print(f"Final public supporters: {summary['final_public_supporters']}")
    print(f"Results saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
