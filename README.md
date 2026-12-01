# Project Pulse v0.2 — Individual Behaviour Engine

Pulse is an agent-based computational social science research prototype. This
release extends simple trend adoption into a multi-stage model that separates
awareness, interpretation, private attitude, intention and public behaviour.

## Experiment 001 (v0.2 model)

- Population: 4,000 synthetic agents
- Initial adopters: 8% (320)
- Network: Barabási–Albert scale-free network, `m=3`
- Social influence strength: 0.60
- Duration: 100 synchronous time steps
- Random seed: 42

## Run

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
python -m pulse.cli --config configs/experiment_001.json
pytest
```

## Behavioural architecture

Each synthetic agent has:
- relatively stable traits (susceptibility, trust propensity, conformity,
  reactance, cognitive flexibility, risk tolerance);
- a plural, multi-dimensional value profile (care, fairness, loyalty,
  authority, sanctity, liberty);
- dynamic state (awareness, private attitude, intention, private adoption,
  public support).

The value dimensions are modelling constructs, not a universal definition of
morality, a clinical/personality assessment, or a judgement of an agent's
moral worth. Different cultures, contexts and individuals may interpret these
concepts differently. The current model uses synthetic values only.

## Decision process

1. **Exposure:** unaware agents can encounter the trend through aware neighbours.
2. **Interpretation:** a message has issue/framing cues; agents interpret it
   through their individual values and an idiosyncratic noise term.
3. **Private evaluation:** attitudes update from perceived benefits/risks,
   moral-value congruence, information credibility and neighbours' private views.
4. **Intention:** a probabilistic intention score is calculated.
5. **Behaviour:** private adoption and public support are modelled separately.
   Conformity can affect public expression without requiring private agreement.
6. **Reconsideration:** attitudes and adoption can change over time.

All decisions in a time step use a snapshot of the previous time step. State
updates are applied synchronously to avoid order effects.

## Important scientific limitations

This is a transparent research prototype, not an empirically validated model
of real human psychology. Its coefficients and synthetic distributions are
initial hypotheses for controlled experiments, not measured facts. The model
does not infer morality from real people, predict any particular person's
conduct, or treat moral values as objectively measurable. Before real-world
claims, parameters need calibration, preregistered hypotheses, sensitivity
analysis, external validation and careful ethical review.

## Output

The CLI writes:
- `metrics.csv`: population-level measures per time step
- `summary.json`: configuration, network statistics and final metrics

## Planned research work

- Calibration and parameter identifiability
- Alternative moral-value frameworks and culturally contextualized profiles
- Message framing and competing narratives
- Group identity, trust dynamics and source credibility
- Bayesian belief updating and bounded-confidence opinion dynamics
- Replicated Monte Carlo experiments and uncertainty intervals
- Model validation against suitable anonymized, consented aggregate data

## Inspecting the synthetic agent population

The population generator now creates 4,000 (by default) individually sampled profiles. Each profile contains 12 behavioural/personality-style parameters and six moral-value dimensions. Complete profiles are checked for duplicates (rounded to 8 decimal places); near-identical people are still possible in principle.

From the project root:

```bash
pip install -r requirements.txt
pip install -e .
python scripts/inspect_population.py --population 4000 --seed 42 --show 10
```

This prints sample agents and exports every profile to `outputs/agent_profiles.csv`. Open that CSV in Excel to inspect and compare agents. Reusing the same seed reproduces the same population; changing the seed creates a different population.

### What the dimensions mean

- Existing decision-model traits: susceptibility, trust propensity, conformity, reactance, cognitive flexibility, risk tolerance.
- Additional individual characteristics prepared for later behavioural mechanisms: empathy, analytical thinking, openness, patience, impulsivity, identity strength.
- Moral-value dimensions: care, fairness, loyalty, authority, sanctity, liberty. Values are signed synthetic preference orientations from -1 to +1; they are not a score of whether someone is a good or bad person.

**Important modelling limitation:** in this update, the original six behavioural traits and six moral-value dimensions feed the existing adoption model. The six additional characteristics are generated and exported for inspection, but are not yet wired into decision equations. That is the next modelling step. These parameters are hypotheses for an exploratory simulation, not empirically validated measurements of real people.
