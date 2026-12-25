# Typed Value Boundary

Keep environment state and concurrency transfers in Swift values, and convert to `MLXArray` only when a policy or training operation needs tensors.

## Overview

The typed API uses ``ValueEnvironment`` for scalar simulation, ``ValueSpace`` for typed contracts, and ``SpaceValue`` for type-erased values. These values conform to `Sendable`, so they can move between actors without transferring MLX execution state.

``ValueEnvAdapter`` turns a typed environment into an ``Env``, so it can also be wrapped, evaluated and recorded. To write your own environment, see <doc:Creating-Environments>.

## Create a typed environment

Use ``Gymnazo/makeValue(_:maxEpisodeSteps:options:)`` for a registered environment:

```swift
import Gymnazo

let environment = try await Gymnazo.makeValue("CartPole")
let reset = try await environment.reset(seed: 42)
let step = try await environment.step(.discrete(0))

print(reset.observation)
print(step.reward, step.terminated, step.truncated)
await environment.close()
```

``AnyValueEnvironment`` owns the underlying environment actor and validates actions and observations against its ``AnyValueSpace`` contracts. Episode limits preserve terminal observations and add `TimeLimit.truncated` to the typed info dictionary.

## Collect from typed vectors

Use ``Gymnazo/makeValueVec(_:numEnvs:mode:autoresetMode:maxEpisodeSteps:options:maxConcurrency:)`` for registered vector environments:

```swift
let vector = try await Gymnazo.makeValueVec(
    "CartPole",
    numEnvs: 4,
    mode: .parallel,
    autoresetMode: .sameStep
)

_ = try await vector.reset(seed: 42)
let result = try await vector.step([
    .discrete(0), .discrete(1), .discrete(0), .discrete(1)
])

for index in result.rewards.indices {
    print(result.rewards[index], result.terminations[index])
    if let final = result.finalObservations[index] {
        print("terminal observation:", final)
    }
}

try await vector.close()
```

`.sync` runs typed environments sequentially. `.parallel` gives each environment its own actor and uses structured task groups for reset and step. ``ValueVectorStep`` keeps current observations, final observations, final info, and reset info in separate fields.

## Collect with one batched policy boundary

For a homogeneous ``ValueEnvironment``, ``ValueCollectionSession`` owns the vector and prevents overlapping collection sessions:

```swift
let session = try ValueCollectionSession(
    environments: [
        try CartPoleValueEnvironment(),
        try CartPoleValueEnvironment(),
    ]
)

let collection = try await session.collect(steps: 128, seed: 42) { observations in
    observations.map { _ in 0 }
}

print(collection.frames.count)
try await session.close()
```

Algorithm helpers such as ``DQN/collect(from:steps:seed:deterministic:)`` and ``PPO/collect(from:steps:seed:deterministic:)`` invoke a batched `act` boundary. Tensorization stays inside the algorithm path rather than in each environment step.

## Compose typed wrappers

Typed wrappers preserve or explicitly derive their output spaces:

```swift
var environment = try CartPoleValueEnvironment()
    .timeLimited(200)
    .observationsDelayed(by: 2)
    .rewardsClipped(min: -1, max: 1)
```

Use the chainable wrapper helpers `observationsReshaped(to:)`, `maxAndSkip(_:)`, `stickyActions(probability:seed:)`, and `filteringObservation(keys:)`. They construct ``ReshapeObservationValueEnvironment``, ``MaxAndSkipObservationValueEnvironment``, ``StickyActionValueEnvironment``, and ``FilterDictionaryObservationValueEnvironment`` values.

## Tensorize at the policy boundary

``TensorValue`` and ``MLXValueCodec`` provide explicit conversions for policy and training boundaries. Avoid converting each scalar physics value to an MLX tensor during environment simulation; batch typed observations once before inference or learning.

With the ``Env`` API, materialize an observation to hand it to an agent. A `MaterializedArray` is evaluated, immutable, and `Sendable`, so it crosses into the agent without a copy and keeps its shape and dtype:

<!-- example
var env = try await Gymnazo.make("CartPole")
let agent = try DQN(env: try await Gymnazo.make("CartPole"))
-->
```swift
let reset = try env.reset(seed: 42)
let action = try await agent.act(observation: reset.obs.materialized())
let step = try env.step(action)
```

## Batched training

DQN, PPO, SAC, and TD3 accept homogeneous typed environments directly. Each vector
frame uses a batched policy call, while all MLX arrays and optimizer state remain
inside the algorithm actor. Environments run synchronously as Swift values.

```swift
let model = try DQN(
    observationSpace: Box(low: -100, high: 100, shape: [4]),
    actionSpace: Discrete(n: 2),
    seed: 42
)
let environments = try (0..<8).map { _ in try CartPoleValueEnvironment() }
try await model.learn(environments: environments, totalTimesteps: 50_000)
```

Observations must be `TensorValue<Float>`, and actions must conform to
`PolicyActionValue`. Built-in conversions cover discrete `Int` actions and
continuous `TensorValue<Float>` actions. `learn(environments:totalTimesteps:)`
also takes environments from `Gymnazo.makeValue`, and
`learn(copies:totalTimesteps:make:)` trains on copies of any ``Env``. Both train
the same way as described here.

Timesteps count individual transitions. Training always completes a vector frame,
so the final count can exceed the requested target by fewer than the number of
environments. PPO's `nSteps` counts vector frames. Off-policy step-based training
frequency also counts vector frames; `asCollectedSteps` counts individual
transitions, while fixed gradient steps remain fixed per training call. Account
for this when choosing the update-to-data ratio.

Same-step autoreset preserves terminal observations for replay and PPO truncation
bootstrapping. Each invocation resets and closes its supplied environments;
`resetProgress: false` retains model progress, not live environment state.
Typed training delivers episode, progress, and training callbacks, but does not
render snapshot callbacks. Multi-environment off-policy training requires separate
next-observation storage and disables compressed replay frame stacks, whose
current storage layout assumes a single environment's consecutive transitions.

PPO prepares rollout tensors once and gathers minibatches on demand. Every
training step, gSDE included, runs through MLX compilation and captures the models
and optimizer state. Evaluation
occurs outside compiled functions at update boundaries, including optimizer state;
metrics are read only for callbacks or PPO's KL early-stopping decision.

## Topics

### Environments

- ``ValueEnvironment``
- ``ValueReset``
- ``ValueStep``
- ``ValueResetOptions``
- ``ValueInfo``
- ``AnyValueEnvironment``
- ``CheckedValueEnvironment``
- ``MLXValueCodec``
- ``TensorValue``

### Spaces

- ``ValueSpace``
- ``DiscreteValueSpace``
- ``BoxValueSpace``
- ``MultiDiscreteValueSpace``
- ``MultiBinaryValueSpace``
- ``TextValueSpace``
- ``DictionaryValueSpace``
- ``TupleValueSpace``
- ``OneOfValueSpace``
- ``OneOfValue``
- ``SequenceValueSpace``
- ``GraphValueSpace``
- ``GraphValue``
- ``GraphEdge``

### Values of Any Space

- ``AnyValueSpace``
- ``SpaceValue``
- ``GraphSpaceValue``
- ``GraphSpaceEdgeValue``
- ``SpaceValueConvertible``
- ``ValueBatch``
- ``ValueBatchingSpace``
- ``ValueFlatteningSpace``
- ``FlattenedValue``
- ``FlattenedGraphValue``
- ``FlattenedGraphEdge``

### Episode Wrappers

- ``TimeLimitValueEnvironment``
- ``AutoResetValueEnvironment``
- ``RecordEpisodeStatisticsValueEnvironment``

### Observation, Action and Reward Wrappers

- ``TransformObservationValueEnvironment``
- ``TransformActionValueEnvironment``
- ``TransformRewardValueEnvironment``
- ``ReshapeObservationValueEnvironment``
- ``DtypeObservationValueEnvironment``
- ``DelayObservationValueEnvironment``
- ``TimeAwareObservationValueEnvironment``
- ``FilterDictionaryObservationValueEnvironment``
- ``FilterTupleObservationValueEnvironment``
- ``MaxAndSkipObservationValueEnvironment``
- ``StickyActionValueEnvironment``
- ``ClipRewardValueEnvironment``

### Vectors

- ``AnyValueVectorEnvironment``
- ``ValueCollectionSession``
- ``ValueCollection``
- ``ValueCollectionFrame``
