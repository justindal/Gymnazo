# Vector Environments

Run multiple environment instances in parallel for efficient training.

## Overview

Vector environments allow you to manage multiple instances of an environment with one batched step boundary. Gymnazo provides compatibility vectors and a typed Swift-value vector API:

- **SyncVectorEnv**: Runs environments sequentially in the main thread.
- **AsyncVectorEnv**: Preserves the compatibility async API while serializing compatibility environment access through the main actor.
- **AnyValueVectorEnvironment**: Owns typed environments and supports sequential or actor-owned parallel collection.

``SyncVectorEnv`` and ``AsyncVectorEnv`` are isolated to the main actor, so use them from `@MainActor` code.

## Creating Vector Environments

### Using makeVec() (Compatibility API)

The simplest way to create vector environments is with `Gymnazo.makeVec(...)` and `Gymnazo.makeVecAsync(...)`:

```swift
import Gymnazo

// Synchronous vector environment with 4 CartPoles
let syncEnv = try await Gymnazo.makeVec("CartPole", numEnvs: 4)

// Asynchronous vector environment with 4 CartPoles
let asyncEnv = try await Gymnazo.makeVecAsync("CartPole", numEnvs: 4)
```

You can also use the `vectorizationMode` parameter:

```swift
// Compatibility async façade
let asyncEnv = try await Gymnazo.makeVec(
    "CartPole",
    numEnvs: 4,
    vectorizationMode: .async
)
```

These functions apply the same default wrappers as `Gymnazo.make(...)` to each sub-environment.

### Using Factory Closures

For more control, create vector environments with factory closures:

```swift
import Gymnazo

// Synchronous vector environment
let syncEnv = try SyncVectorEnv(envFns: [
    { CartPole() },
    { CartPole() },
    { CartPole() },
    { CartPole() }
])

// Asynchronous vector environment
let asyncEnv = try AsyncVectorEnv(envFns: [
    { CartPole() },
    { CartPole() },
    { CartPole() },
    { CartPole() }
])
```

You can also use `makeVec(envFns:autoresetMode:)` with custom factory closures:

```swift
// Environments with different configurations
let envs = try await Gymnazo.makeVec(envFns: [
    { Pendulum(g: 9.81) },
    { Pendulum(g: 1.62) },  // Moon gravity
])
```

## Basic Usage

### Reset

Reset returns batched observations from all environments:

<!-- example
let syncEnv = try await Gymnazo.makeVec("CartPole", numEnvs: 4)
-->
```swift
let reset = try syncEnv.reset(seed: 42)
let observations = reset.observations
let infos = reset.infos

// observations.shape == [numEnvs, obsDim]
// For CartPole with 4 envs: [4, 4]
```

### Step

Step takes an array of actions, one `MLXArray` per environment, and returns batched results:

<!-- example
import Gymnazo
let syncEnv = try await Gymnazo.makeVec("CartPole", numEnvs: 4)
-->
```swift
import MLX

let actions = [1, 0, 1, 0].map { MLXArray(Int32($0)) }  // One action per environment
let result = try syncEnv.step(actions)

// Access results
result.observations  // MLXArray [numEnvs, obsDim]
result.rewards       // MLXArray [numEnvs]
result.terminations  // [Bool] array
result.truncations   // [Bool] array
result.infos         // [Info] with additional info
```

## Autoreset Modes

When a sub-environment terminates, vector environments can handle the reset automatically. Control this behavior with `AutoresetMode`:

### Next Step (Default)

The environment resets on the _next_ step call. The final observation is preserved in the info dictionary:

<!-- example
let envFactories: [() -> any Env] = [{ CartPole() }, { CartPole() }]
let actions = [1, 0].map { MLXArray(Int32($0)) }
-->
```swift
let env = try SyncVectorEnv(
    envFns: envFactories,
    autoresetMode: .nextStep  // Default
)

let result = try env.step(actions)

// If any sub-environment finished, access terminal infos:
for (index, info) in result.infos.enumerated() {
    if let finalInfo = info["final_info"]?.object {
        let terminalObs = info["final_observation"]?.cast(MLXArray.self)
        _ = (index, terminalObs, finalInfo)
    }
}
```

### Same Step

The environment resets immediately in the same step. The returned observation is from the new episode:

<!-- example
let envFactories: [() -> any Env] = [{ CartPole() }, { CartPole() }]
-->
```swift
let env = try SyncVectorEnv(
    envFns: envFactories,
    autoresetMode: .sameStep
)
```

### Disabled

No automatic reset. You must manually call `reset(seed:options:)` when environments terminate:

<!-- example
let envFactories: [() -> any Env] = [{ CartPole() }, { CartPole() }]
-->
```swift
let env = try SyncVectorEnv(
    envFns: envFactories,
    autoresetMode: .disabled
)
```

## Vector Wrappers

Wrap a ``VectorEnv`` to change its observations, actions, or rewards across every sub-environment at once. The wrappers live in ``VectorWrappers`` and use Gymnasium's names, so `VectorWrappers.NormalizeObservation` is the vector counterpart of ``NormalizeObservation``. Each one has a chainable constructor on ``VectorEnv``:

<!-- example
let actions = (0..<8).map { _ in MLXArray([Float(0)]) }
-->
```swift
let envs = try await Gymnazo.makeVec("Pendulum", numEnvs: 8)
    .actionsClipped()
    .observationsNormalized()
    .rewardsNormalized(gamma: 0.99)
    .recordingEpisodeStatistics()

_ = try envs.reset(seed: 42)
let result = try envs.step(actions)
for info in result.infos {
    if let episode = info["episode"]?.object {
        print("return", episode["r"]?.double ?? 0, "length", episode["l"]?.int ?? 0)
    }
}
envs.close()  // Closes every layer and the sub-environments.
```

| Wrapper | Chain method | Notes |
| --- | --- | --- |
| `RecordEpisodeStatistics` | `recordingEpisodeStatistics(bufferLength:statsKey:)` | Writes `episode` (`r`, `l`, `t`) into finished slots' infos and keeps `returnQueue`, `lengthQueue`, `timeQueue`. |
| `TransformObservation` | `observationsTransformed(_:)`, `eachObservationTransformed(_:)` | Batched closure or one closure per sub-environment. |
| `FlattenObservation` | `observationsFlattened()` | |
| `ResizeObservation` | `resized(to:)` | |
| `GrayscaleObservation` | `grayscale(keepDim:)` | |
| `ReshapeObservation` | `observationsReshaped(to:)` | |
| `RescaleObservation` | `observationsRescaled(min:max:)` | Needs a bounded ``Box``. |
| `DtypeObservation` | `observationsCast(to:)` | |
| `NormalizeObservation` | `observationsNormalized(epsilon:)` | Shared running statistics; set `updateRunningMean = false` to freeze them. |
| `TransformAction` | `actionsTransformed(_:)`, `eachActionTransformed(_:)` | The batched closure gets actions stacked on axis 0. |
| `ClipAction` | `actionsClipped()` | |
| `RescaleAction` | `actionsRescaled(from:to:)` | Exposes the source range as `singleActionSpace`. |
| `TransformReward` | `rewardsTransformed(_:)`, `eachRewardTransformed(_:)` | |
| `ClipReward` | `rewardsClipped(min:max:)` | |
| `NormalizeReward` | `rewardsNormalized(gamma:epsilon:)` | Per-slot discounted return, zeroed when the episode ends. |
| `RecordVideo` | `recordingVideo(to:videoAspectRatio:recordFirstOnly:...)` | Tiles every slot's frame into one video frame. See Rendering and Recording below. |
| `HumanRendering` | `humanRendered(screenSize:stream:)` | Publishes one tiled frame to a ``FrameStream`` after every reset and step. |

The observation wrappers share their transforms with the single-environment wrappers, through each wrapper's static `transformedSpace` and `transform` functions. Observation wrappers also transform `info["final_observation"]`, so terminal observations match the wrapped observation space. Under ``AutoresetMode/nextStep``, `RecordEpisodeStatistics` and `NormalizeReward` ignore the reset-only step that follows an episode end.

To write your own, subclass ``VectorObservationWrapper``, ``VectorActionWrapper``, or ``VectorRewardWrapper``, or conform to ``VectorWrapper``, which forwards every member you don't implement.

Gymnasium's `FilterObservation` and `DictInfoToList` have no vector counterpart: ``VectorEnv`` observations are always one batched `MLXArray`, never a `Dict`, and infos are already a per-slot `[Info]` list.

## Rendering and Recording

When the sub-environments are created with `render_mode: "rgb_array"`, ``VectorEnv/render()`` returns one frame per slot, like Gymnasium's `VectorEnv.render()`. A slot with no render mode, or in `human` mode, returns `nil`.

```swift
let envs = try await Gymnazo.makeVec(
    "CartPole-v1", numEnvs: 4, options: ["render_mode": "rgb_array"]
)
_ = try envs.reset(seed: 42)
let frames = try envs.render().compactMap { $0?.image }  // 4 CGImages
```

`VectorWrappers.RecordVideo` mirrors Gymnasium's vector `RecordVideo`. Each video frame tiles every slot into a grid whose shape is as close as possible to `videoAspectRatio` (only grids that use every cell are considered), or holds only the first slot with `recordFirstOnly: true`. Episodes are counted on the first slot, so `episodeTrigger` sees the first slot's episode index; `stepTrigger` sees the vector step index. Under ``AutoresetMode/sameStep`` the first slot's final frame is never rendered, so it is missing from the video. Call `close()` to finish the last file.

<!-- example
let videosURL = URL.temporaryDirectory.appending(path: "videos")
-->
```swift
let envs = try await Gymnazo.makeVec(
    "CartPole-v1", numEnvs: 6, options: ["render_mode": "rgb_array"]
).recordingVideo(to: videosURL, videoAspectRatio: (16, 9), episodeTrigger: { $0 % 5 == 0 })
```

`VectorWrappers.HumanRendering` mirrors Gymnasium's vector `HumanRendering`. Gymnasium opens a pygame window; Gymnazo scales the slots into one `screenSize` image (the slot frame size by default) and publishes it to a ``FrameStream``, which ``FrameStreamView`` shows in SwiftUI. ``VectorFrameTiling`` exposes both grid rules and the tiling itself.

## Sub-Environment Attributes

Gymnasium's `call`, `get_attr` and `set_attr` reach into each sub-environment by name. Gymnazo uses closures and key paths instead, so the compiler checks every name and type:

<!-- example
let envs = try await Gymnazo.makeVec("CartPole", numEnvs: 4)
-->
```swift
// call: run any code on every sub-environment, mutating it in place.
let observations = try envs.call { env in try env.reset(seed: 7, options: nil).obs }

// get_attr: read a value from each slot, or a property of the outermost
// `CartPole` in each slot's wrapper stack.
let modes = try envs.getAttr { $0.renderMode }
let thresholds = try envs.getAttr(\CartPole.x_threshold)

// set_attr: one value for every slot, or one value per slot.
try envs.setAttr(\CartPole.steps_beyond_terminated, nil)
try envs.setAttr(\CartPole.state, values: [[0, 0, 0.1, 0], nil, nil, nil])
```

The key-path forms search each slot from the outermost wrapper inward, like Gymnasium's `get_wrapper_attr`, and throw if a slot has no environment of that type. `setAttr(_:values:)` throws unless there is exactly one value per slot. All of them go through ``VectorEnv/call(_:)``, so they work through any ``VectorWrapper`` and on ``AsyncVectorEnv``.

## Typed Vector Environment

Use ``Gymnazo/makeValueVec(_:numEnvs:mode:autoresetMode:maxEpisodeSteps:options:maxConcurrency:)`` when observations, actions, and info should remain typed Swift values:

```swift
let env = try await Gymnazo.makeValueVec(
    "CartPole",
    numEnvs: 4,
    mode: .parallel,
    autoresetMode: .sameStep
)

_ = try await env.reset(seed: 42)
let result = try await env.step([
    .discrete(0), .discrete(1), .discrete(0), .discrete(1)
])
try await env.close()
```

In `.parallel` mode, `maxConcurrency` caps how many slots reset or step at the same time, like Gymnasium's `AsyncVectorEnv(max_concurrency=...)`. A slot starts as soon as another finishes; `nil` (the default) runs them all at once. ``ParallelValueVectorEnvironment`` takes the same argument.

```swift
let env = try await Gymnazo.makeValueVec(
    "CartPole", numEnvs: 16, mode: .parallel, maxConcurrency: 4
)
```

Use ``ValueCollectionSession`` when one batched policy closure should own collection and overlapping sessions must be rejected. See <doc:Typed-Value-Boundary> for the complete typed workflow.

### Typed Vector Wrappers

Every typed vector conforms to ``ValueVectorEnvironment``, so wrappers stack in any order. Each wrapper is an actor that accepts `any ValueVectorEnvironment`, and chaining methods mirror the single-environment value wrappers:

```swift
let env = try await Gymnazo.makeValueVec("CartPole", numEnvs: 4, autoresetMode: .sameStep)
    .observationsNormalized()
    .rewardsNormalized(gamma: 0.99)
    .recordingStatistics(bufferLength: 100)

_ = try await env.reset(seed: 42)
let result = try await env.step([.discrete(0), .discrete(1), .discrete(0), .discrete(1)])
// Finished slots carry ["episode": ["r": ..., "l": ..., "t": ...]] in infos and finalInfos.
try await env.close()  // Closes every wrapped layer and the base vector.
```

| Wrapper | Chaining method | Notes |
| --- | --- | --- |
| ``RecordEpisodeStatisticsValueVectorEnvironment`` | `recordingStatistics(bufferLength:statsKey:)` | Per-slot return, length, and time, under both `.nextStep` and `.sameStep` |
| ``NormalizeObservationValueVectorEnvironment`` | `observationsNormalized(epsilon:updateRunningMean:)` | Box observations only |
| ``NormalizeRewardValueVectorEnvironment`` | `rewardsNormalized(gamma:epsilon:updateRunningMean:)` | Per-slot discounted return, zeroed when a slot finishes |
| ``ClipActionValueVectorEnvironment`` | `actionsClipped()` | Box actions |
| ``RescaleActionValueVectorEnvironment`` | `actionsRescaled(min:max:)` | Finite box actions |
| ``ClipRewardValueVectorEnvironment`` | `rewardsClipped(min:max:)` | |
| ``FlattenObservationValueVectorEnvironment`` | `observationsFlattened()` | Any fixed-size ``ValueFlatteningSpace`` |
| ``ReshapeObservationValueVectorEnvironment`` | `observationsReshaped(to:)` | Box observations |
| ``RescaleObservationValueVectorEnvironment`` | `observationsRescaled(min:max:)` | Finite box observations |
| ``DtypeObservationValueVectorEnvironment`` | `observationsCasted(to:_:)` | Per-observation conversion |
| ``FilterObservationValueVectorEnvironment`` | `filteringObservation(keys:)` / `filteringObservation(indices:)` | Dictionary or tuple observations |
| ``TransformAnyValueVectorEnvironment`` | `transformed(...)` | Custom batch transforms |

Both normalization wrappers have `statistics` and `setStatistics(_:)`, which copy their running statistics to another vector. Observation wrappers also transform `finalObservations`. Normalization uses ``RunningMeanStd``, which reports the unbiased sample variance. Wrappers that need a particular space throw ``GymnazoError/unsupportedSpaceOperation(operation:spaceType:)`` for any other space.

## Async Vector Environment

`AsyncVectorEnv` preserves the compatibility API for existing `Env` clients. It provides both synchronous and asynchronous entry points while keeping compatibility environment access serialized:

```swift
import Gymnazo
import MLX

let asyncEnv = try await Gymnazo.makeVecAsync("CartPole", numEnvs: 4)

// Synchronous API (runs parallel internally but blocks)
let reset = try asyncEnv.reset(seed: 42)
let actions = [1, 0, 1, 0].map { MLXArray(Int32($0)) }
let result = try asyncEnv.step(actions)

// Asynchronous API (truly non-blocking)
let resetAsync = try await asyncEnv.resetAsync(seed: 42)
let resultAsync = try await asyncEnv.stepAsync(actions)
```

### When to Use Typed Parallel Collection

Use `makeValueVec(..., mode: .parallel)` when:

- Your typed environment's `stepValue(_:)` function is computationally expensive
- You have many independent environments and want actor-owned parallelism
- You need Sendable observations, actions, and terminal metadata

Use `SyncVectorEnv` when:

- Environments are lightweight
- You need deterministic, reproducible behavior
- You want simpler debugging

Use `AsyncVectorEnv` when an existing compatibility `Env` integration requires its async entry points. It is not the recommended path for new parallel typed collection.

## Properties

Both vector environments expose useful properties:

<!-- example
let env = try await Gymnazo.makeVec("CartPole", numEnvs: 4)
-->
```swift
env.numEnvs                  // Number of sub-environments
env.singleObservationSpace   // Observation space of one env
env.singleActionSpace        // Action space of one env
```

## Example: Training Loop

```swift
import Gymnazo
import MLX

@MainActor
func trainWithVectorEnv() async throws {
    let numEnvs = 8

    // Use makeVec for the simplest setup
    let env = try await Gymnazo.makeVec("CartPole", numEnvs: numEnvs)

    var observations = try env.reset(seed: 42).observations
    var generator = SeededGenerator(seed: 0)
    let actionSpace = env.singleActionSpace

    for step in 0..<10000 {
        // Sample random actions for all environments
        var actions: [MLXArray] = []
        for _ in 0..<numEnvs {
            actions.append(actionSpace.sample(using: &generator))
        }

        // Step all environments
        let result = try env.step(actions)
        observations = result.observations

        // Process rewards, check terminations, etc.
        let totalReward = result.rewards.sum().item(Float.self)
        print("Step \(step): Total reward = \(totalReward)")
    }
}
```

## Topics

### Vectors of MLX Environments

- ``VectorEnv``
- ``SyncVectorEnv``
- ``AsyncVectorEnv``
- ``VectorStepResult``
- ``VectorResetResult``

### Vectors of Typed Environments

- ``ValueVectorEnvironment``
- ``SyncValueVectorEnvironment``
- ``ParallelValueVectorEnvironment``
- ``AnyValueVectorEnvironment``
- ``ValueVectorReset``
- ``ValueVectorStep``
- ``ValueCollectionSession``

### Settings

- ``AutoresetMode``
- ``VectorizationMode``
- ``ValueVectorMode``

### Wrappers

- ``VectorWrapper``
- ``VectorObservationWrapper``
- ``VectorActionWrapper``
- ``VectorRewardWrapper``
- ``VectorWrappers``
- ``VectorFrameTiling``

### Typed Wrappers

- ``NormalizeObservationValueVectorEnvironment``
- ``NormalizeRewardValueVectorEnvironment``
- ``RecordEpisodeStatisticsValueVectorEnvironment``
- ``TransformAnyValueVectorEnvironment``
- ``ClipActionValueVectorEnvironment``
- ``RescaleActionValueVectorEnvironment``
- ``ClipRewardValueVectorEnvironment``
- ``FlattenObservationValueVectorEnvironment``
- ``ReshapeObservationValueVectorEnvironment``
- ``RescaleObservationValueVectorEnvironment``
- ``DtypeObservationValueVectorEnvironment``
- ``FilterObservationValueVectorEnvironment``
