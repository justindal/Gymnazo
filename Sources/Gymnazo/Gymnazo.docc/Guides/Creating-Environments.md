# Creating Environments

Write your own environment, or create a bundled one by ID.

## Writing your own environment

Start with ``ValueEnvironment``. Your state, observations and actions are ordinary Swift values, so the environment needs no MLX, runs in the iOS Simulator, and is the fastest kind to train on. The same type trains on several copies, can be evaluated, and can be recorded.

Use ``Env`` instead when your simulation itself computes with `MLXArray`. See [Writing an environment with MLXArray](#Writing-an-environment-with-MLXArray).

This environment is a corridor. The agent starts near the left end and earns a reward when it reaches the right end:

```swift
import Gymnazo

struct Corridor: ValueEnvironment {
    let valueObservationSpace: BoxValueSpace
    let valueActionSpace: DiscreteValueSpace
    private var position: Float = 0
    private var generator = SeededGenerator(seed: 0)

    init() throws {
        valueObservationSpace = try BoxValueSpace(low: 0, high: 1, shape: [1])
        valueActionSpace = try DiscreteValueSpace(n: 2)
    }

    mutating func resetValue(
        seed: UInt64?, options: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        if let seed { generator = SeededGenerator(seed: seed) }
        position = Float.random(in: 0...0.2, using: &generator)
        return ValueReset(observation: try TensorValue([position], shape: [1]))
    }

    mutating func stepValue(_ action: Int) throws -> ValueStep<TensorValue<Float>> {
        position = min(max(position + (action == 1 ? 0.1 : -0.1), 0), 1)
        let arrived = position == 1
        return ValueStep(
            observation: try TensorValue([position], shape: [1]),
            reward: arrived ? 1 : -0.01, terminated: arrived, truncated: false)
    }
}
```

- `terminated` means that the episode is over. Leave `truncated` to a time limit, which you add with `timeLimited(_:)` or when you register the environment.
- Take every random number from a generator that a reset with a seed replaces. The same seed then gives the same episode.
- Observations have to be `TensorValue<Float>` for DQN, PPO, SAC and TD3. ``TabularAgent`` takes discrete ones.

### Report which actions are allowed

When some actions make no sense in the current state, such as a move into a wall, report an action mask from both `resetValue` and `stepValue`. It has one flag for each action:

```swift
import Gymnazo

struct Ladder: ValueEnvironment {
    let valueObservationSpace: DiscreteValueSpace
    let valueActionSpace: DiscreteValueSpace
    private var height = 0

    init() throws {
        valueObservationSpace = try DiscreteValueSpace(n: 5)
        valueActionSpace = try DiscreteValueSpace(n: 2)
    }

    private var info: ValueInfo {
        // Action 0 climbs down, which is impossible on the ground. Action 1 climbs up.
        [EnvInfoKey.actionMask: .multiBinary([height > 0, height < 4])]
    }

    mutating func resetValue(
        seed: UInt64?, options: ValueResetOptions?
    ) throws -> ValueReset<Int> {
        height = 0
        return ValueReset(observation: height, info: info)
    }

    mutating func stepValue(_ action: Int) throws -> ValueStep<Int> {
        height = min(max(height + (action == 1 ? 1 : -1), 0), 4)
        return ValueStep(
            observation: height, reward: height == 4 ? 1 : 0, terminated: height == 4,
            truncated: false, info: info)
    }
}
```

``DQN``, ``PPO`` and ``TabularAgent`` then only choose allowed actions. Until the episode terminates, at least one action has to be allowed. Handle the other actions too, because a person or another library can still take them. An ``Env`` stores the same list in its `info`, as `.array([.bool(true), .bool(false)])` or as a tensor.

### Train and evaluate

``ValueEnvAdapter`` turns a typed environment into an ``Env``, which is what the agents and wrappers take. `learn(copies:totalTimesteps:make:)` trains on several copies at once:

<!-- example
typealias Corridor = CartPoleValueEnvironment
-->
```swift
let agent = try PPO(env: ValueEnvAdapter(Corridor().timeLimited(100)), seed: 42)
try await agent.learn(copies: 8, totalTimesteps: 50_000) {
    try ValueEnvAdapter(Corridor().timeLimited(100))
}

let result = try await agent.evaluate(on: Corridor().timeLimited(100), episodes: 20)
print(result.meanReward)
```

To train on one environment, call `learn(totalTimesteps:)`, which uses the one the agent was created with.

### Draw and record

Implement ``ValueEnvironment/renderValue(mode:)`` to draw the current state. Return `nil` for modes that you don't support:

<!-- example
struct Corridor: ValueEnvironment {
    let valueObservationSpace: BoxValueSpace
    let valueActionSpace: DiscreteValueSpace
    var position: Float = 0

    init() throws {
        valueObservationSpace = try BoxValueSpace(low: 0, high: 1, shape: [1])
        valueActionSpace = try DiscreteValueSpace(n: 2)
    }

    mutating func resetValue(
        seed: UInt64?, options: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        ValueReset(observation: try TensorValue([0], shape: [1]))
    }

    mutating func stepValue(_ action: Int) throws -> ValueStep<TensorValue<Float>> {
        ValueStep(
            observation: try TensorValue([0], shape: [1]), reward: 0, terminated: false,
            truncated: false)
    }
}
-->
```swift
import CoreGraphics
import Gymnazo

extension Corridor {
    func renderValue(mode: RenderMode) throws -> RenderOutput? {
        guard mode == .rgbArray,
            let context = CGContext(
                data: nil, width: 440, height: 40, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }
        context.setFillColor(red: 0.2, green: 0.5, blue: 1, alpha: 1)
        context.fillEllipse(in: CGRect(x: Double(position) * 400, y: 0, width: 40, height: 40))
        return context.makeImage().map { .rgbArray($0) }
    }
}
```

Everything that needs frames then works, such as ``RecordVideo``:

<!-- example
typealias Corridor = CartPoleValueEnvironment
let folder = URL(filePath: "/tmp/videos")
-->
```swift
var env = try ValueEnvAdapter(Corridor().timeLimited(100), renderMode: .rgbArray)
    .recordingVideo(to: folder)
```

### Register it once

``Gymnazo/registerValue(id:displayName:description:category:metadata:maxEpisodeSteps:rewardThreshold:nondeterministic:entryPoint:)`` makes the environment available by ID, both as an ``Env`` and as a typed environment:

<!-- example
typealias Corridor = CartPoleValueEnvironment
-->
```swift
await Gymnazo.registerValue(id: "Corridor", maxEpisodeSteps: 100) { _ in try Corridor() }

let env = try await Gymnazo.make("Corridor", renderMode: .rgbArray)
let typed = try await Gymnazo.makeValue("Corridor")
```

The closure gets the options passed to `make` or `makeValue`.

### Writing an environment with MLXArray

An ``Env`` takes and returns `MLXArray` values. Read a discrete action with `item`, and create observations from `Float` values, because MLX can't use `float64` on the GPU:

```swift
import Gymnazo
import MLX

struct MyEnv: Env {
    var actionSpace: any Space { Discrete(n: 2) }
    var observationSpace: any Space { Box(low: -1, high: 1, shape: [4]) }
    var spec: EnvSpec?
    var renderMode: RenderMode?

    mutating func step(_ action: MLXArray) throws -> Step {
        let push: Float = action.item(Int.self) == 1 ? 1 : -1
        return Step(
            obs: MLXArray([push, 0, 0, 0]), reward: 0, terminated: false, truncated: false)
    }

    mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        Reset(obs: MLXArray.zeros([4]))
    }
}

await Gymnazo.register(id: "MyEnv", entryPoint: { _ in
    MyEnv()
}, maxEpisodeSteps: 200)

var env = try await Gymnazo.make("MyEnv")
```

An ``Env`` trains, evaluates and records the same way, without the adapter:

<!-- example
typealias MyEnv = CartPole
-->
```swift
let agent = try DQN(env: MyEnv())
try await agent.learn(copies: 4, totalTimesteps: 100_000) { try MyEnv().timeLimited(200) }
let result = try await agent.evaluate(on: MyEnv().timeLimited(200), episodes: 20)
```

## Checking a custom environment

``Gymnazo/checkEnv(_:skipRenderCheck:skipCloseCheck:)`` runs the same kind of checks as Gymnasium's `check_env`. It resets and steps the environment, so pass a fresh instance, and wrap a typed environment in ``ValueEnvAdapter``. A failed check throws ``EnvCheckError``, and allowed but questionable behavior comes back as warnings:

<!-- example
typealias MyEnv = CartPole
-->
```swift
let warnings = try Gymnazo.checkEnv(MyEnv())
for warning in warnings {
    print("warning:", warning)
}
```

## Creating by ID

Gymnazo has a registry like Gymnasium's, so you can create environments by string ID:

```swift
import Gymnazo
import MLX

var env = try await Gymnazo.make("CartPole")
```

Environments from `make` use `MLXArray` for observations and actions. See <doc:Getting-Started> for the complete list of available environments.

## Options

Some environments accept additional keyword arguments (for example, render mode or physics parameters):

```swift
import Gymnazo

let env = try await Gymnazo.make("LunarLander", options: [
    "render_mode": "rgb_array",
    "enable_wind": false
])
```

`options` is an `EnvOptions` dictionary, and each environment validates and interprets supported keys.

## Default wrappers applied by `make`

By default, `Gymnazo.make(...)` applies wrappers like ``PassiveEnvChecker``, ``OrderEnforcing``, and ``TimeLimit``. You can control that behavior via parameters like `disableEnvChecker`, `disableRenderOrderEnforcing`, and `maxEpisodeSteps`.

## Listing and saving specs

``Gymnazo/printRegistry(columns:excludeGroups:registry:)`` prints every registered id, grouped by namespace or category, like Gymnasium's `pprint_registry`. Use ``Gymnazo/formattedRegistry(columns:excludeGroups:registry:)`` to get the same table as a string.

An ``EnvSpec`` can be written as JSON with ``EnvSpec/toJSON(prettyPrinted:)`` and read back with ``EnvSpec/fromJSON(_:registry:wrapperEntryPoints:)``. Entry points are closures, so the JSON stores the id and the spec gets its entry point from the registry when it is read:

```swift
await Gymnazo.printRegistry()

guard let spec = await Gymnazo.registry()["CartPole"] else { return }
let json = try spec.toJSON(prettyPrinted: true)
let restored = try await EnvSpec.fromJSON(json)
var env = try await Gymnazo.make(restored)
```

## Topics

### Writing Environments

- ``ValueEnvironment``
- ``ValueEnvAdapter``
- ``Env``
- ``Gymnazo/registerValue(id:displayName:description:category:metadata:maxEpisodeSteps:rewardThreshold:nondeterministic:entryPoint:)``

### Creating and Registering

- ``Gymnazo/make(_:renderMode:maxEpisodeSteps:autoreset:disableEnvChecker:disableRenderOrderEnforcing:recordEpisodeStatistics:recordBufferLength:recordStatsKey:options:)-(String,_,_,_,_,_,_,_,_,_)``
- ``Gymnazo/make(_:renderMode:maxEpisodeSteps:autoreset:disableEnvChecker:disableRenderOrderEnforcing:recordEpisodeStatistics:recordBufferLength:recordStatsKey:options:)-(EnvSpec,_,_,_,_,_,_,_,_,_)``
- ``Gymnazo/register(id:displayName:description:category:metadata:entryPoint:maxEpisodeSteps:rewardThreshold:nondeterministic:autoreset:options:)``
- ``EnvSpec``
- ``EnvOptions``
- ``EnvCategory``
- ``EnvMetadata``
- ``WrapperSpec``
- ``GymnazoRegistry``
- ``ValueEnvSpec``
- ``ValueGymnazoRegistry``
- ``JSONValue``

### Checking Environments

- ``Gymnazo/checkEnv(_:skipRenderCheck:skipCloseCheck:)``
- ``EnvCheckError``
- ``PassiveEnvChecker``

### Inspecting the Registry

- ``Gymnazo/printRegistry(columns:excludeGroups:registry:)``
- ``Gymnazo/formattedRegistry(columns:excludeGroups:registry:)``
- ``EnvSpec/toJSON(prettyPrinted:)``
- ``EnvSpec/fromJSON(_:registry:wrapperEntryPoints:)``

### Vector Creation

- ``Gymnazo/makeVec(_:numEnvs:renderMode:maxEpisodeSteps:disableEnvChecker:disableRenderOrderEnforcing:recordEpisodeStatistics:recordBufferLength:recordStatsKey:autoresetMode:options:)``
- ``Gymnazo/makeVecAsync(_:numEnvs:renderMode:maxEpisodeSteps:disableEnvChecker:disableRenderOrderEnforcing:recordEpisodeStatistics:recordBufferLength:recordStatsKey:autoresetMode:options:)``
