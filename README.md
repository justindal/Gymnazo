<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/gymnazo-header-dark.png">
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/gymnazo-header-light.png">
    <img alt="Gymnazo" src=".github/assets/gymnazo-header-light.png" width="500">
  </picture>
</p>

[![](https://img.shields.io/endpoint?url=https%3A%2F%2Fswiftpackageindex.com%2Fapi%2Fpackages%2Fjustindal%2FGymnazo%2Fbadge%3Ftype%3Dswift-versions)](https://swiftpackageindex.com/justindal/Gymnazo)
[![](https://img.shields.io/endpoint?url=https%3A%2F%2Fswiftpackageindex.com%2Fapi%2Fpackages%2Fjustindal%2FGymnazo%2Fbadge%3Ftype%3Dplatforms)](https://swiftpackageindex.com/justindal/Gymnazo)
[![Swift Tests](https://github.com/justindal/Gymnazo/actions/workflows/main.yml/badge.svg)](https://github.com/justindal/Gymnazo/actions/workflows/main.yml)

Gymnazo is a reinforcement learning toolkit written in Swift for Apple platforms. It provides Gymnasium-style environments, vector collection, and utilities for building and testing reinforcement learning algorithms, with implementations inspired by Stable-Baselines3. Gymnazo uses [MLX Swift](https://github.com/ml-explore/mlx-swift) to benefit Apple Silicon devices.

## Requirements

- macOS 15+ / iOS 18+
- Apple Silicon (M-series or A-series chips)
- Swift 6.0+

MLX doesn't run in the iOS Simulator, so run environments and agents that use `MLXArray` on a Mac or a device. In the Simulator, `Gymnazo.make` and the agents throw `GymnazoError.unsupportedPlatform`, but creating a `Box` yourself stops the process. Typed environments such as `CartPoleValueEnvironment` also run in the Simulator. To train there anyway, see [Training in the iOS Simulator](#training-in-the-ios-simulator).

## Installation

### Xcode

Add `https://github.com/justindal/Gymnazo.git` as a package dependency and add Gymnazo as a dependency to your target.

### Swift Package Manager

Add Gymnazo to your `Package.swift`:

<!-- example: skip -->
```swift
dependencies: [
    .package(url: "https://github.com/justindal/Gymnazo.git", from: "0.18.0")
]
```

Then add it to your target:

<!-- example: skip -->
```swift
.target(
    name: "App",
    dependencies: [
        .product(name: "Gymnazo", package: "Gymnazo")
    ]
)
```

The first build compiles MLX and its Metal shaders, which takes two to three minutes on an M4 Pro. Later builds reuse them.

> **Note**: Train in Release builds. Debug builds, which Xcode uses when you press Run, train about six times slower. To change this, set the build configuration to Release under Product > Scheme > Edit Scheme > Run.

## Building & Testing

> **Note**: `swift build` needs Xcode 27.3 or later, because older versions don't build MLX's Metal shaders from the command line. Otherwise, build with Xcode or `xcodebuild`.

```bash
xcodebuild \
  -scheme Gymnazo-Package \
  -destination 'platform=macOS,arch=arm64' \
  -skipPackagePluginValidation \
  -parallel-testing-enabled NO \
  test
```

Or open the package in Xcode and build/test.

The package also includes an Apple Silicon profiler for typed collection, batched replay insertion, single and vector DQN training, PPO, CNN training, memory usage, and compile warm-up:

```bash
xcodebuild \
  -scheme GymnazoProfiler \
  -destination 'platform=macOS,arch=arm64' \
  -configuration Release \
  -derivedDataPath /tmp/gymnazo-profiler \
  ENABLE_TESTABILITY=NO ENABLE_CODE_COVERAGE=NO \
  build
/tmp/gymnazo-profiler/Build/Products/Release/GymnazoProfiler
```

## Quick Start

Gymnazo closely follows the Gymnasium API:

```swift
import Gymnazo

@main
struct Demo {
    @MainActor
    static func main() async throws {
        var env = try await Gymnazo.make("CartPole")
        let reset = try env.reset()
        var observation = reset.obs
        var generator = SeededGenerator(seed: 42)
        var done = false
        var totalReward = 0.0

        while !done {
            let action = env.actionSpace.sample(using: &generator)

            let step = try env.step(action)

            totalReward += step.reward
            observation = step.obs
            done = step.terminated || step.truncated
        }

        _ = observation
        print("Episode finished with reward: \(totalReward)")
    }
}
```

## Vector Environments
Gymnazo provides compatibility vector environments plus a typed Swift-value vector boundary. Use the typed boundary when environment state should stay out of MLX and concurrency transfers:

```swift
import Gymnazo

let vector = try await Gymnazo.makeValueVec(
    "CartPole",
    numEnvs: 4,
    mode: .parallel,
    autoresetMode: .sameStep
)
let reset = try await vector.reset(seed: 42)
let step = try await vector.step([
    .discrete(0), .discrete(1), .discrete(0), .discrete(1)
])
_ = (reset.observations, step.rewards)
try await vector.close()
```

The compatibility vector APIs remain available for existing `Env`/`MLXArray` integrations. They run on the main actor and take one action per environment:

```swift
import Gymnazo
import MLX

@MainActor
func stepVector() async throws {
    let syncEnv = try await Gymnazo.makeVec("CartPole", numEnvs: 4)
    _ = try syncEnv.reset(seed: 42)
    let actions = [1, 0, 1, 0].map { MLXArray(Int32($0)) }
    let step = try syncEnv.step(actions)
    print(step.rewards)
}
```

`AsyncVectorEnv` preserves the compatibility API but serializes access through the main actor. Use `makeValueVec(..., mode: .parallel)` for actor-owned parallel collection.

## Wrappers

Wrappers let you modify environment behavior without changing its implementation.

When you call `Gymnazo.make(...)`, wrappers are applied automatically in the following order:

1. `PassiveEnvChecker` (disable with `disableEnvChecker: true`)
2. `OrderEnforcing`
3. `TimeLimit` (controlled via `maxEpisodeSteps`, use `-1` to disable)

```swift
import Gymnazo

// default
var env = try await Gymnazo.make("CartPole")

// customize environment behavior
var customEnv = try await Gymnazo.make(
    "CartPole",
    maxEpisodeSteps: 500,
    disableEnvChecker: true,
    recordEpisodeStatistics: true
)

// wrappers can also be applied using the chainable extension methods
let chainedEnv = try CartPole()
    .validated(maxSteps: 500)
    .observationsNormalized()
```

Rendering wrappers mirror Gymnasium's: `RecordVideo` (MP4 or GIF), `HumanRendering` (live frames for SwiftUI through `FrameStream`), `AddRenderObservation` (pixel observations), and `RenderCollection`. See [Rendering & Video](#rendering--video).

Typed value environments provide the same composition model without `MLXArray` crossing environment boundaries. Available typed wrappers include time limits, autoreset, episode statistics, observation/action/reward transforms, reshape, delay, time-aware observations, max-and-skip, sticky actions, reward clipping, and dictionary/tuple filtering.

## Environment Catalog

Gymnazo currently contains the following environments:

| Category            | Environments                                                                 |
| ------------------- | ---------------------------------------------------------------------------- |
| **Arcade**          | `FlappyBird`, `Snake`, `Minesweeper`, `2048`, `FallingBlocks`, `BrickBreaker`, `MetroRunner-v0` |
| **Classic Control** | `CartPole`, `MountainCar`, `MountainCarContinuous`, `Acrobot`, `Pendulum`, `Drone` |
| **Box2D**           | `LunarLander`, `LunarLanderContinuous`, `CarRacing`, `CarRacingDiscrete`     |
| **ToyText**         | `FrozenLake`, `Taxi`, `CliffWalking`, `Blackjack`, `KeyDoor`                 |

An optional package in [`MuJoCo`](MuJoCo/README.md) adds `InvertedPendulum`, simulated by MuJoCo.

### Gymnasium IDs and options

Unversioned IDs keep Gymnazo's defaults. Gymnasium's versioned IDs are also registered, with Gymnasium's registered options, episode limits, and reward thresholds, so ported code behaves the same:

`CartPole-v0`, `CartPole-v1`, `MountainCar-v0`, `MountainCarContinuous-v0`, `Pendulum-v1`, `Acrobot-v1`, `Blackjack-v1` (`sab: true`), `FrozenLake-v1`, `FrozenLake8x8-v1`, `CliffWalking-v1`, `CliffWalkingSlippery-v1`, `Taxi-v4`, `LunarLander-v3`, `LunarLanderContinuous-v3`, `CarRacing-v3`

Creation options use Gymnasium's names, for example `sutton_barto_reward` (CartPole), `reward_schedule` (FrozenLake), `rainy_probability` (Taxi), and `continuous` (LunarLander, CarRacing). Bundled environments throw `GymnazoError.invalidConfiguration` for an unknown option or a value of the wrong type, as Gymnasium raises on unexpected keyword arguments.

```swift
var env = try await Gymnazo.make(
    "LunarLander-v3",
    options: ["continuous": true, "enable_wind": true, "render_mode": "rgb_array"]
)
```

See the [documentation](https://swiftpackageindex.com/justindal/gymnazo/main/documentation/gymnazo/creating-environments#Writing-your-own-environment) to learn more about the included environments and how to register custom environments.

## Rendering & Video

Every bundled environment supports `rgb_array` rendering, returning a `CGImage` drawn with CoreGraphics (no main actor required). Use it to record videos, show live frames, or train on pixels:

```swift
import Foundation
import Gymnazo

let folder = URL.documentsDirectory.appending(path: "videos")
var env = try CartPole(renderMode: .rgbArray)
    .recordingVideo(to: folder, episodeTrigger: { $0 % 10 == 0 }, format: .mp4)

_ = try env.reset(seed: 0)
let frame = try env.render()?.image   // 600 × 400 CGImage
env.close()                           // finishes the open video
```

`saveVideo(frames:videoFolder:...)` writes frames you already collected, like `gymnasium.utils.save_video`. See the [Rendering & Video guide](https://swiftpackageindex.com/justindal/Gymnazo/main/documentation/gymnazo/rendering-and-video).

MetroRunner and CarRacing also have live 3D views for SwiftUI, drawn with RealityKit. They are in a separate library, so apps that don't use them don't link RealityKit. Add the `GymnazoRealityKit` product to your target, then pass a new snapshot after every step:

<!-- example
import Gymnazo
let env = try MetroRunner()
-->
```swift
import GymnazoRealityKit

MetroRunner3DView(snapshot: env.currentSnapshot)
```

## Spaces

Spaces describe valid actions/observations:

`Discrete`, `Box`, `MultiDiscrete`, `MultiBinary`, `TextSpace`, `Tuple`, `Dict`, `SequenceSpace`, `Graph`

## Reinforcement Learning Algorithms

Gymnazo includes common reinforcement learning algorithm implementations inspired by Stable-Baselines3. Algorithms have support for callbacks, checkpointing, and save/load.

| Algorithm | Type | Action Space |
|-----------|------|--------------|
| `DQN` | Deep Q-Network | Discrete |
| `SAC` | Soft Actor-Critic | Continuous |
| `PPO` | Proximal Policy Optimization | Discrete + Continuous + MultiDiscrete + MultiBinary |
| `TD3` | Twin Delayed DDPG | Continuous |
| `TabularAgent` | Q-Learning / SARSA | Discrete (small) |

An agent takes ownership of its environment, so make a new one for each agent:

```swift
import Gymnazo

let ppo = try PPO(
    env: try await Gymnazo.make("CartPole"),
    config: PPOConfig(nSteps: 128, batchSize: 32, nEpochs: 4)
)
try await ppo.learn(totalTimesteps: 100_000, callbacks: nil)

let action = try await ppo.act(observation: [0, 0, 0.05, 0])
```

DQN can get worse while it trains, so evaluate it regularly and keep the best agent:

```swift
import Foundation
import Gymnazo

let bestURL = URL.documentsDirectory.appending(path: "cartpole")
let evaluation = EvalCallback(
    evalEnv: try await Gymnazo.make("CartPole"),
    config: EvalCallbackConfig(evalFreq: 5_000, nEvalEpisodes: 10),
    bestModelSavePath: bestURL
)

let dqn = try DQN(
    env: try await Gymnazo.make("CartPole"),
    learningRate: ConstantLearningRate(2.3e-3),
    policyConfig: DQNPolicyConfig(netArch: [256, 256]),
    config: DQNConfig(
        bufferSize: 100_000,
        learningStarts: 1_000,
        batchSize: 64,
        trainFrequency: TrainFrequency(frequency: 256, unit: .step),
        gradientSteps: .fixed(128),
        targetUpdateInterval: 10,
        explorationFraction: 0.16,
        explorationFinalEps: 0.04
    )
)
try await dqn.learn(totalTimesteps: 50_000, callbacks: [evaluation])

let best = try await DQN.load(from: bestURL)
```

Both reach 500 out of 500, the best score, on every seed tried: five for PPO, and ten for DQN. On an M4 Pro, PPO takes about 50 seconds and DQN about 30 in a Release build. The guide linked below has scores for SAC and TD3.

Save an agent at any time with `save(to:)`, and load it with `load(from:)`.

Checkpoint loaders accept replacement learning settings while preserving learned
weights, policy architecture, and step counters. Continue toward a new total step
target with `learn(totalTimesteps:callbacks:resetProgress:)`, passing
`resetProgress: false`. Loading also restores optimizer state and the statistics of
`NormalizeObservation` and `NormalizeReward` wrappers around `env`; restoring replay
data for DQN, SAC, or TD3 requires an unchanged replay layout.

`LearnCallbacks(onPhase:)` reports compilation, updating, and collection phases
during DQN, PPO, SAC, and TD3 training. PPO also reports its entropy coefficient
as `train/ent_coef` in training metrics.

[`Examples/CartPoleTrainer`](Examples/CartPoleTrainer) is a small iOS app that trains an agent, draws it while it learns and charts its scores.

See the [Reinforcement Learning guide](https://swiftpackageindex.com/justindal/Gymnazo/main/documentation/gymnazo/reinforcement-learning) for detailed usage, configuration, and callbacks.

DQN, PPO, SAC and TD3 can also read observations with a network you write yourself. See the [custom networks guide](https://swiftpackageindex.com/justindal/Gymnazo/main/documentation/gymnazo/custom-networks).

For typed policy inference and collection, see the [typed value boundary guide](https://swiftpackageindex.com/justindal/Gymnazo/main/documentation/gymnazo/typed-value-boundary).

## Training in the iOS Simulator

With a small change to MLX, agents train in the Simulator on the CPU. That is enough to work on an app's screens, but slow: 2,000 steps of DQN on CartPole take about 35 seconds in a Debug build on an M4 Pro.

1. Clone the mlx-swift version that your project uses next to your project:

   ```sh
   git clone --branch 0.33.1 --recurse-submodules https://github.com/ml-explore/mlx-swift
   ```

2. In `mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/allocator.cpp`, add `#include <TargetConditionals.h>` and leave out the shared heap in the Simulator:

   ```cpp
   #if !TARGET_OS_SIMULATOR
     heap_ = NS::TransferPtr(device_->newHeap(heap_desc));
     residency_sets_.insert(heap_.get());
   #endif
   ```

3. Drag the `mlx-swift` folder into your Xcode project, or add `.package(path: "../mlx-swift")` to your `Package.swift`. It then replaces the downloaded copy.
4. In Product > Scheme > Edit Scheme > Run > Arguments, add the environment variable `MLX_METAL_GPU_ARCH` with the value `applegpu_g16p`. MLX can't read the name of the Simulator's GPU. The variable also stops Gymnazo from throwing `unsupportedPlatform`.
5. Turn MLX's compilation off and do everything that uses `MLXArray` on the CPU:

```swift
import Gymnazo
import MLX

compile(enable: false)
try await Device.withDefaultDevice(.cpu) { @Sendable in
    let model = try DQN(env: try await Gymnazo.make("CartPole"))
    try await model.learn(totalTimesteps: 2_000, callbacks: nil)
}
```

## TODO
- [ ] add end-to-end training lifecycle coverage for all bundled algorithms
- [ ] move ExploreRL training collection to typed vectors and typed replay/rollout ingestion
- [ ] expand exact seeded traces to every bundled environment
- [ ] add optional environment families after typed boundary validation



## Documentation
To learn more about Gymnazo, please refer to the 
[documentation](https://swiftpackageindex.com/justindal/Gymnazo/main/documentation/gymnazo) hosted on Swift Package Index. The [changelog](CHANGELOG.md) lists what changed in each release.

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test and open a pull request.

## License

MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

- [Farama Foundation](https://farama.org/)
- [OpenAI](https://openai.com/)
- [MLX Swift](https://github.com/ml-explore/mlx-swift)
- [Box2D](https://box2d.org/)
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
