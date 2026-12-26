# Reinforcement Learning

Gymnazo includes a reinforcement learning module inspired by Stable-Baselines3.

## Overview

The RL module provides ready-to-use algorithm implementations that work with any Gymnazo environment. All algorithms are Swift actors, making them safe for concurrent use and easy to integrate with SwiftUI apps via callbacks.

Five algorithms are supported:

| Algorithm | Type | Action Space | Use Case |
|-----------|------|--------------|----------|
| ``DQN`` | Deep Q-Network | Discrete | CartPole, LunarLander, Atari-style |
| ``SAC`` | Soft Actor-Critic | Continuous | Pendulum, MountainCarContinuous, robotics |
| ``PPO`` | Proximal Policy Optimization | Discrete + Continuous + MultiDiscrete + MultiBinary | General-purpose on-policy training |
| ``TD3`` | Twin Delayed DDPG | Continuous | MountainCarContinuous, Pendulum, robotics |
| ``TabularAgent`` | Q-Learning / SARSA | Discrete (small) | FrozenLake, Taxi, CliffWalking |

## What to expect

These runs show whether your setup works. Each row is the first example of that algorithm in this guide on five seeds, trained in a Release build on an M4 Pro, then scored on 100 episodes. Debug builds are about six times slower.

| Agent | Environment | Steps | Mean score of each seed | Time per run |
|-------|-------------|-------|-------------------------|--------------|
| ``DQN``, best agent | CartPole | 50,000 | 500, 500, 500, 500, 500 | 26 to 36 s |
| ``PPO`` | CartPole | 100,000 | 500, 500, 500, 500, 500 | 47 to 70 s |
| ``SAC`` | Pendulum | 20,000 | -130, -143, -153, -147, -130 | 51 to 64 s |
| ``TD3`` | Pendulum | 20,000 | -133, -146, -153, -146, -129 | 32 to 67 s |

500 is the best score in CartPole. In Pendulum, scores are never above 0, and an agent that swings the pendulum up and keeps it there gets about -150.

## DQN (Deep Q-Network)

``DQN`` is an off-policy algorithm for discrete action spaces. It uses a replay buffer and a target network for stable training.

<!-- example
let bestURL = URL.temporaryDirectory.appending(path: "cartpole")
-->
```swift
import Foundation
import Gymnazo

let evaluation = EvalCallback(
    evalEnv: try await Gymnazo.make("CartPole"),
    config: EvalCallbackConfig(evalFreq: 5_000, nEvalEpisodes: 10),
    bestModelSavePath: bestURL
)

let model = try DQN(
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
try await model.learn(totalTimesteps: 50_000, callbacks: [evaluation])

let best = try await DQN.load(from: bestURL)
```

DQN can get worse while it trains, so ``EvalCallback`` scores the agent every 5,000 steps and saves the best one. On ten seeds, the last agent scored between 103 and 500, and the best one always 500. The settings come from [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/dqn.yml). `DQN(env:)` without settings uses the defaults of Stable-Baselines3, which are made for images and score poorly on CartPole.

`targetUpdateInterval` counts environment steps between target network updates, not gradient steps.

Creating or loading a DQN or PPO agent throws ``GymnazoError/invalidConfiguration(_:)`` when a setting is out of range, such as a negative `batchSize`.

`Discrete` and `MultiDiscrete` observations, such as FrozenLake's, are one-hot encoded before they reach the network. This applies to every deep RL algorithm.

Four well-known changes to DQN are available as settings. All are off by default, and none is better on every environment. Try three-step returns first:

```swift
let model = try DQN(
    env: try await Gymnazo.make("LunarLander"),
    config: DQNConfig(nSteps: 3)
)
```

- [N-step returns](https://arxiv.org/abs/1710.02298), `nSteps`: the learning target adds up the rewards of the next few steps before it estimates the rest, which passes late rewards back faster. Those steps include the random moves of exploration, so large values can teach the agent wrong values.
- [Prioritized replay](https://arxiv.org/abs/1511.05952), `prioritizedReplay: PrioritizedReplay()`: training repeats the transitions with the largest errors more often, which helps where few of them matter. See ``PrioritizedReplay`` for its settings.
- [Double DQN](https://arxiv.org/abs/1509.06461), `doubleQ`: the Q-network picks the next action and the target network scores it. DQN lets the target network do both, which tends to overrate actions.
- [Dueling networks](https://arxiv.org/abs/1511.06581), `dueling` in ``DQNPolicyConfig``: the network estimates how good a state is apart from how much better each action is, which helps where most actions make little difference.

This is how they did on four environments, as the average of ten seeds:

| Setting | CartPole | LunarLander | 2048 | Minesweeper, games won |
|---------|----------|-------------|------|------------------------|
| None | 364 | 87 | 1761 | 68% |
| `nSteps: 3` | 442 | **142** | **2158** | 58% (worse) |
| Prioritized replay | 402 | -34 (worse) | **2206** | 68% |
| `doubleQ` | 309 | 66 | 1845 | **71%** |
| `dueling` | 376 | 66 | 1977 | 67% |
| All four | 425 | 106 | **2139** | 58% (worse) |

Bold results are better than no setting, and those marked as worse are worse, by more than the seeds explain (permutation test, p < 0.05 after correcting for the five comparisons on each environment). The other differences can be chance.

- `nSteps: 3` helped on LunarLander and 2048. On CartPole it reached high scores earlier, but the scores at the end were not clearly better. It hurt on Minesweeper.
- Prioritized replay helped on 2048 and hurt on LunarLander, so compare it with and without on your environment.
- `doubleQ` helped a little on Minesweeper only, and `dueling` was not clearly better anywhere.
- All four together scored no higher than `nSteps: 3` alone.

Each score is the average over the second half of training, from evaluations every tenth of the run. CartPole trained for 50,000 steps with the settings above, and LunarLander for 100,000 with those of RL Baselines3 Zoo. 2048 and Minesweeper trained for 100,000 steps with settings that were not tuned. All networks had two layers of 256 units.

To replace the layers that read observations with your own, see <doc:Custom-Networks>.

Agents count discrete actions from 0, so an action space with another `start` throws. Use a space that starts at 0, and add the start in your environment's `step`.

`Dict`, `Tuple` and `OneOf` observations have to be flattened to one vector first, or creating the agent throws. ``TabularAgent`` takes a `Tuple` of `Discrete` spaces as it is:

```swift
let blackjack = try await Gymnazo.make("Blackjack").observationsFlattened()
let model = try DQN(env: blackjack)
```

## SAC (Soft Actor-Critic)

``SAC`` is an off-policy algorithm for continuous action spaces. It maximizes both reward and entropy for robust exploration.

```swift
import Gymnazo

let env = try await Gymnazo.make("Pendulum")

let model = try SAC(env: env)

try await model.learn(totalTimesteps: 20_000, callbacks: nil)
```

Configure SAC with ``OffPolicyConfig`` and ``SACNetworksConfig``:

<!-- example
var env = try await Gymnazo.make("Pendulum")
-->
```swift
let model = try SAC(
    env: env,
    learningRate: ConstantLearningRate(3e-4),
    config: OffPolicyConfig(
        learningStarts: 1000,
        batchSize: 256,
        gamma: 0.99
    ),
    entCoef: .auto()
)
```

## PPO (Proximal Policy Optimization)

``PPO`` is an on-policy actor-critic algorithm that collects rollout trajectories and optimizes a clipped surrogate objective.

```swift
import Gymnazo

let env = try await Gymnazo.make("CartPole")

let model = try PPO(
    env: env,
    learningRate: ConstantLearningRate(3e-4),
    policyConfig: PPOPolicyConfig(featuresExtractor: .flatten),
    config: PPOConfig(
        nSteps: 128,
        batchSize: 32,
        nEpochs: 4,
        gamma: 0.99,
        gaeLambda: 0.95,
        clipRange: 0.2
    )
)

try await model.learn(totalTimesteps: 100_000, callbacks: nil)
```

## TD3 (Twin Delayed DDPG)

``TD3`` is an off-policy algorithm for continuous action spaces. It improves on DDPG by using two critic networks and a delayed actor update to reduce overestimation bias.

```swift
import Gymnazo

let env = try await Gymnazo.make("Pendulum")

let model = try TD3(env: env)

try await model.learn(totalTimesteps: 20_000, callbacks: nil)
```

Configure TD3 with ``OffPolicyConfig``, ``TD3PolicyConfig``, and ``TD3AlgorithmConfig``:

<!-- example
var env = try await Gymnazo.make("Pendulum")
-->
```swift
let model = try TD3(
    env: env,
    learningRate: ConstantLearningRate(1e-3),
    policyConfig: TD3PolicyConfig(
        netArch: nil,       // uses [400, 300] defaults
        nCritics: 2
    ),
    algorithmConfig: TD3AlgorithmConfig(
        policyDelay: 2,
        targetPolicyNoise: 0.2,
        targetNoiseClip: 0.5,
        actionNoise: .normal(std: 0.1)
    ),
    config: OffPolicyConfig(
        learningStarts: 1000,
        batchSize: 256,
        gamma: 0.99
    )
)
```

## Tabular Agents (Q-Learning / SARSA)

``TabularAgent`` implements classic tabular methods for small discrete state and action spaces. Choose between Q-Learning (off-policy) and SARSA (on-policy) via ``TabularAgent/UpdateRule``.

```swift
import Gymnazo

let env = try await Gymnazo.make("FrozenLake", options: ["is_slippery": false])

let agent = try TabularAgent(
    env: env,
    updateRule: .qLearning,
    config: TabularConfig(
        learningRate: 0.1,
        gamma: 0.99,
        epsilon: 1.0,
        epsilonDecay: 0.995,
        minEpsilon: 0.01
    )
)

try await agent.learn(totalTimesteps: 100_000, callbacks: nil)
```

## Action masks

Some environments report which actions are allowed, under ``EnvInfoKey/actionMask`` in `info`. Taxi, 2048, Minesweeper and Falling Blocks do, for example. ``DQN``, ``PPO`` and ``TabularAgent`` then explore, play and learn with allowed actions only. Without a mask, an agent can get stuck repeating a move that does nothing.

To turn masks off, set `usesActionMasks` to `false` in ``DQNConfig``, ``PPOConfig`` or ``TabularConfig``.

Training and `evaluate` read the mask themselves. When you step the environment yourself, pass it on:

```swift
import Gymnazo

let agent = try DQN(env: try await Gymnazo.make("2048"))
try await agent.learn(totalTimesteps: 100_000, callbacks: nil)

var game = try TwentyFortyEightValueEnvironment()
let start = try game.resetValue(seed: 1)
let action = try await agent.act(observation: start.observation, actionMask: start.actionMask)
```

For a batch of observations, pass `actionMasks`. ``PPO`` only follows masks of a ``Discrete`` action space, and throws when another one reports a mask. ``SAC`` and ``TD3`` have continuous actions, which have no masks.

Wrappers that repeat or change actions, such as ``StickyAction``, can still send a forbidden one.

To report a mask from your own environment, see <doc:Creating-Environments>.

## Callbacks

All algorithms accept ``LearnCallbacks`` for monitoring training progress and controlling execution. This is useful for updating UI during training.

<!-- example
let model = try DQN(env: try await Gymnazo.make("CartPole"))
-->
```swift
let callbacks = LearnCallbacks(
    onStep: { currentTimestep, totalTimesteps, _ in
        // Return false to stop training early
        return true
    },
    onEpisodeEnd: { reward, length in
        print("Episode finished: reward=\(reward), length=\(length)")
    },
    onTrain: { metrics in
        if let loss = metrics[.loss] {
            print("Loss: \(loss)")
        }
    }
)

try await model.learn(totalTimesteps: 50_000, callbacks: callbacks)
```

``MetricKey`` lists the metrics and which algorithms report them. Looking one up gives `nil` when the algorithm doesn't report it. Strings work too, but the names differ: `loss` for DQN and SAC, and `train/loss` for PPO.

### Callback objects and logging

`learn` also accepts ``Callback`` objects and a ``Logger``. Callbacks run on the agent between steps, so they can evaluate or save it while it trains:

<!-- example
let folder = URL.temporaryDirectory.appending(path: "logs")
let model = try DQN(env: try await Gymnazo.make("CartPole"))
-->
```swift
let evaluation = EvalCallback(
    evalEnv: try await Gymnazo.make("CartPole"),
    config: EvalCallbackConfig(evalFreq: 5_000, nEvalEpisodes: 10),
    bestModelSavePath: folder.appending(path: "best")
)
let checkpoints = CheckpointCallback(saveFreq: 10_000, savePath: folder)

try await model.learn(
    totalTimesteps: 50_000,
    callbacks: [evaluation, checkpoints],
    logger: StandardLogger(outputs: [.csv(folder.appending(path: "progress.csv"))])
)
```

The best agent and each checkpoint are directories that the algorithm's `load` can read. They leave out the replay buffer. The logger receives episode, timing, training and evaluation metrics; `logInterval` sets how often it writes. Pass ``LearnCallbacks`` as `events` to use both kinds.

`learn` takes ownership of the callbacks and logger, so read results from the log or saved files.

When an evaluation fails, `learn` stops and throws the error. A checkpoint that can't be saved is reported in the console, and training goes on. ``StandardLogger`` prints the first error for each file it can't write, or passes it to `onError`.

To write your own, implement ``Callback`` and keep the ``TrainingAgent`` from `onAttach(to:)`. Return `false` from `onStep(locals:)` to stop training.

### Evaluation

`evaluate()` returns an ``EvaluationResult`` with the mean reward, spread and episode lengths:

<!-- example
let model = try DQN(env: try await Gymnazo.make("CartPole"))
-->
```swift
let result = try await model.evaluate(episodes: 10)
print(result.meanReward)
```

``EvaluateCallbacks`` can be used with the `evaluate()` method. Note that its `onStep` closure takes no arguments:

<!-- example
let model = try DQN(env: try await Gymnazo.make("CartPole"))
-->
```swift
let evalCallbacks = EvaluateCallbacks(
    onStep: {
        // Return false to stop evaluation early
        return true
    },
    onEpisodeEnd: { reward, length in
        print("Episode: reward=\(reward), length=\(length)")
    }
)

try await model.evaluate(episodes: 10, deterministic: true, callbacks: evalCallbacks)
```

## Persistence

All algorithms support saving and loading checkpoints, including model weights, optimizer state, configuration, and optionally the replay buffer.

### Saving

<!-- example
let model = try DQN(env: try await Gymnazo.make("CartPole"))
-->
```swift
let saveURL = URL.documentsDirectory.appending(path: "my-agent")
try await model.save(to: saveURL)
```

### Loading

<!-- example
let saveURL = URL.temporaryDirectory.appending(path: "my-agent")
var env = try await Gymnazo.make("CartPole")
-->
```swift
let dqn = try await DQN.load(from: saveURL, env: env)
```

``SAC`` and ``PPO`` checkpoints can be loaded without an environment. Algorithms with a replay buffer can skip it:

<!-- example
let saveURL = URL.temporaryDirectory.appending(path: "my-agent")
-->
```swift
let sac = try await SAC.load(from: saveURL, includeBuffer: false)
```

Loading a ``TabularAgent`` doesn't need `await`:

<!-- example
let saveURL = URL.temporaryDirectory.appending(path: "my-agent")
var env = try await Gymnazo.make("FrozenLake")
-->
```swift
let agent = try TabularAgent.load(from: saveURL, env: env)
```

The environment is optional for the deep RL algorithms. An agent loaded without one can choose actions, and `setEnv(_:)` adds an environment for training later:

<!-- example
let saveURL = URL.temporaryDirectory.appending(path: "my-agent")
-->
```swift
let model = try await DQN.load(from: saveURL)
let action = try await model.act(observation: [0.01, -0.02, 0.03, 0.04])
```

DQN and TD3 checkpoints saved by v0.16 and earlier don't contain the agent's spaces, so loading them still takes an environment.

Loading throws ``PersistenceError`` when the checkpoint does not fit `env`, such as when a wrapper that changes the observation shape is missing. Different space bounds are allowed.

### Resuming Training

<!-- example
let saveURL = URL.temporaryDirectory.appending(path: "my-agent")
var env = try await Gymnazo.make("CartPole")
-->
```swift
let model = try await DQN.load(from: saveURL, env: env)
try await model.learn(totalTimesteps: 50_000, callbacks: nil, resetProgress: false)
```

Training with a `seed` stays reproducible across a pause. A resumed run resets the environment with a seed derived from the training seed and the current timestep, so it does not replay the start of training.

The optimizer continues from its saved moments. Checkpoints from earlier versions have none, so their optimizer starts fresh.

### Normalized Environments

A checkpoint includes the running statistics of the ``NormalizeObservation`` and ``NormalizeReward`` wrappers around the agent's environment. Pass an environment with the same wrappers to `load` and they continue with those statistics:

<!-- example
let saveURL = URL.temporaryDirectory.appending(path: "my-agent")
-->
```swift
let env = try await Gymnazo.make("Pendulum").observationsNormalized()
let model = try await SAC.load(from: saveURL, env: env)
```

``EvalCallback`` and ``TrainingAgent`` evaluate with the statistics of the training environment, as long as the evaluation environment has the same wrappers. The statistics stay fixed during the evaluation.

An environment set later with `setEnv(_:)` keeps its own statistics. Vectors passed to `learn(environments:)` are not part of the checkpoint, so copy their statistics yourself. ``NormalizationStatistics`` is `Codable`, so you can also store them:

<!-- example
let trainingEnvs = try await Gymnazo.makeValueVec("Pendulum", numEnvs: 2).observationsNormalized()
let evaluationEnvs = try await Gymnazo.makeValueVec("Pendulum", numEnvs: 2).observationsNormalized()
-->
```swift
let statistics = await trainingEnvs.statistics
try await evaluationEnvs.setStatistics(statistics)
await evaluationEnvs.setUpdateRunningMean(false)
```

## Topics

### Algorithms

- ``DQN``
- ``PPO``
- ``SAC``
- ``TD3``
- ``TabularAgent``
- ``PolicyAction``
- ``PolicyActionValue``

### DQN Settings

- ``PrioritizedReplay``
- ``DQNConfig``
- ``DQNPolicyConfig``
- ``DQNOptimizerConfig``

### PPO Settings

- ``PPOConfig``
- ``PPOPolicyConfig``

### SAC Settings

- ``OffPolicyConfig``
- ``SACNetworksConfig``
- ``SACActorConfig``
- ``SACCriticConfig``
- ``SACOptimizerConfig``
- ``EntropyCoef``

### TD3 Settings

- ``TD3PolicyConfig``
- ``TD3AlgorithmConfig``
- ``TD3ActorConfig``
- ``TD3ActionNoiseConfig``

### Tabular Settings

- ``TabularConfig``

### Shared Settings

- ``TrainFrequency``
- ``TrainFrequencyUnit``
- ``GradientSteps``
- ``NetArch``
- ``ActivationConfig``
- ``OptimizerConfig``
- ``FeaturesExtractorConfig``

### Learning Rate Schedules

- ``LearningRateSchedule``
- ``ConstantLearningRate``
- ``LinearSchedule``
- ``ExponentialSchedule``
- ``StepSchedule``
- ``CosineAnnealingSchedule``
- ``WarmupSchedule``
- ``ScheduleFunction``

### Follow Training

- ``LearnCallbacks``
- ``MetricKey``
- ``TrainingPhase``
- ``ReplayBufferAllocationInfo``
- ``EvaluateCallbacks``
- ``EvaluationResult``

### Callbacks

- ``Callback``
- ``CallbackLocals``
- ``TrainingAgent``
- ``EpisodeMonitor``
- ``CallbackList``
- ``FunctionCallback``
- ``EvalCallback``
- ``EvalCallbackConfig``
- ``CheckpointCallback``
- ``BestModelCallback``
- ``ProgressCallback``
- ``ConsoleLogCallback``

### Stop Early

- ``StopTrainingOnRewardThreshold``
- ``StopTrainingOnNoImprovement``
- ``StopTrainingOnMaxTimesteps``
- ``StopTrainingOnTimeout``

### Logging

- ``Logger``
- ``StandardLogger``
- ``LogFormat``
- ``LogKey``

### Save and Load

- ``AlgorithmCheckpoint``
- ``AlgorithmKind``
- ``NormalizationStatistics``
- ``PersistenceError``

### Replay Buffer

- ``ReplayBuffer``
- ``Buffer``
- ``ReplayActionValue``
- ``ReplayScalarValue``
