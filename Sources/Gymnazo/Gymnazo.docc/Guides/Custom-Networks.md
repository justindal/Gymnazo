# Custom Networks

Train DQN, PPO, SAC and TD3 with a network you write yourself.

## Overview

A deep RL agent has two parts. The features extractor turns an observation into a vector of features, and the layers after it turn the features into actions and values. `netArch` and `activation` set the second part. This guide replaces the first.

By default, agents pass a vector through unchanged and read an image with ``NatureCNN``. Write your own extractor when you know more about the observation, for example that part of it is a map.

## A full example

Snake's observation has 148 numbers: a board of 12 by 12 cells, and four numbers for the heading. This network reads the board with convolutions, which look at neighboring cells together, and adds the heading at the end:

```swift
import Foundation
import Gymnazo
import MLX
import MLXNN

final class SnakeNetwork: Module, FeaturesExtractor {
    let featuresDim = 128
    let conv1 = Conv2d(inputChannels: 1, outputChannels: 16, kernelSize: 3, padding: 1)
    let conv2 = Conv2d(inputChannels: 16, outputChannels: 32, kernelSize: 3, padding: 1)
    let output = Linear(32 * 12 * 12 + 4, 128)

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let board = x[0..., ..<144].reshaped([-1, 12, 12, 1])
        let heading = x[0..., 144...]
        let cells = relu(conv2(relu(conv1(board)))).flattened(start: 1)
        return relu(output(concatenated([cells, heading], axis: 1)))
    }
}

FeaturesExtractorRegistry.register("snake") { _ in SnakeNetwork() }

let model = try PPO(
    env: try await Gymnazo.make("Snake"),
    policyConfig: PPOPolicyConfig(featuresExtractor: .custom("snake"))
)
try await model.learn(totalTimesteps: 100_000, callbacks: nil)

let url = URL.documentsDirectory.appending(path: "snake-agent")
try await model.save(to: url)
let loaded = try await PPO.load(from: url)
```

The other algorithms take the same setting: ``DQNPolicyConfig``, ``TD3PolicyConfig``, and ``SACActorConfig`` for SAC. SAC's critic uses the actor's setting unless ``SACCriticConfig`` has its own.

## Write the network

A ``FeaturesExtractor`` is an MLX `Module` with two requirements:

- `featuresDim` is the number of features it returns.
- `callAsFunction(_:)` takes a batch of observations with shape `[batch] + observationSpace.shape`, and returns features with shape `[batch, featuresDim]`. There is always a batch dimension, even for one observation.

Observations arrive in the data type of the observation space, with two things to know:

- `uint8` images arrive as `float32` from 0 to 1, unless you turn `normalizeImages` off. Images have the channels last: `[batch, height, width, channels]`.
- `Discrete` and `MultiDiscrete` observations arrive as integers with shape `[batch, 1]` and `[batch, count]`. An MLX `Embedding` can take them as they are.

Creating the agent throws ``GymnazoError/invalidConfiguration(_:)`` when the network can't process such a batch or returns another shape.

`MLXNN` has a type named `Step`, like Gymnazo. If you write an environment in the same file as your network, add `import struct Gymnazo.Step` to the file.

## Register it by name

The closure you register gets the observation space, so one network can fit several environments:

<!-- example
import MLXNN
final class VectorNetwork: Module, FeaturesExtractor {
    let featuresDim = 64
    let output: Linear
    init(inputs: Int) { output = Linear(inputs, 64) }
    func callAsFunction(_ x: MLXArray) -> MLXArray { relu(output(x)) }
}
-->
```swift
FeaturesExtractorRegistry.register("vector") { space in
    VectorNetwork(inputs: space.shape?.reduce(1, *) ?? 1)
}
```

An agent calls the closure several times, because its actor, critic and target networks each need their own copy. Return a new network every time.

A checkpoint contains the name and the weights, but not your code. Register the network before you load the agent, for example when your app starts. Loading throws when the name isn't registered, or when the network's layers have changed since the agent was saved. To change a network and keep old agents working, register the new version under a new name.

## Layers that don't train

MLX finds the layers of a network by looking at its properties, and some are easy to get wrong:

- **Names that start with an underscore.** MLX doesn't train or save a property such as `let _conv`. Gymnazo throws when it finds such a layer, but can't tell for a plain `MLXArray`, because some layers use this on purpose for constants.
- **Dropout.** Gymnazo compiles the training step, so a dropout layer would drop the same features every time. Creating the agent throws. Other layers that draw random numbers have the same problem.
- **Layers in a type of your own.** MLX looks inside modules, arrays and dictionaries. It doesn't see layers in a struct.

To keep pretrained layers as they are, call `freeze()` on them in your initializer.

## Starting weights

Your network keeps the weights it sets when it is created, and they are the same for the same `seed`. ``PPO`` is the exception: like Stable-Baselines3, it gives every `Linear` and `Conv2d` layer new orthogonal weights. Pass `orthoInit: false` to ``PPOPolicyConfig`` to keep yours, for example when they are pretrained.

## Topics

### Networks

- ``FeaturesExtractor``
- ``FeaturesExtractorRegistry``
- ``FeaturesExtractorConfig``
- ``FlattenExtractor``
- ``NatureCNN``
