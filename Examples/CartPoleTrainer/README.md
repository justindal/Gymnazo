# CartPoleTrainer

A small iOS app that trains a PPO agent on CartPole and shows it playing while it learns.

1. Open `CartPoleTrainer.xcodeproj`. It uses the copy of Gymnazo that it's in, so clone the repository with its submodules, as [CONTRIBUTING.md](../../CONTRIBUTING.md) explains.
2. Choose your iPhone or iPad, and your team under Signing & Capabilities.
3. Press Run. The first build also compiles MLX, which takes a few minutes. When Xcode asks, trust the build plugin of mlx-swift.

The scheme runs a Release build, because Debug builds train about six times slower.

MLX doesn't run in the iOS Simulator, so there the app shows an error when you start training. To train in the Simulator, follow [Training in the iOS Simulator](../../README.md#training-in-the-ios-simulator). The app already does step 5, and for step 4 you only need to tick `MLX_METAL_GPU_ARCH` in the scheme.

`Trainer.swift` has everything that uses Gymnazo:

- PPO trains on eight typed CartPoles at once.
- `LearnCallbacks` reports the scores for the chart.
- A second CartPole draws the agent's moves as images. `act` can be called while `learn` runs, so the agent plays better and better while you watch.
