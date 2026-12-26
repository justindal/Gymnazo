# Changelog

Changes in each release, newest first. Gymnazo follows semantic versioning; before 1.0, a minor release can change the public API.

## [v0.19.1](https://github.com/justindal/Gymnazo/compare/v0.19.0...v0.19.1) (2026-12-26)

- fix: keep lunar lander observations inside the observation space ([#124](https://github.com/justindal/Gymnazo/pull/124))

### Behavior changes

- `LunarLander` and `LunarLanderContinuous` hold each observation value at the nearest limit of the observation space, so training can give different results for the same seed when the lander flies outside those limits. rewards and the observation space are unchanged

### Highlights

- lunar lander from `Gymnazo.makeValue` no longer throws "The observation is outside the observation space of LunarLander" when the lander flies off the top of the screen, which could stop an evaluation partway
- checkpoints from 0.19.0 still load

### Known issues

- the 3d views and the mujoco package build for ios but have not been run on an iphone
- training is still slower than it could be, because mlx-swift 0.33.1 leaves mlx's debug checks on in release builds; see the 0.16.1 notes for timings. mlx-swift has fixed this on its main branch but not released it yet

## [v0.19.0](https://github.com/justindal/Gymnazo/compare/v0.18.0...v0.19.0) (2026-12-26)

- feat: add double and dueling dqn ([#114](https://github.com/justindal/Gymnazo/pull/114))
- feat: follow action masks in tabular agents and evaluation ([#115](https://github.com/justindal/Gymnazo/pull/115))
- feat: add falling blocks environment ([#116](https://github.com/justindal/Gymnazo/pull/116))
- feat: add minesweeper environment ([#117](https://github.com/justindal/Gymnazo/pull/117))
- feat: follow action masks in ppo ([#118](https://github.com/justindal/Gymnazo/pull/118))
- fix: train and evaluate ppo on continuous-action environments ([#119](https://github.com/justindal/Gymnazo/pull/119))
- feat: follow action masks in dqn ([#120](https://github.com/justindal/Gymnazo/pull/120))
- feat: add n-step returns to dqn ([#121](https://github.com/justindal/Gymnazo/pull/121))
- feat: add prioritized replay to dqn ([#122](https://github.com/justindal/Gymnazo/pull/122))
- docs: recommend dqn settings from a benchmark ([#123](https://github.com/justindal/Gymnazo/pull/123))

### Behavior changes

- dqn, ppo, q-learning and sarsa only choose actions that the environment's `action_mask` allows, so training on taxi and 2048 gives different results for the same seed. environments that report no mask train as before. turn it off with `usesActionMasks: false` in `DQNConfig`, `PPOConfig` or `TabularConfig`
- `PPO` throws when an environment whose actions are not `Discrete` reports an `action_mask`

### Highlights

- agents follow action masks in training, `evaluate`, `EvalCallback` and `act(observation:actionMask:)`. without a mask, an agent can get stuck repeating a move that does nothing
- your own environments report a mask under `EnvInfoKey.actionMask`, and `actionMask` on a step or reset reads it. 2048 reports one now, like taxi
- `Minesweeper` and `FallingBlocks` are new environments with small boards by default, live views and masks
- dqn has four new settings, all off by default: `nSteps`, `prioritizedReplay` and `doubleQ` in `DQNConfig`, and `dueling` in `DQNPolicyConfig`
- a benchmark of those settings is in the reinforcement learning guide. `nSteps: 3` scored clearly higher on lunarlander and 2048 and lower on minesweeper, and no setting was better everywhere
- `PPO` trains and evaluates on continuous-action environments from `make`
- dqn, sac and td3 no longer mix two episodes in the replay buffer when training stops and resumes
- checkpoints from 0.18.0 still load, and dqn trains the same weights as 0.18.0 for the same seed when the environment has no mask and the new settings are off

### Known issues

- the 3d views and the mujoco package build for ios but have not been run on an iphone
- training is still slower than it could be, because mlx-swift 0.33.1 leaves mlx's debug checks on in release builds; see the 0.16.1 notes for timings. mlx-swift has fixed this on its main branch but not released it yet

## [v0.18.0](https://github.com/justindal/Gymnazo/compare/v0.17.0...v0.18.0) (2026-12-25)

- feat: add typed metric names ([#100](https://github.com/justindal/Gymnazo/pull/100))
- feat: sample spaces with a random number generator ([#101](https://github.com/justindal/Gymnazo/pull/101))
- feat!: train agents with your own features extractor ([#102](https://github.com/justindal/Gymnazo/pull/102))
- fix: scale pixels when training on typed environments ([#103](https://github.com/justindal/Gymnazo/pull/103))
- feat: use typed environments as an env ([#104](https://github.com/justindal/Gymnazo/pull/104))
- feat: evaluate agents on a separate environment ([#105](https://github.com/justindal/Gymnazo/pull/105))
- feat: train on several copies of any environment ([#106](https://github.com/justindal/Gymnazo/pull/106))
- docs: start the environment guide with your own environment ([#107](https://github.com/justindal/Gymnazo/pull/107))
- feat: add example ios app that trains cartpole ([#108](https://github.com/justindal/Gymnazo/pull/108))
- feat: redraw the live views in a poster style ([#109](https://github.com/justindal/Gymnazo/pull/109))
- fix: answer ppo calls between gradient steps ([#110](https://github.com/justindal/Gymnazo/pull/110))
- refactor!: make types that only the algorithms use internal ([#111](https://github.com/justindal/Gymnazo/pull/111))
- perf: draw 3d views only when the snapshot changes ([#112](https://github.com/justindal/Gymnazo/pull/112))

### Breaking

- `FeaturesExtractor` requires `callAsFunction(_:)`. an extractor without it was skipped before, and the policy got the plain observation
- `FeaturesExtractorConfig` has a new case, `custom`, so a `switch` over it without a `default` needs one more case
- types that only gymnazo's own algorithms use are no longer public, such as the policy, critic and distribution classes, `RolloutBuffer`, and the parts that build carracing's track and car. `evaluatePolicy` and the `policy:` initializers of `EvalCallback` and `CheckpointCallback` needed these types, so they are no longer public either. use `evaluate(on:)`, or pass the callback to `learn`
- `MountainCarScene`, `AcrobotScene` and `LunarLanderScene` are removed, because the views no longer draw with SpriteKit. use `MountainCarView`, `AcrobotView` and `LunarLanderView`

### Behavior changes

- image agents that ppo trained with `learn(environments:)` on your own `uint8` environment have to be trained again, because they learned from pixels that weren't scaled. dqn, sac and td3 threw an error there, and no built-in environment is affected
- `MountainCarView` and `AcrobotView` keep the proportions of their drawing instead of stretching to fill the space they are given

### Highlights

- write an environment once and use it everywhere: `ValueEnvAdapter` turns a typed environment into an `Env`, `Gymnazo.registerValue(id:entryPoint:)` registers it for both `make` and `makeValue`, and `renderValue(mode:)` lets it draw itself
- `learn(copies:totalTimesteps:make:)` trains dqn, ppo, sac and td3 on several copies of any `Env`, and `learn(environments:)` also takes environments from `makeValue`
- `evaluate(on:)` on every agent takes a separate environment, typed or not, so evaluation no longer replaces the training environment
- `.custom("name")` as the `featuresExtractor` trains dqn, ppo, sac and td3 with your own network, registered with `FeaturesExtractorRegistry`. saving and loading work by that name
- the live views of 15 environments have a flat poster style. `rgb_array` frames and observations are unchanged
- the 3d views draw only when they get a new snapshot, so training on the same gpu runs faster while they are visible
- `PPO` answers `act` while it updates its networks, so an app that shows the agent playing during training no longer freezes
- metrics have typed names: `metrics[.loss]` finds the loss of every algorithm that reports one, and loggers accept the same names. strings still work
- `space.sample(using:)` draws random actions from a generator such as `SeededGenerator`, so there is no key to split. it also takes a mask or probabilities
- an example ios app in `Examples/CartPoleTrainer` trains ppo on cartpole and shows it playing while it learns
- the custom environment guide follows one environment from its first version to registration, a new guide covers custom networks, and the api reference is grouped by task

### Known issues

- the 3d views and the mujoco package build for ios but have not been run on an iphone
- training is still slower than it could be, because mlx-swift 0.33.1 leaves mlx's debug checks on in release builds; see the 0.16.1 notes for timings. mlx-swift has fixed this on its main branch but not released it yet

## [v0.17.0](https://github.com/justindal/Gymnazo/compare/v0.16.2...v0.17.0) (2026-12-25)

- feat: add optional mujoco package with inverted pendulum ([#86](https://github.com/justindal/Gymnazo/pull/86))
- fix!: broken examples and crashes on invalid input ([#88](https://github.com/justindal/Gymnazo/pull/88))
- feat: add optional 3d views for metrorunner and carracing ([#89](https://github.com/justindal/Gymnazo/pull/89))
- feat: load dqn and td3 agents without an environment ([#90](https://github.com/justindal/Gymnazo/pull/90))
- perf: queue gradient steps and keep replay data in ordinary memory ([#91](https://github.com/justindal/Gymnazo/pull/91))
- fix: train and save the image layers of dqn ([#92](https://github.com/justindal/Gymnazo/pull/92))
- fix!: throw on invalid dqn and ppo settings ([#93](https://github.com/justindal/Gymnazo/pull/93))
- feat: give errors readable messages and throw in the ios simulator ([#94](https://github.com/justindal/Gymnazo/pull/94))
- fix: report evaluation, checkpoint and logger errors ([#95](https://github.com/justindal/Gymnazo/pull/95))
- fix!: check every observation and throw from buffer initializers ([#96](https://github.com/justindal/Gymnazo/pull/96))
- ci: compile every documented example ([#97](https://github.com/justindal/Gymnazo/pull/97))
- docs: use tested settings and list scores ([#98](https://github.com/justindal/Gymnazo/pull/98))

### Breaking

- `act(observation:)` and `act(observations:)` throw on `DQN`, `PPO`, `SAC` and `TD3`, and so do `TabularAgent.init(env:)`, `TabularAgent.stateSpaceInfo(from:)` and `RolloutBuffer.init`, so call sites need `try`
- dqn agents trained on images have to be trained again, because their image layers were never trained or saved. `DQN.load` throws for those checkpoints; other dqn agents are not affected
- `DQNConfig` and `PPOConfig` no longer adjust values that can't work, such as a batch size of 0. creating or loading the agent throws instead
- agents throw when a `Discrete` or `MultiDiscrete` action space doesn't start at 0, because the environment received the wrong actions
- `GymnazoError` has a new case, `unsupportedPlatform`, so a `switch` over it without a `default` needs one more case

### Behavior changes

- `learn` stops and throws when an evaluation in `EvalCallback` fails
- `onTrain` reports a training round when the next one has started, and the last round before `learn` returns
- `CheckpointCallback.savedCount` counts only checkpoints that were saved
- dqn and td3 checkpoints from 0.16.2 and earlier still need an environment to load

### Highlights

- mistakes that used to stop the process throw a `GymnazoError` with a readable message: observations of the wrong size, `Dict` and `Tuple` observations, bad settings, and environments that don't match the agent
- `DQN.load` and `TD3.load` work without an environment, like `SAC.load` and `PPO.load`, and agents whose observation bounds are infinite can be saved
- dqn, sac and td3 take 17% to 21% less time per step than in 0.16.2, and end with the same weights for the same seed
- dqn trains its image layers, so image agents take longer per step: 34% with 84x84x4 frames
- `GymnazoRealityKit`, a separate library, has live 3d views of `MetroRunner` and `CarRacing`
- an optional package in the `MuJoCo` folder adds `InvertedPendulum`. it has to be added as a local folder after running its build script
- in the ios simulator, `make` and the agents throw instead of stopping the process, and the readme explains how to train there with a small change to mlx
- `observationsFlattened()` works for `Dict`, `Tuple` and `OneOf` observations, so blackjack can be trained with dqn
- your own callbacks can stop training with an error through `Callback.error`, and `StandardLogger` reports files it can't write
- flattened and saved `MultiDiscrete` spaces keep their start values, and image agents scale pixels given to `act` as `[Float]`
- the readme's dqn and ppo examples reach 500 out of 500 on cartpole, and the reinforcement learning guide lists scores and training times
- every documented example is compiled in ci, and there is a changelog and a contributing guide

### Known issues

- the 3d views and the mujoco package build for ios but have not been run on an iphone
- training is still slower than it could be, because mlx-swift 0.33.1 leaves mlx's debug checks on in release builds; see the 0.16.1 notes for timings. mlx-swift has fixed this on its main branch but not released it yet

## [v0.16.2](https://github.com/justindal/Gymnazo/compare/v0.16.1...v0.16.2) (2026-12-25)

- fix: correct replay frame stacks, ppo updates and rl configuration bugs ([#85](https://github.com/justindal/Gymnazo/pull/85))
- fix: box2d crash across threads and cheaper training steps ([#87](https://github.com/justindal/Gymnazo/pull/87))

### Upgrading

- retrain dqn and sac agents that used `replayFrameStack` with frames on the last axis or with zero padding, and do not resume them with their saved replay data, which may hold transposed frames
- td3 checkpoints saved with `replayFrameStack` set need to be loaded without a config override, or with `includeBuffer: false`
- image agents trained with `normalizeImages: false` were still trained on pixels divided by 255, so retrain them or set it to `true`

### Behavior changes

- `PPOConfig` no longer caps `batchSize` at `nSteps`, so a larger batch size now takes effect; a rollout holds `nSteps` transitions per environment
- ppo skips the update that exceeds `targetKL` instead of applying it and then stopping
- `WarmupSchedule` ramps to the starting value of its base schedule instead of jumping when warmup ends
- sac and td3 throw when an action space has infinite bounds, instead of producing nan actions

### Highlights

- box2d environments such as `LunarLander` no longer crash when several of them reset on different threads
- dqn, sac and td3 average the values for `onTrain` without the gpu, which makes training with callbacks faster
- car racing skips shapes outside the picture, and discrete actions are checked without the gpu
- replayed frame stacks match what the agent saw: frames stacked on the last axis are no longer transposed, and non-square frames no longer throw
- zero-padded `uint8` frame stacks stay `uint8` in replay, so they are normalized in training like they are when acting
- `normalizeImages: false` now leaves pixels as they are for image networks
- td3 uses `replayFrameStack`, and `TD3.load` accepts the config the agent was created with
- `PPOPolicy.predict` extracts features once, which also fixes `evaluatePolicy` and `EvalCallback` when they are given a policy
- the gsde entropy counts every action dimension when `fullStd` is `false`
- a warmup that lasts the whole run no longer ends in nan

### Known issues

- dqn does not train its image layers, and its checkpoints leave them out. this is fixed on main after this release, and dqn agents trained on images will need to be trained again with the fix
- training is still slower than in 0.16.0 for most algorithms, because mlx-swift 0.33.1 leaves mlx's debug checks on in release builds; see the 0.16.1 notes for timings. mlx-swift has fixed this on its main branch but not released it yet

## [v0.16.1](https://github.com/justindal/Gymnazo/compare/v0.16.0...v0.16.1) (2026-12-23)

- chore: update mlx-swift to 0.33.1 ([#81](https://github.com/justindal/Gymnazo/pull/81))
- fix: resolve mlx audit findings ([#82](https://github.com/justindal/Gymnazo/pull/82))
- fix: serve calls during training, avoid gpu timeouts and speed up training ([#83](https://github.com/justindal/Gymnazo/pull/83))
- fix: evaluate with the training normalization statistics ([#84](https://github.com/justindal/Gymnazo/pull/84))

### Behavior changes

- `Box` rejects `float64`, which cannot run on the gpu; `DtypeObservation` and checkpoints that use it throw
- `RunningMeanStdMLX.count` is now a `Double`
- `TabularAgent` throws when an observation is outside its table
- seeded runs give different results than 0.16.0 for dqn and for sac with gsde, and stochastic `act` and `evaluate` in ppo and sac now follow the seed
- checkpoints from 0.16.0 still load, but ppo and sac checkpoints saved with 0.16.1 do not load in 0.16.0
- `EvalCallback` scores, and the model it saves as best, can change when both environments use `NormalizeObservation` or `NormalizeReward`

### Highlights

- `stop()`, `act` and other calls on an agent work while it trains, even without callbacks, and `stop()` also ends `evaluate`
- agents run on their own queues, so training no longer blocks other tasks in the app
- `EvalCallback` and `TrainingAgent.evaluate(on:)` score the policy with the training environment's normalization statistics
- resuming ppo with a cnn keeps the optimizer state of the image network
- sac with gsde trains its noise scale
- a copied `ReplayBuffer` no longer shares its arrays with the original, and warm-up no longer piles up unevaluated writes
- bernoulli log probabilities stay finite for large logits, and setting `PPOPolicy.logStd` no longer crashes
- dqn, ppo, sac and td3 accept a `MaterializedArray` in `act(observation:)`
- every training step is compiled, including gsde and dictionary observations
- the training loops do less work per step, most of all in ppo

### Known issues

- mlx-swift 0.33.1 leaves mlx's debug checks on in release builds, so most training is slower than in 0.16.0: about 40% for sac, 20% for td3, 5% to 20% for dqn, and 16% for ppo with vectorized environments or a cnn. ppo on a single environment is about 15% faster. mlx-swift has fixed this on its main branch but not released it yet; without the checks, training is as fast as in 0.16.0 or faster

## [v0.16.0](https://github.com/justindal/Gymnazo/compare/v0.15.0...v0.16.0) (2026-12-22)

- fix: read gymnasium reset bounds in classic control envs ([#58](https://github.com/justindal/Gymnazo/pull/58))
- feat: add gymnasium parity wrappers for the env path ([#59](https://github.com/justindal/Gymnazo/pull/59))
- fix: import spritekit swiftui overlay explicitly ([#60](https://github.com/justindal/Gymnazo/pull/60))
- feat: add make render mode and autoreset, space and spec json ([#61](https://github.com/justindal/Gymnazo/pull/61))
- feat: add check env and wrapper attribute lookup ([#62](https://github.com/justindal/Gymnazo/pull/62))
- feat: add vector render, video recording and attribute access ([#63](https://github.com/justindal/Gymnazo/pull/63))
- fix: accept own samples in dict and tuple contains ([#64](https://github.com/justindal/Gymnazo/pull/64))
- feat: add oneof space ([#65](https://github.com/justindal/Gymnazo/pull/65))
- feat: allow dict and tuple node and edge spaces in graph ([#66](https://github.com/justindal/Gymnazo/pull/66))
- feat: add batch space, iterate, concatenate and create empty array ([#67](https://github.com/justindal/Gymnazo/pull/67))
- feat: add rgb_array_list and depth_array render modes ([#68](https://github.com/justindal/Gymnazo/pull/68))
- feat: add AddWhiteNoise and ObstructView wrappers ([#69](https://github.com/justindal/Gymnazo/pull/69))
- feat: add play, PlayPlot and performance benchmark helpers ([#70](https://github.com/justindal/Gymnazo/pull/70))
- fix: correct nine mismatches with gymnasium and stable-baselines3 ([#72](https://github.com/justindal/Gymnazo/pull/72))
- feat: run callbacks and loggers during learn ([#73](https://github.com/justindal/Gymnazo/pull/73))
- feat: save optimizer and normalization state in checkpoints ([#74](https://github.com/justindal/Gymnazo/pull/74))
- feat: add key and door environment ([#75](https://github.com/justindal/Gymnazo/pull/75))
- feat: add brick breaker environment ([#76](https://github.com/justindal/Gymnazo/pull/76))
- feat: add drone environment ([#77](https://github.com/justindal/Gymnazo/pull/77))
- fix: finish pending replay writes when a session ends ([#78](https://github.com/justindal/Gymnazo/pull/78))
- docs: clean up docc and remove unnecessary comments ([#79](https://github.com/justindal/Gymnazo/pull/79))
- fix: match dqn loss, blackjack and car racing references and check checkpoints ([#80](https://github.com/justindal/Gymnazo/pull/80))

### Breaking

- `actionsRescaled(from:)`, `rewardsNormalized(gamma:epsilon:)` and `RescaleAction(env:sourceLow:sourceHigh:)` now throw, so call sites need `try`. `RescaleAction` throws unless `sourceLow < sourceHigh`, `NormalizeReward` throws for `gamma` outside `[0, 1]` or `epsilon <= 0`, and `NormalizeObservation` throws for a non-positive `epsilon` (gymnasium 1.4 validation)
- checkpoints trained on `Discrete` or `MultiDiscrete` observations no longer load, because those observations are now one-hot encoded
- `EvalCallback` and `CheckpointCallback` are no longer generic, so remove the type argument from code that spells out `EvalCallback<P>` or `CheckpointCallback<P>`
- an `ActionWrapper` subclass that declares its own `actionSpace` now needs `override`
- dqn's `targetUpdateInterval` counts environment steps instead of gradient steps, and adam now applies bias correction, so tuned hyperparameters may need another look
- dqn trains with huber loss instead of squared error, so results change even with the same seed
- blackjack hands start with exactly two cards, so sums can start below 12 and q-tables from older versions were not trained on them

### Highlights

- new environments: `KeyDoor`, `BrickBreaker` and `Drone`
- `learn` takes `callbacks:` and `logger:` for dqn, ppo, sac, td3 and `TabularAgent`, so `EvalCallback`, `CheckpointCallback` and `StandardLogger` run during training; `evaluate()` returns an `EvaluationResult`
- checkpoints keep the optimizer state and the statistics of `NormalizeObservation` and `NormalizeReward`; older checkpoints still load with a fresh optimizer, except those trained on discrete observations
- car racing: correct discrete controls, proportional steering, and observations that render off the main thread
- car racing rewards every new tile, whatever the speed
- `load` throws a clear `PersistenceError` when a checkpoint does not fit the environment
- `RescaleAction` reports its source range as `actionSpace`, and integer `Box` spaces sample their high bound
- classic control envs now reset within gymnasium's bounds
- wrappers on any env: stickyactions, delayobservation, maxandskipobservation, timeawareobservation, filterobservation, transformaction, repeataction, discretizeobservation and discretizeaction
- `make` takes `renderMode:` and `autoreset:`; `EnvSpec.autoreset`; `checkEnv` like gymnasium's `check_env`; typed wrapper attribute lookup
- space samples and `EnvSpec` round trip through json; `printRegistry()` prints a grouped registry table
- vector envs: `render()`, `call`, `getAttr`/`setAttr`, tiled `RecordVideo` and `HumanRendering` vector wrappers, and `maxConcurrency` on the typed parallel vector env
- `OneOf` space on the mlx and typed paths; `Graph` accepts `Dict`, `Tuple`, `OneOf` and `Discrete` node and edge spaces
- space utilities: `batchSpace`, `concatenate`, `iterate`, `createEmptyArray`
- `rgb_array_list`, `depth_array` and `depth_array_list` render modes; `RenderCollection` now returns the collected frames when held as `any Env`
- `AddWhiteNoise` and `ObstructView` render wrappers
- `PlaySession`/`PlayView`, `PlayPlot`, and `benchmarkStep`/`benchmarkInit`/`benchmarkRender`
- `Dict` and `Tuple` now contain their own samples when they mix integer and float sub-spaces

## [v0.15.0](https://github.com/justindal/Gymnazo/compare/v0.14.0...v0.15.0) (2026-12-07)

- gymnasium rendering, video, vector wrappers and env options ([#56](https://github.com/justindal/Gymnazo/pull/56))
- docs: add logo to readme ([#57](https://github.com/justindal/Gymnazo/pull/57))
- add mlx vector wrappers for the vectorenv
- add stackable typed vector wrappers
- add rgb_array rendering, video recording, and gymnasium env options
- document rendering, video, and gymnasium ids

## [v0.14.0](https://github.com/justindal/Gymnazo/compare/v0.13.0...v0.14.0) (2026-10-21)

- Refactor environment, enhance algorithms, and update docs ([#53](https://github.com/justindal/Gymnazo/pull/53))
- add flappy bird, snake, 2048, and metro runner arcade environments
- implement native metro runner pickups, coin curves, jump behavior, powers, and recovered motion settings
- add metro runner capture, replay, comparison tools, and fidelity coverage
- add typed vector training for dqn, ppo, sac, and td3
- streamline mlx rollout, replay-buffer, and compiled training paths
- allow learning overrides when loading checkpoints and report training phases
- harden training, replay, callback, and time-limit correctness
- update mlx swift dependencies, documentation, and ci workflows

## [v0.13.0](https://github.com/justindal/Gymnazo/compare/v0.12.0...v0.13.0) (2026-08-02)

- add typed swift value environments, spaces, wrappers, and vector APIs
- add native typed classic control, toy text, and box2d environments
- harden mlx ownership, concurrency isolation, and exclusive training sessions
- fix replay-buffer sizing, persistence, batching, and host-device synchronization
- add deterministic formula and seeded-learning coverage for dqn, ppo, sac, and td3
- add gymnazo profiler

## [v0.12.0](https://github.com/justindal/Gymnazo/compare/v0.11.0...v0.12.0) (2026-04-22)

- fix: normalize images parameter not being used correctly ([#46](https://github.com/justindal/Gymnazo/pull/46))
- fix: correctly validate and use dqn params ([#47](https://github.com/justindal/Gymnazo/pull/47))
- add td3 and ppo algorithms ([#48](https://github.com/justindal/Gymnazo/pull/48))
- Library Correctness Fixes ([#49](https://github.com/justindal/Gymnazo/pull/49))
- Improve error handling ([#50](https://github.com/justindal/Gymnazo/pull/50))
- improve test coverage ([#51](https://github.com/justindal/Gymnazo/pull/51))

## [v0.11.0](https://github.com/justindal/Gymnazo/compare/v0.10.0...v0.11.0) (2026-02-09)

- Add callback and logging utilities ([#42](https://github.com/justindal/Gymnazo/pull/42))
- Implement tabular td algorithms ([#43](https://github.com/justindal/Gymnazo/pull/43))
- Use unified Env/Space protocols ([#44](https://github.com/justindal/Gymnazo/pull/44))
- refactor: update environment and algorithm implementations ([#45](https://github.com/justindal/Gymnazo/pull/45))

## [v0.10.0](https://github.com/justindal/Gymnazo/compare/v0.9.0...v0.10.0) (2026-02-02)

- Refactor Model Protocol ([#40](https://github.com/justindal/Gymnazo/pull/40))
- Implement DQN ([#41](https://github.com/justindal/Gymnazo/pull/41))

## [v0.9.0](https://github.com/justindal/Gymnazo/compare/v0.8.2...v0.9.0) (2026-01-19)

- Fix issues in build process ([#38](https://github.com/justindal/Gymnazo/pull/38))
- Add consistency in protocol use and generics ([#37](https://github.com/justindal/Gymnazo/pull/37))
- Refactor registry and protocols ([#39](https://github.com/justindal/Gymnazo/pull/39))
- Better use of Swift Concurrency

## [v0.8.2](https://github.com/justindal/Gymnazo/compare/v0.8.0...v0.8.2) (2026-01-14)

- update xcschemes
- set correct scheme for workflows

## [v0.8.1](https://github.com/justindal/Gymnazo/compare/v0.8.0...v0.8.1) (2026-01-14)

- set swift-tools-version to 6.0

## [v0.8.0](https://github.com/justindal/Gymnazo/compare/v0.7.0...v0.8.0) (2026-01-13)

- Implement Base Algorithms Protocols and SAC ([#33](https://github.com/justindal/Gymnazo/pull/33))
- Update documentation ([#34](https://github.com/justindal/Gymnazo/pull/34))
- Update Registry ([#35](https://github.com/justindal/Gymnazo/pull/35))
- chore: remove swiftpm folder from git and update .gitignore ([#36](https://github.com/justindal/Gymnazo/pull/36))
- switch to use Mutex for locks
- add FrameSkip wrapper
- fix CarRacing physics and sensor use
- add type-erased Space and Env

## [v0.7.0](https://github.com/justindal/Gymnazo/compare/v0.6.0...v0.7.0) (2026-01-10)

- add CarRacing environment
- add FrameStack, GrayScale, and Resize wrappers
- update documentation
- refactor env

## [v0.6.0](https://github.com/justindal/Gymnazo/compare/v0.5.0...v0.6.0) (2025-12-20)

- update documentation for Spaces and Wrappers
- implement ToyText environments: Taxi, Cliff Walking, Blackjack
- removing versions from environment names
- add support for Swift Tools 5.10+ and Swift 5+

## [v0.5.0](https://github.com/justindal/Gymnazo/compare/v0.4.0...v0.5.0) (2025-12-15)

## [v0.2.0](https://github.com/justindal/Gymnazo/releases/tag/v0.2.0) (2025-12-14)

- add-docc-documentation ([#28](https://github.com/justindal/Gymnazo/pull/28))
- update environments' documentation ([#30](https://github.com/justindal/Gymnazo/pull/30))
- update/registry naming ([#31](https://github.com/justindal/Gymnazo/pull/31))

## [v0.1.0](https://github.com/justindal/Gymnazo/releases/tag/v0.1.0) (2025-12-14)

- add gymnasium core interfaces ([#1](https://github.com/justindal/Gymnazo/pull/1))
- add FrozenLake env ([#2](https://github.com/justindal/Gymnazo/pull/2))
- add core gymnasium wrappers and checks ([#3](https://github.com/justindal/Gymnazo/pull/3))
- add box space and action wrappers ([#4](https://github.com/justindal/Gymnazo/pull/4))
- add tabular qlearning agent ([#5](https://github.com/justindal/Gymnazo/pull/5))
- add random maps, examples, docs ([#8](https://github.com/justindal/Gymnazo/pull/8))
- add CartPole environment ([#10](https://github.com/justindal/Gymnazo/pull/10))
- add Dict, Tuple, and MultiDiscrete spaces ([#11](https://github.com/justindal/Gymnazo/pull/11))
- add TransformObservation and NormalizeObservation wrappers ([#12](https://github.com/justindal/Gymnazo/pull/12))
- add discrete rl agent protocol with sarsa implementation ([#17](https://github.com/justindal/Gymnazo/pull/17))
- implement dqn agent with replay buffer, target network, and protocols ([#18](https://github.com/justindal/Gymnazo/pull/18))
- add spritekit and swiftui rendering support for cartpole env ([#19](https://github.com/justindal/Gymnazo/pull/19))
- implement main MountainCar Envs ([#20](https://github.com/justindal/Gymnazo/pull/20))
- SAC Algorithm Implementation ([#21](https://github.com/justindal/Gymnazo/pull/21))
- ensure float32 and fix warnings using 'let' ([#23](https://github.com/justindal/Gymnazo/pull/23))
- update DeepRLAgent protocol ([#24](https://github.com/justindal/Gymnazo/pull/24))
- implement Acrobot Environment ([#25](https://github.com/justindal/Gymnazo/pull/25))
- refactor/rename to Gymnazo ([#26](https://github.com/justindal/Gymnazo/pull/26))
