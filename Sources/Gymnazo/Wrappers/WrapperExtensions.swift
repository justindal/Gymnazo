//
//  WrapperExtensions.swift
//

import MLX

/// Chainable wrapper methods for environments.
///
/// These extensions allow method chaining for a cleaner wrapper syntax:
///
/// ```swift
/// let env = CartPole()
///     .orderEnforced()
///     .recordingStatistics()
///     .timeLimited(500)
/// ```
///
/// Instead of the nested constructor style:
///
/// ```swift
/// let env = TimeLimit(env: RecordEpisodeStatistics(env: OrderEnforcing(env: CartPole())))
/// ```

extension Env {
    public func collectingRenders(popFrames: Bool = true, resetClean: Bool = true) -> RenderCollection {
        RenderCollection(env: self, popFrames: popFrames, resetClean: resetClean)
    }

    /// Wraps the environment with order enforcement.
    ///
    /// Ensures `reset()` is called before `step()` or `render()`.
    ///
    /// - Parameter disableRenderOrderEnforcing: If `true`, allows `render()` before `reset()`.
    /// - Returns: The wrapped environment.
    public func orderEnforced(
        disableRenderOrderEnforcing: Bool = false
    ) -> OrderEnforcing {
        OrderEnforcing(env: self, disableRenderOrderEnforcing: disableRenderOrderEnforcing)
    }

    /// Wraps the environment with passive environment checking.
    ///
    /// Runs validation on the first `reset()`/`step()`/`render()` call.
    ///
    /// - Returns: The wrapped environment.
    public func passiveChecked() -> PassiveEnvChecker {
        PassiveEnvChecker(env: self)
    }

    /// Wraps the environment with episode statistics recording.
    ///
    /// Tracks cumulative rewards, episode lengths, and elapsed time.
    /// Attaches an "episode" entry to the `info` dictionary on termination.
    ///
    /// - Parameters:
    ///   - bufferLength: Maximum number of episodes to keep in the statistics buffer.
    ///   - statsKey: The key used in the info dictionary for episode stats.
    /// - Returns: The wrapped environment.
    public func recordingStatistics(
        bufferLength: Int = 100,
        statsKey: String = EnvInfoKey.episode
    ) throws -> RecordEpisodeStatistics {
        try RecordEpisodeStatistics(env: self, bufferLength: bufferLength, statsKey: statsKey)
    }

    /// Wraps the environment with a time limit.
    ///
    /// Enforces a maximum number of steps per episode by emitting
    /// the truncation signal once the configured limit is reached.
    ///
    /// - Parameter maxSteps: Maximum steps before truncation.
    /// - Returns: The wrapped environment.
    public func timeLimited(_ maxSteps: Int) throws -> TimeLimit {
        try TimeLimit(env: self, maxEpisodeSteps: maxSteps)
    }

    public func rewardsTransformed(
        _ transform: @escaping (Double) -> Double
    ) -> TransformReward {
        TransformReward(env: self, transform: transform)
    }

    public func rewardsNormalized(
        gamma: Double = 0.99,
        epsilon: Double = 1e-8
    ) -> NormalizeReward {
        NormalizeReward(env: self, gamma: gamma, epsilon: epsilon)
    }

    public func autoReset(
        mode: AutoresetMode = .nextStep
    ) -> AutoReset {
        AutoReset(env: self, mode: mode)
    }

    public func observationsFlattened() throws -> FlattenObservation {
        try FlattenObservation(env: self)
    }

    /// Wraps the environment with observation normalization.
    ///
    /// Normalizes observations to approximately mean 0 and variance 1
    /// using a running mean and variance estimator.
    ///
    /// - Returns: The wrapped environment.
    public func observationsNormalized() throws -> NormalizeObservation {
        try NormalizeObservation(env: self)
    }

    /// Wraps the environment with a custom observation transform.
    ///
    /// - Parameters:
    ///   - observationSpace: Optional new observation space. Defaults to the original.
    ///   - transform: A closure that transforms each observation.
    /// - Returns: The wrapped environment.
    public func observationsTransformed(
        observationSpace: (any Space)? = nil,
        _ transform: @escaping (MLXArray) -> MLXArray
    ) -> TransformObservation {
        TransformObservation(env: self, transform: transform, observationSpace: observationSpace)
    }

    /// Converts RGB observations to grayscale.
    ///
    /// - Parameter keepDim: If true, keeps channel dimension as [H, W, 1]. Default is [H, W].
    /// - Returns: The wrapped environment.
    public func grayscale(keepDim: Bool = false) throws -> GrayscaleObservation {
        try GrayscaleObservation(env: self, keepDim: keepDim)
    }

    /// Resizes observations to the target dimensions.
    ///
    /// - Parameter shape: Target (height, width) for the resized observations.
    /// - Returns: The wrapped environment.
    public func resized(to shape: (Int, Int)) throws -> ResizeObservation {
        try ResizeObservation(env: self, shape: shape)
    }

    public func frameSkipped(_ skip: Int = 2) throws -> FrameSkip {
        try FrameSkip(env: self, skip: skip)
    }

    /// Stacks the last N observations for temporal information.
    ///
    /// - Parameters:
    ///   - stackSize: Number of frames to stack (typically 4).
    ///   - paddingType: How to pad initial frames: `.reset` or `.zero`.
    ///   - stackAxis: Axis along which to stack. Use `-1` for channel-last (HWC) layout.
    /// - Returns: The wrapped environment.
    public func frameStacked(
        _ stackSize: Int,
        paddingType: FrameStackPadding = .reset,
        stackAxis: Int = 0
    ) throws -> FrameStackObservation {
        try FrameStackObservation(
            env: self, stackSize: stackSize, paddingType: paddingType, stackAxis: stackAxis
        )
    }

    /// Applies state-aware reward shaping.
    ///
    /// Unlike ``rewardsTransformed(_:)`` which only transforms based on the reward value,
    /// this method provides access to the observation and termination status.
    ///
    /// - Parameter shaper: A closure receiving (reward, observation, terminated)
    ///                     and returning the shaped reward.
    /// - Returns: The wrapped environment.
    public func rewardsShaped(
        _ shaper: @escaping (Double, MLXArray, Bool) -> Double
    ) -> ShapeReward {
        ShapeReward(env: self, shaper: shaper)
    }

    /// Wraps the environment with action clipping.
    ///
    /// Clips actions to the Box action space bounds before passing to the environment.
    ///
    /// - Returns: The wrapped environment.
    public func actionsClipped() -> ClipAction {
        ClipAction(env: self)
    }

    /// Wraps the environment with action rescaling.
    ///
    /// Rescales actions from a source range into the Box action space bounds.
    ///
    /// - Parameters:
    ///   - sourceRange: The source range. Default is `(-1.0, 1.0)`.
    /// - Returns: The wrapped environment.
    public func actionsRescaled(
        from sourceRange: (low: Float, high: Float) = (-1.0, 1.0)
    ) -> RescaleAction {
        RescaleAction(env: self, sourceLow: sourceRange.low, sourceHigh: sourceRange.high)
    }
}

extension Env {

    /// Applies multiple wrappers in sequence using a closure.
    ///
    /// This is useful when you need conditional wrapping or complex logic:
    ///
    /// ```swift
    /// let env = CartPole().wrapped { env in
    ///     var wrapped = env.orderEnforced()
    ///     if enableStats {
    ///         return wrapped.recordingStatistics()
    ///     }
    ///     return wrapped
    /// }
    /// ```
    ///
    /// - Parameter transform: A closure that takes this environment and returns a wrapped version.
    /// - Returns: The result of the transform closure.
    public func wrapped<Wrapped: Env>(_ transform: (Self) -> Wrapped) -> Wrapped {
        transform(self)
    }
}

extension Env {

    /// Applies the standard validation wrappers.
    ///
    /// This applies (in order):
    /// 1. `PassiveEnvChecker` - validates environment conformance
    /// 2. `OrderEnforcing` - ensures reset() before step()
    ///
    /// - Returns: The wrapped environment.
    public func validated() -> OrderEnforcing {
        self.passiveChecked().orderEnforced()
    }

    /// Applies the standard validation wrappers with a time limit.
    ///
    /// This applies (in order):
    /// 1. `PassiveEnvChecker` - validates environment conformance
    /// 2. `OrderEnforcing` - ensures reset() before step()
    /// 3. `TimeLimit` - enforces max episode steps
    ///
    /// - Parameter maxSteps: Maximum steps per episode.
    /// - Returns: The wrapped environment.
    public func validated(
        maxSteps: Int
    ) throws -> TimeLimit {
        try self.passiveChecked()
            .orderEnforced()
            .timeLimited(maxSteps)
    }
}
