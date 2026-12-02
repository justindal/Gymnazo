//
//  VectorWrapperExtensions.swift
//

import MLX

/// Chainable constructors for the wrappers in ``VectorWrappers``.
///
/// ```swift
/// let envs = try await Gymnazo.makeVec("Pendulum", numEnvs: 8)
///     .actionsClipped()
///     .observationsNormalized()
///     .recordingEpisodeStatistics()
/// ```
extension VectorEnv {
    // MARK: Statistics

    /// Records per-slot episode returns, lengths, and times. See ``VectorWrappers/RecordEpisodeStatistics``.
    public func recordingEpisodeStatistics(
        bufferLength: Int = 100,
        statsKey: String = EnvInfoKey.episode
    ) throws -> VectorWrappers.RecordEpisodeStatistics {
        try VectorWrappers.RecordEpisodeStatistics(
            env: self,
            bufferLength: bufferLength,
            statsKey: statsKey
        )
    }

    // MARK: Observations

    /// Transforms the observation batch with `transform`. See ``VectorWrappers/TransformObservation``.
    public func observationsTransformed(
        singleObservationSpace: (any Space)? = nil,
        observationSpace: (any Space)? = nil,
        _ transform: @escaping (MLXArray) throws -> MLXArray
    ) -> VectorWrappers.TransformObservation {
        VectorWrappers.TransformObservation(
            env: self,
            singleObservationSpace: singleObservationSpace,
            observationSpace: observationSpace,
            transform: transform
        )
    }

    /// Transforms each sub-environment's observation with `transform`.
    /// See ``VectorWrappers/TransformObservation``.
    public func eachObservationTransformed(
        singleObservationSpace: (any Space)? = nil,
        _ transform: @escaping (MLXArray) throws -> MLXArray
    ) -> VectorWrappers.TransformObservation {
        VectorWrappers.TransformObservation(
            env: self,
            singleObservationSpace: singleObservationSpace,
            singleTransform: transform
        )
    }

    /// Flattens each observation. See ``VectorWrappers/FlattenObservation``.
    public func observationsFlattened() throws -> VectorWrappers.FlattenObservation {
        try VectorWrappers.FlattenObservation(env: self)
    }

    /// Resizes each image observation to `(height, width)`. See ``VectorWrappers/ResizeObservation``.
    public func resized(to shape: (Int, Int)) throws -> VectorWrappers.ResizeObservation {
        try VectorWrappers.ResizeObservation(env: self, shape: shape)
    }

    /// Converts each RGB observation to grayscale. See ``VectorWrappers/GrayscaleObservation``.
    public func grayscale(keepDim: Bool = false) throws -> VectorWrappers.GrayscaleObservation {
        try VectorWrappers.GrayscaleObservation(env: self, keepDim: keepDim)
    }

    /// Reshapes each observation. See ``VectorWrappers/ReshapeObservation``.
    public func observationsReshaped(to shape: [Int]) throws -> VectorWrappers.ReshapeObservation {
        try VectorWrappers.ReshapeObservation(env: self, shape: shape)
    }

    /// Rescales each observation into `[minObs, maxObs]`. See ``VectorWrappers/RescaleObservation``.
    public func observationsRescaled(
        min minObs: Float,
        max maxObs: Float
    ) throws -> VectorWrappers.RescaleObservation {
        try VectorWrappers.RescaleObservation(env: self, minObs: minObs, maxObs: maxObs)
    }

    /// Casts each observation to `dtype`. See ``VectorWrappers/DtypeObservation``.
    public func observationsCast(to dtype: DType) throws -> VectorWrappers.DtypeObservation {
        try VectorWrappers.DtypeObservation(env: self, dtype: dtype)
    }

    /// Normalizes observations with running statistics. See ``VectorWrappers/NormalizeObservation``.
    public func observationsNormalized(
        epsilon: Float = 1e-8
    ) throws -> VectorWrappers.NormalizeObservation {
        try VectorWrappers.NormalizeObservation(env: self, epsilon: epsilon)
    }

    // MARK: Actions

    /// Transforms the stacked action batch with `transform`. See ``VectorWrappers/TransformAction``.
    public func actionsTransformed(
        singleActionSpace: (any Space)? = nil,
        actionSpace: (any Space)? = nil,
        _ transform: @escaping (MLXArray) throws -> MLXArray
    ) -> VectorWrappers.TransformAction {
        VectorWrappers.TransformAction(
            env: self,
            singleActionSpace: singleActionSpace,
            actionSpace: actionSpace,
            transform: transform
        )
    }

    /// Transforms each sub-environment's action with `transform`.
    /// See ``VectorWrappers/TransformAction``.
    public func eachActionTransformed(
        singleActionSpace: (any Space)? = nil,
        _ transform: @escaping (MLXArray) throws -> MLXArray
    ) -> VectorWrappers.TransformAction {
        VectorWrappers.TransformAction(
            env: self,
            singleActionSpace: singleActionSpace,
            singleTransform: transform
        )
    }

    /// Clips actions to the ``Box`` action space. See ``VectorWrappers/ClipAction``.
    public func actionsClipped() throws -> VectorWrappers.ClipAction {
        try VectorWrappers.ClipAction(env: self)
    }

    /// Rescales actions from `[sourceLow, sourceHigh]` into the ``Box`` action space.
    /// See ``VectorWrappers/RescaleAction``.
    public func actionsRescaled(
        from sourceLow: Float = -1.0,
        to sourceHigh: Float = 1.0
    ) throws -> VectorWrappers.RescaleAction {
        try VectorWrappers.RescaleAction(env: self, sourceLow: sourceLow, sourceHigh: sourceHigh)
    }

    // MARK: Rewards

    /// Transforms the `[numEnvs]` reward batch with `transform`. See ``VectorWrappers/TransformReward``.
    public func rewardsTransformed(
        _ transform: @escaping (MLXArray) throws -> MLXArray
    ) -> VectorWrappers.TransformReward {
        VectorWrappers.TransformReward(env: self, transform: transform)
    }

    /// Transforms each sub-environment's reward with `transform`.
    /// See ``VectorWrappers/TransformReward``.
    public func eachRewardTransformed(
        _ transform: @escaping (Double) throws -> Double
    ) -> VectorWrappers.TransformReward {
        VectorWrappers.TransformReward(env: self, singleTransform: transform)
    }

    /// Clips rewards to `[min, max]`. See ``VectorWrappers/ClipReward``.
    public func rewardsClipped(
        min minReward: Float? = nil,
        max maxReward: Float? = nil
    ) throws -> VectorWrappers.ClipReward {
        try VectorWrappers.ClipReward(env: self, minReward: minReward, maxReward: maxReward)
    }

    /// Normalizes rewards by the running std of the discounted return.
    /// See ``VectorWrappers/NormalizeReward``.
    public func rewardsNormalized(
        gamma: Float = 0.99,
        epsilon: Float = 1e-8
    ) -> VectorWrappers.NormalizeReward {
        VectorWrappers.NormalizeReward(env: self, gamma: gamma, epsilon: epsilon)
    }
}
