extension ValueVectorEnvironment {
    /// Applies batch observation, action, and reward transforms.
    ///
    /// - Parameters:
    ///   - observationSpace: Optional transformed observation space.
    ///   - actionSpace: Optional transformed action space.
    ///   - transformObservations: Batch observation transform.
    ///   - transformActions: Batch action transform applied before stepping.
    ///   - transformRewards: Batch reward transform.
    /// - Returns: A transforming vector wrapper.
    public nonisolated func transformed(
        observationSpace: AnyValueSpace? = nil,
        actionSpace: AnyValueSpace? = nil,
        transformObservations: @escaping @Sendable ([SpaceValue]) throws -> [SpaceValue] = { $0 },
        transformActions: @escaping @Sendable ([SpaceValue]) throws -> [SpaceValue] = { $0 },
        transformRewards: @escaping @Sendable ([Double]) throws -> [Double] = { $0 }
    ) -> TransformAnyValueVectorEnvironment {
        TransformAnyValueVectorEnvironment(
            self,
            observationSpace: observationSpace,
            actionSpace: actionSpace,
            transformObservations: transformObservations,
            transformActions: transformActions,
            transformRewards: transformRewards
        )
    }

    /// Records per-slot episode returns, lengths, and durations.
    ///
    /// - Parameters:
    ///   - bufferLength: Maximum number of completed episodes retained.
    ///   - statsKey: Info key used for the statistics dictionary.
    /// - Returns: An episode-statistics vector wrapper.
    /// - Throws: If bufferLength is not positive.
    public nonisolated func recordingStatistics(
        bufferLength: Int = 100,
        statsKey: String = EnvInfoKey.episode
    ) throws -> RecordEpisodeStatisticsValueVectorEnvironment {
        try RecordEpisodeStatisticsValueVectorEnvironment(
            self,
            bufferLength: bufferLength,
            statsKey: statsKey
        )
    }

    /// Normalizes box observations with running statistics.
    ///
    /// - Parameters:
    ///   - epsilon: Stability term added to the variance.
    ///   - updateRunningMean: Whether observations update the running statistics.
    /// - Returns: An observation-normalizing vector wrapper.
    /// - Throws: If the observation space is not a box or epsilon is negative.
    public nonisolated func observationsNormalized(
        epsilon: Double = 1e-8,
        updateRunningMean: Bool = true
    ) throws -> NormalizeObservationValueVectorEnvironment {
        try NormalizeObservationValueVectorEnvironment(
            self,
            epsilon: epsilon,
            updateRunningMean: updateRunningMean
        )
    }

    /// Scales rewards by the running deviation of a discounted return.
    ///
    /// - Parameters:
    ///   - gamma: Discount factor for the running return.
    ///   - epsilon: Stability term added to the variance.
    ///   - updateRunningMean: Whether returns update the running statistics.
    /// - Returns: A reward-normalizing vector wrapper.
    /// - Throws: If gamma or epsilon is invalid.
    public nonisolated func rewardsNormalized(
        gamma: Double = 0.99,
        epsilon: Double = 1e-8,
        updateRunningMean: Bool = true
    ) throws -> NormalizeRewardValueVectorEnvironment {
        try NormalizeRewardValueVectorEnvironment(
            self,
            gamma: gamma,
            epsilon: epsilon,
            updateRunningMean: updateRunningMean
        )
    }

    /// Clips box actions to the base action bounds.
    ///
    /// - Returns: An action-clipping vector wrapper.
    /// - Throws: If the action space is not a box.
    public nonisolated func actionsClipped() throws -> ClipActionValueVectorEnvironment {
        try ClipActionValueVectorEnvironment(self)
    }

    /// Rescales box actions from `[min, max]` to the base action bounds.
    ///
    /// - Parameters:
    ///   - minimum: Lower bound of the wrapper's actions.
    ///   - maximum: Upper bound of the wrapper's actions.
    /// - Returns: An action-rescaling vector wrapper.
    /// - Throws: If the action space is not a finite box or the bounds are invalid.
    public nonisolated func actionsRescaled(
        min minimum: Float,
        max maximum: Float
    ) throws -> RescaleActionValueVectorEnvironment {
        try RescaleActionValueVectorEnvironment(self, min: minimum, max: maximum)
    }

    /// Clips rewards to optional lower and upper bounds.
    ///
    /// - Parameters:
    ///   - minimum: Optional lower reward bound.
    ///   - maximum: Optional upper reward bound.
    /// - Returns: A reward-clipping vector wrapper.
    /// - Throws: If both bounds are supplied and minimum exceeds maximum.
    public nonisolated func rewardsClipped(
        min minimum: Double? = nil,
        max maximum: Double? = nil
    ) throws -> ClipRewardValueVectorEnvironment {
        try ClipRewardValueVectorEnvironment(self, min: minimum, max: maximum)
    }

    /// Flattens observations into a one-dimensional float box.
    ///
    /// - Returns: An observation-flattening vector wrapper.
    /// - Throws: If the observation space has no fixed flat dimension.
    public nonisolated func observationsFlattened() throws
        -> FlattenObservationValueVectorEnvironment
    {
        try FlattenObservationValueVectorEnvironment(self)
    }

    /// Reshapes box observations.
    ///
    /// - Parameter shape: Target observation shape.
    /// - Returns: An observation-reshaping vector wrapper.
    /// - Throws: If the space is not a box or the shape changes the element count.
    public nonisolated func observationsReshaped(
        to shape: [Int]
    ) throws -> ReshapeObservationValueVectorEnvironment {
        try ReshapeObservationValueVectorEnvironment(self, shape: shape)
    }

    /// Rescales finite box observations to `[min, max]`.
    ///
    /// - Parameters:
    ///   - minimum: Lower bound of rescaled observations.
    ///   - maximum: Upper bound of rescaled observations.
    /// - Returns: An observation-rescaling vector wrapper.
    /// - Throws: If the space is not a finite box or the bounds are invalid.
    public nonisolated func observationsRescaled(
        min minimum: Float,
        max maximum: Float
    ) throws -> RescaleObservationValueVectorEnvironment {
        try RescaleObservationValueVectorEnvironment(self, min: minimum, max: maximum)
    }

    /// Converts each observation to a new representation and space.
    ///
    /// - Parameters:
    ///   - observationSpace: Space of the converted observations.
    ///   - transform: Converts one observation.
    /// - Returns: A dtype-conversion vector wrapper.
    public nonisolated func observationsCasted(
        to observationSpace: AnyValueSpace,
        _ transform: @escaping @Sendable (SpaceValue) throws -> SpaceValue
    ) -> DtypeObservationValueVectorEnvironment {
        DtypeObservationValueVectorEnvironment(
            self,
            observationSpace: observationSpace,
            transform: transform
        )
    }

    /// Keeps only the selected keys in dictionary observations.
    ///
    /// - Parameter keys: Dictionary keys to retain.
    /// - Returns: An observation-filtering vector wrapper.
    /// - Throws: If the space is not a dictionary or keys are invalid.
    public nonisolated func filteringObservation(
        keys: [String]
    ) throws -> FilterObservationValueVectorEnvironment {
        try FilterObservationValueVectorEnvironment(self, keys: keys)
    }

    /// Keeps only the selected indices in tuple observations.
    ///
    /// - Parameter indices: Tuple indices to retain.
    /// - Returns: An observation-filtering vector wrapper.
    /// - Throws: If the space is not a tuple or indices are invalid.
    public nonisolated func filteringObservation(
        indices: [Int]
    ) throws -> FilterObservationValueVectorEnvironment {
        try FilterObservationValueVectorEnvironment(self, indices: indices)
    }
}
