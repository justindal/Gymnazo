/// Typed Swift-state Brick Breaker environment.
public struct BrickBreakerValueEnvironment: ValueEnvironment {
    public let valueObservationSpace: BoxValueSpace
    public let valueActionSpace: DiscreteValueSpace

    private var model = BrickBreakerModel()
    private var isClosed = false

    /// Creates the standard typed Brick Breaker environment.
    public init() throws {
        let count = BrickBreakerModel.observationCount
        self.valueObservationSpace = try BoxValueSpace(
            low: try TensorValue(BrickBreakerModel.observationLow, shape: [count]),
            high: try TensorValue([Float](repeating: 1, count: count), shape: [count])
        )
        self.valueActionSpace = try DiscreteValueSpace(n: BrickBreakerModel.actionCount)
    }

    /// Restores the bricks and serves the ball.
    ///
    /// - Parameters:
    ///   - seed: Optional deterministic seed for the serve.
    ///   - options: BrickBreaker does not support reset options.
    /// - Returns: The initial observation and reset metadata.
    /// - Throws: If the environment is closed or options are supplied.
    public mutating func resetValue(
        seed: UInt64?,
        options: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        try ensureOpen()
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration("BrickBreaker does not support reset options.")
        }
        return ValueReset(
            observation: try tensor(model.reset(seed: seed)),
            info: ["score": .discrete(0), "won": .bool(false)]
        )
    }

    /// Moves the paddle and advances the ball.
    ///
    /// - Parameter action: `0` for left, `1` to stay, `2` for right.
    /// - Returns: The next observation and step result.
    /// - Throws: If the environment is closed, not reset, or the action is invalid.
    public mutating func stepValue(_ action: Int) throws -> ValueStep<TensorValue<Float>> {
        try ensureOpen()
        let result = try model.step(action: action)
        return ValueStep(
            observation: try tensor(result.observation),
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: [
                "score": .discrete(result.score),
                "won": .bool(result.won),
            ]
        )
    }

    public mutating func close() {
        isClosed = true
    }

    private func tensor(_ values: [Float]) throws -> TensorValue<Float> {
        try TensorValue(values, shape: [BrickBreakerModel.observationCount])
    }

    private func ensureOpen() throws {
        guard !isClosed else {
            throw GymnazoError.invalidState("BrickBreaker is closed.")
        }
    }
}
