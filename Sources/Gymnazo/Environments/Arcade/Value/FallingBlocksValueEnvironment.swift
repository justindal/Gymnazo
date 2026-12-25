/// The falling-block puzzle as a typed ``ValueEnvironment``.
public struct FallingBlocksValueEnvironment: ValueEnvironment {
    public let valueObservationSpace: BoxValueSpace
    public let valueActionSpace: DiscreteValueSpace

    private var model: FallingBlocksModel
    private var isClosed = false

    /// Creates the environment.
    ///
    /// - Parameters:
    ///   - width: The number of columns, 4 to 20.
    ///   - height: The number of rows, 4 to 40.
    ///   - observesBoard: Whether the observation holds every cell of the board instead of the
    ///     height and holes of each column.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` for an unsupported board size.
    public init(width: Int = 6, height: Int = 12, observesBoard: Bool = false) throws {
        let model = try FallingBlocksModel(
            width: width, height: height, observesBoard: observesBoard)
        self.model = model
        self.valueObservationSpace = try BoxValueSpace(
            low: 0, high: 1, shape: [model.observationCount])
        self.valueActionSpace = try DiscreteValueSpace(n: model.actionCount)
    }

    public mutating func resetValue(
        seed: UInt64?,
        options: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        try ensureOpen()
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration(
                "FallingBlocks does not support reset options."
            )
        }
        let observation = model.reset(seed: seed)
        return ValueReset(observation: try tensor(observation), info: info)
    }

    public mutating func stepValue(_ action: Int) throws -> ValueStep<TensorValue<Float>> {
        try ensureOpen()
        let result = try model.step(action: action)
        return ValueStep(
            observation: try tensor(result.observation),
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: info
        )
    }

    public mutating func close() {
        isClosed = true
    }

    private var info: ValueInfo {
        [
            "score": .discrete(model.score),
            "lines": .discrete(model.lines),
            "game_over": .bool(model.isGameOver),
            EnvInfoKey.actionMask: .multiBinary(model.actionMask),
        ]
    }

    private func tensor(_ values: [Float]) throws -> TensorValue<Float> {
        try TensorValue(values, shape: [model.observationCount])
    }

    private func ensureOpen() throws {
        guard !isClosed else {
            throw GymnazoError.invalidState("FallingBlocks is closed.")
        }
    }
}
