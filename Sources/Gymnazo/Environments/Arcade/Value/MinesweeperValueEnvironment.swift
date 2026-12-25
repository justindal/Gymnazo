/// Minesweeper as a typed ``ValueEnvironment``.
public struct MinesweeperValueEnvironment: ValueEnvironment {
    public let valueObservationSpace: BoxValueSpace
    public let valueActionSpace: DiscreteValueSpace

    private var model: MinesweeperModel
    private var isClosed = false

    /// Creates the environment.
    ///
    /// - Parameters:
    ///   - width: The number of columns, from 2 to 30.
    ///   - height: The number of rows, from 2 to 30.
    ///   - mines: The number of mines. At least one cell has to be safe.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` when the board can't be built.
    public init(width: Int = 5, height: Int = 5, mines: Int = 3) throws {
        let model = try MinesweeperModel(width: width, height: height, mineCount: mines)
        self.model = model
        self.valueObservationSpace = try BoxValueSpace(
            low: 0, high: 1, shape: [model.observationCount])
        self.valueActionSpace = try DiscreteValueSpace(n: model.cellCount)
    }

    public mutating func resetValue(
        seed: UInt64?,
        options: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        try ensureOpen()
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration(
                "Minesweeper does not support reset options."
            )
        }
        model.reset(seed: seed)
        return ValueReset(observation: try observation(), info: info)
    }

    public mutating func stepValue(_ action: Int) throws -> ValueStep<TensorValue<Float>> {
        try ensureOpen()
        let result = try model.step(action: action)
        return ValueStep(
            observation: try observation(),
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: info
        )
    }

    public mutating func close() {
        isClosed = true
    }

    private func observation() throws -> TensorValue<Float> {
        try TensorValue(model.observation, shape: [model.observationCount])
    }

    private var info: ValueInfo {
        [
            "safe_cells_left": .discrete(model.safeCellsLeft),
            "won": .bool(model.isWon),
            EnvInfoKey.actionMask: .multiBinary(model.actionMask),
        ]
    }

    private func ensureOpen() throws {
        guard !isClosed else {
            throw GymnazoError.invalidState("Minesweeper is closed.")
        }
    }
}
