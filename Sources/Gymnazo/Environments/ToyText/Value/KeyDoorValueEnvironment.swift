/// Typed Swift-state Key and Door environment.
public struct KeyDoorValueEnvironment: ValueEnvironment {
    public let valueObservationSpace: DiscreteValueSpace
    public let valueActionSpace: DiscreteValueSpace

    private var model: KeyDoorModel
    private var isClosed = false

    /// Creates a typed Key and Door room.
    ///
    /// - Parameters:
    ///   - size: Cells along each side of the room, 6 or 8.
    ///   - keyReward: Extra reward for picking up the key.
    /// - Throws: If the size is unsupported or the reward is not finite.
    public init(size: Int = 8, keyReward: Double = 0) throws {
        let model = try KeyDoorModel(size: size, keyReward: keyReward)
        self.model = model
        self.valueObservationSpace = try DiscreteValueSpace(n: model.stateCount)
        self.valueActionSpace = try DiscreteValueSpace(n: KeyDoorModel.actionCount)
    }

    /// Returns the agent to the start and puts the key back.
    ///
    /// - Parameters:
    ///   - seed: Accepted for API consistency; the room has no randomness.
    ///   - options: KeyDoor does not support reset options.
    /// - Returns: The start state and reset metadata.
    /// - Throws: If the environment is closed or options are supplied.
    public mutating func resetValue(
        seed: UInt64?,
        options: ValueResetOptions?
    ) throws -> ValueReset<Int> {
        try ensureOpen()
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration("KeyDoor does not support reset options.")
        }
        return ValueReset(observation: model.reset(), info: ["has_key": .bool(false)])
    }

    /// Moves the agent one cell.
    ///
    /// - Parameter action: Direction index from zero through three.
    /// - Returns: The next state and step result.
    /// - Throws: If the environment is closed, not reset, or the action is invalid.
    public mutating func stepValue(_ action: Int) throws -> ValueStep<Int> {
        try ensureOpen()
        let result = try model.step(action: action)
        return ValueStep(
            observation: result.observation,
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: ["has_key": .bool(result.hasKey)]
        )
    }

    public mutating func close() {
        isClosed = true
    }

    private func ensureOpen() throws {
        guard !isClosed else {
            throw GymnazoError.invalidState("KeyDoor is closed.")
        }
    }
}
