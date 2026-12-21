/// Typed Swift-state drone environment.
public struct DroneValueEnvironment: ValueEnvironment {
    public let valueObservationSpace: BoxValueSpace
    public let valueActionSpace: BoxValueSpace

    private var model: DroneModel
    private var isClosed = false

    /// Creates a typed drone environment.
    ///
    /// - Parameters:
    ///   - enableWind: Whether sideways gusts push the drone.
    ///   - windPower: The strongest gust, in meters per second squared.
    ///   - movingTarget: Whether the target circles around its starting area.
    /// - Throws: If the wind power is negative or not finite.
    public init(
        enableWind: Bool = false,
        windPower: Double = 1,
        movingTarget: Bool = false
    ) throws {
        self.model = try DroneModel(
            enableWind: enableWind,
            windPower: windPower,
            movingTarget: movingTarget
        )
        self.valueObservationSpace = try BoxValueSpace(
            low: -1, high: 1, shape: [DroneModel.observationCount])
        self.valueActionSpace = try BoxValueSpace(
            low: -1, high: 1, shape: [DroneModel.actionCount])
    }

    /// Places the drone and its target at seeded positions.
    ///
    /// - Parameters:
    ///   - seed: Optional deterministic reset seed.
    ///   - options: Drone does not support reset options.
    /// - Returns: The initial observation and reset metadata.
    /// - Throws: If the environment is closed or options are supplied.
    public mutating func resetValue(
        seed: UInt64?,
        options: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        try ensureOpen()
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration("Drone does not support reset options.")
        }
        let observation = model.reset(seed: seed)
        return ValueReset(
            observation: try tensor(observation),
            info: ["distance": .double(model.targetDistance)]
        )
    }

    /// Advances the drone with one command per rotor.
    ///
    /// - Parameter action: The left and right rotor commands, clipped to `-1...1`.
    /// - Returns: The next observation and step result.
    /// - Throws: If the environment is closed, not reset, or the action is invalid.
    public mutating func stepValue(
        _ action: TensorValue<Float>
    ) throws -> ValueStep<TensorValue<Float>> {
        try ensureOpen()
        let result = try model.step(action: action.elements)
        return ValueStep(
            observation: try tensor(result.observation),
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: ["distance": .double(result.distance)]
        )
    }

    public mutating func close() {
        isClosed = true
    }

    private func tensor(_ values: [Float]) throws -> TensorValue<Float> {
        try TensorValue(values, shape: [DroneModel.observationCount])
    }

    private func ensureOpen() throws {
        guard !isClosed else {
            throw GymnazoError.invalidState("Drone is closed.")
        }
    }
}
