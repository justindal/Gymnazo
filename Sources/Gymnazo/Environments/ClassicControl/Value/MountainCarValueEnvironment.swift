import Foundation

/// Typed Swift-state MountainCar environment.
public struct MountainCarValueEnvironment: ValueEnvironment {
    /// The leftmost position.
    public let minPosition: Float = -1.2
    /// The rightmost position.
    public let maxPosition: Float = 0.6
    /// The largest speed.
    public let maxSpeed: Float = 0.07
    /// The position the car must reach.
    public let goalPosition: Float = 0.5
    /// The velocity the car must have at the goal.
    public let goalVelocity: Float
    /// The force of an accelerate action.
    public let force: Float = 0.001
    /// The gravitational acceleration.
    public let gravity: Float = 0.0025

    public let valueObservationSpace: BoxValueSpace
    public let valueActionSpace: DiscreteValueSpace

    /// The current physical state, or `nil` before the first reset.
    public private(set) var state: [Float]?

    private var generator: SeededGenerator?
    private var needsReset = true
    private var isClosed = false

    /// Creates a MountainCar environment with the requested goal velocity.
    ///
    /// - Parameter goalVelocity: Minimum velocity required at the goal.
    /// - Throws: If the configuration is invalid.
    public init(goalVelocity: Float = 0) throws {
        self.goalVelocity = goalVelocity
        self.valueActionSpace = try DiscreteValueSpace(n: 3)
        self.valueObservationSpace = try BoxValueSpace(
            low: try TensorValue([minPosition, -maxSpeed], shape: [2]),
            high: try TensorValue([maxPosition, maxSpeed], shape: [2])
        )
    }

    /// Resets the car to a seeded position in the starting interval.
    ///
    /// - Parameters:
    ///   - seed: Optional deterministic reset seed.
    ///   - options: Optional `low` and `high` initial-state bounds.
    /// - Returns: The initial observation and reset metadata.
    /// - Throws: If the environment is closed or options are invalid.
    public mutating func resetValue(
        seed: UInt64?,
        options: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        try ensureOpen()
        let bounds = try ResetOptionParser.bounds(
            options, low: -0.6, high: -0.4, environment: "MountainCar")
        if let seed {
            generator = SeededGenerator(seed: seed)
        } else if generator == nil {
            generator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        }
        guard var generator else {
            throw GymnazoError.invalidState("MountainCar random state is unavailable.")
        }
        state = [generator.uniform(in: bounds), 0]
        self.generator = generator
        needsReset = false
        return ValueReset(observation: try observation())
    }

    /// Advances MountainCar with one of its three discrete forces.
    ///
    /// - Parameter action: Discrete force index from zero through two.
    /// - Returns: The next observation and step result.
    /// - Throws: If the environment is closed, not reset, or action is invalid.
    public mutating func stepValue(_ action: Int) throws -> ValueStep<TensorValue<Float>> {
        try ensureOpen()
        guard !needsReset, let state else {
            throw GymnazoError.stepBeforeReset
        }
        guard valueActionSpace.containsValue(action) else {
            throw GymnazoError.invalidAction("MountainCar actions must be 0, 1, or 2.")
        }

        var position = state[0]
        var velocity = state[1]
        velocity += Float(action - 1) * force - cos(3 * position) * gravity
        velocity = min(max(velocity, -maxSpeed), maxSpeed)
        position = min(max(position + velocity, minPosition), maxPosition)
        if position == minPosition, velocity < 0 {
            velocity = 0
        }
        self.state = [position, velocity]

        let terminated = position >= goalPosition && velocity >= goalVelocity
        needsReset = terminated
        return ValueStep(
            observation: try observation(),
            reward: -1,
            terminated: terminated,
            truncated: false
        )
    }

    public mutating func close() {
        isClosed = true
        state = nil
        needsReset = true
    }

    private func observation() throws -> TensorValue<Float> {
        guard let state else {
            throw GymnazoError.invalidState("MountainCar state is unavailable.")
        }
        return try TensorValue(state, shape: [2])
    }

    private func ensureOpen() throws {
        guard !isClosed else {
            throw GymnazoError.invalidState("MountainCar is closed.")
        }
    }
}
