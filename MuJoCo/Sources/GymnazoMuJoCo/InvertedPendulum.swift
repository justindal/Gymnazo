import Gymnazo
import MLX

/// A cart on a rail that must keep a pole upright, simulated by MuJoCo.
///
/// The counterpart of Gymnasium's `InvertedPendulum-v5`.
///
/// ## Action Space
///
/// One value in `-3...3`: the force on the cart. The motor multiplies it by 100, and values outside
/// the range are clipped.
///
/// ## Observation Space
///
/// | Index | Value                            | Unit  |
/// |-------|----------------------------------|-------|
/// | 0     | Position of the cart             | m     |
/// | 1     | Angle of the pole from upright   | rad   |
/// | 2     | Velocity of the cart             | m/s   |
/// | 3     | Angular velocity of the pole     | rad/s |
///
/// ## Rewards
///
/// `1` for every step that ends with the pole within 0.2 radians of upright. Past that angle the
/// episode ends.
public struct InvertedPendulum: Env {
    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec?
    public var renderMode: RenderMode?

    private var model: InvertedPendulumModel

    /// Creates an inverted pendulum environment.
    ///
    /// - Parameters:
    ///   - renderMode: Optional rendering mode, `human` or `rgbArray`.
    ///   - frameSkip: How many 0.02 s simulation steps one environment step takes.
    ///   - resetNoiseScale: The largest offset from rest, in every state value, after a reset.
    /// - Throws: If `frameSkip` is not positive, or the noise scale is negative or not finite.
    public init(
        renderMode: RenderMode? = nil,
        frameSkip: Int = 2,
        resetNoiseScale: Double = 0.01
    ) throws {
        self.renderMode = renderMode
        self.model = try InvertedPendulumModel(
            frameSkip: frameSkip,
            resetNoiseScale: resetNoiseScale
        )
        self.actionSpace = Box(
            low: -InvertedPendulumModel.maxForce,
            high: InvertedPendulumModel.maxForce,
            shape: [1]
        )
        self.observationSpace = Box(
            low: -.infinity,
            high: .infinity,
            shape: [InvertedPendulumModel.observationCount]
        )
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let force = action.asType(.float32).reshaped([-1]).asArray(Float.self)
        let result = try model.step(action: force)
        return Step(
            obs: MLXArray(result.observation),
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: ["reward_survive": InfoValue(result.reward)]
        )
    }

    public mutating func reset(
        seed: UInt64? = nil,
        options: EnvOptions? = nil
    ) throws -> Reset {
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration(
                "InvertedPendulum does not support reset options.")
        }
        return Reset(obs: MLXArray(model.reset(seed: seed)))
    }

    /// Renders the current state.
    ///
    /// The `rgbArray` mode draws with RealityKit, which works on the main thread only. Called from
    /// another thread, it waits for the main thread, so the main thread must not be blocked.
    public func render() throws -> RenderOutput? {
        switch renderMode {
        case .human:
            return .other(currentScene)
        case .rgbArray:
            return .rgbArray(try MuJoCoFrameRenderer.image(of: currentScene))
        default:
            return nil
        }
    }

    /// The cart, pole and rail where they are now.
    public var currentScene: MuJoCoScene {
        model.simulation.scene
    }
}

/// Typed Swift-state version of ``InvertedPendulum``.
public struct InvertedPendulumValueEnvironment: ValueEnvironment {
    public let valueObservationSpace: BoxValueSpace
    public let valueActionSpace: BoxValueSpace

    private var model: InvertedPendulumModel
    private var isClosed = false

    /// Creates a typed inverted pendulum environment.
    ///
    /// - Parameters:
    ///   - frameSkip: How many 0.02 s simulation steps one environment step takes.
    ///   - resetNoiseScale: The largest offset from rest, in every state value, after a reset.
    /// - Throws: If `frameSkip` is not positive, or the noise scale is negative or not finite.
    public init(frameSkip: Int = 2, resetNoiseScale: Double = 0.01) throws {
        self.model = try InvertedPendulumModel(
            frameSkip: frameSkip,
            resetNoiseScale: resetNoiseScale
        )
        self.valueObservationSpace = try BoxValueSpace(
            low: -.infinity,
            high: .infinity,
            shape: [InvertedPendulumModel.observationCount]
        )
        self.valueActionSpace = try BoxValueSpace(
            low: -InvertedPendulumModel.maxForce,
            high: InvertedPendulumModel.maxForce,
            shape: [1]
        )
    }

    public mutating func resetValue(
        seed: UInt64?,
        options: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        try ensureOpen()
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration(
                "InvertedPendulum does not support reset options.")
        }
        return ValueReset(observation: try tensor(model.reset(seed: seed)))
    }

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
            info: ["reward_survive": .double(result.reward)]
        )
    }

    public mutating func close() {
        isClosed = true
    }

    private func tensor(_ values: [Float]) throws -> TensorValue<Float> {
        try TensorValue(values, shape: [values.count])
    }

    private func ensureOpen() throws {
        guard !isClosed else {
            throw GymnazoError.invalidState("InvertedPendulum is closed.")
        }
    }
}
