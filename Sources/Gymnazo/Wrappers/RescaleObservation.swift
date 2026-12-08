import MLX

/// Affinely rescales ``Box`` observations from the space's bounds to `[minObs, maxObs]`.
///
/// Mirrors Gymnasium's `RescaleObservation`. The wrapped space must have finite bounds.
///
/// ```swift
/// var env = try RescaleObservation(env: Pendulum(), minObs: 0, maxObs: 1)
/// ```
public struct RescaleObservation: Wrapper {
    public var env: any Env
    /// The lower bound observations are rescaled to.
    public let minObs: MLXArray
    /// The upper bound observations are rescaled to.
    public let maxObs: MLXArray
    public let observationSpace: any Space

    private let sourceSpace: Box

    /// Creates the wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap. Its observation space must be a bounded ``Box``.
    ///   - minObs: The new lower bound, broadcast to the observation shape.
    ///   - maxObs: The new upper bound, broadcast to the observation shape.
    public init(env: any Env, minObs: MLXArray, maxObs: MLXArray) throws {
        guard let box = env.observationSpace as? Box else {
            throw GymnazoError.invalidObservationSpace
        }
        self.env = env
        self.sourceSpace = box
        self.minObs = minObs
        self.maxObs = maxObs
        self.observationSpace = try Self.transformedSpace(box, minObs: minObs, maxObs: maxObs)
    }

    /// Creates the wrapper with scalar bounds.
    public init(env: any Env, minObs: Float, maxObs: Float) throws {
        try self.init(env: env, minObs: MLXArray(minObs), maxObs: MLXArray(maxObs))
    }

    /// Returns the rescaled ``Box`` for `space`.
    ///
    /// The new space keeps a floating-point dtype: integer spaces become `float32`.
    ///
    /// - Throws: ``GymnazoError/invalidObservationSpace`` when `space` isn't a ``Box`` with finite
    ///   bounds, or ``GymnazoError/invalidConfiguration(_:)`` when `minObs > maxObs` anywhere.
    public static func transformedSpace(
        _ space: any Space,
        minObs: MLXArray,
        maxObs: MLXArray
    ) throws -> Box {
        guard let box = space as? Box, let shape = box.shape else {
            throw GymnazoError.invalidObservationSpace
        }
        let low = box.low.asType(.float32).reshaped([-1]).asArray(Float.self)
        let high = box.high.asType(.float32).reshaped([-1]).asArray(Float.self)
        guard (low + high).allSatisfy(\.isFinite) else {
            throw GymnazoError.invalidObservationSpace
        }

        let newLow = MLX.broadcast(minObs.asType(.float32), to: shape)
        let newHigh = MLX.broadcast(maxObs.asType(.float32), to: shape)
        let lowValues = newLow.reshaped([-1]).asArray(Float.self)
        let highValues = newHigh.reshaped([-1]).asArray(Float.self)
        guard zip(lowValues, highValues).allSatisfy({ $0.isFinite && $1.isFinite && $0 <= $1 })
        else {
            throw GymnazoError.invalidConfiguration(
                "RescaleObservation: minObs must be finite and <= maxObs"
            )
        }
        let dtype = outputDType(box)
        return Box(low: newLow, high: newHigh, dtype: dtype)
    }

    /// Rescales one observation drawn from `space` into `[minObs, maxObs]`.
    public static func transform(
        _ observation: MLXArray,
        from space: Box,
        minObs: MLXArray,
        maxObs: MLXArray
    ) -> MLXArray {
        let low = space.low.asType(.float32)
        let high = space.high.asType(.float32)
        let minValue = minObs.asType(.float32)
        let maxValue = maxObs.asType(.float32)
        let gradient = (maxValue - minValue) / (high - low)
        let intercept = gradient * -low + minValue
        return (observation.asType(.float32) * gradient + intercept).asType(outputDType(space))
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let result = try env.reset(seed: seed, options: options)
        return Reset(obs: rescale(result.obs), info: result.info)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try env.step(action)
        return Step(
            obs: rescale(result.obs),
            reward: result.reward,
            terminated: result.terminated,
            truncated: result.truncated,
            info: result.info
        )
    }

    private func rescale(_ observation: MLXArray) -> MLXArray {
        Self.transform(observation, from: sourceSpace, minObs: minObs, maxObs: maxObs)
    }

    private static func outputDType(_ space: Box) -> DType {
        let dtype = space.dtype ?? .float32
        switch dtype {
        case .float16, .bfloat16, .float32, .float64:
            return dtype
        default:
            return .float32
        }
    }
}
