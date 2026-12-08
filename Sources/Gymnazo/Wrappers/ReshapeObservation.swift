import MLX

/// Reshapes ``Box`` observations to a new shape with the same number of elements.
///
/// Mirrors Gymnasium's `ReshapeObservation`.
///
/// ```swift
/// var env = try ReshapeObservation(env: CarRacing(), shape: [96, 288])
/// ```
public struct ReshapeObservation: Wrapper {
    public var env: any Env
    /// The shape of reshaped observations.
    public let shape: [Int]
    public let observationSpace: any Space

    /// Creates the wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap. Its observation space must be a ``Box``.
    ///   - shape: The new observation shape. Every dimension must be positive and the element
    ///     count must match the original shape.
    public init(env: any Env, shape: [Int]) throws {
        self.env = env
        self.shape = shape
        self.observationSpace = try Self.transformedSpace(env.observationSpace, shape: shape)
    }

    /// Returns `space` reshaped to `shape`.
    ///
    /// - Throws: ``GymnazoError/invalidObservationSpace`` when `space` isn't a ``Box``, or
    ///   ``GymnazoError/invalidConfiguration(_:)`` when `shape` doesn't fit it.
    public static func transformedSpace(_ space: any Space, shape: [Int]) throws -> Box {
        guard let box = space as? Box, let innerShape = box.shape else {
            throw GymnazoError.invalidObservationSpace
        }
        guard shape.allSatisfy({ $0 > 0 }),
            shape.reduce(1, *) == innerShape.reduce(1, *)
        else {
            throw GymnazoError.invalidConfiguration(
                "ReshapeObservation: cannot reshape \(innerShape) to \(shape)"
            )
        }
        return Box(
            low: box.low.reshaped(shape),
            high: box.high.reshaped(shape),
            dtype: box.dtype ?? .float32
        )
    }

    /// Reshapes one observation to `shape`.
    public static func transform(_ observation: MLXArray, shape: [Int]) -> MLXArray {
        observation.reshaped(shape)
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let result = try env.reset(seed: seed, options: options)
        return Reset(obs: Self.transform(result.obs, shape: shape), info: result.info)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try env.step(action)
        return Step(
            obs: Self.transform(result.obs, shape: shape),
            reward: result.reward,
            terminated: result.terminated,
            truncated: result.truncated,
            info: result.info
        )
    }
}
