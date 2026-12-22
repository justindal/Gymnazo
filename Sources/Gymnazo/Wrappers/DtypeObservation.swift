import MLX

/// Casts observations to a given dtype.
///
/// Mirrors Gymnasium's `DtypeObservation`. Supports ``Box``, ``Discrete``, ``MultiDiscrete``, and
/// ``MultiBinary`` observation spaces; the transformed space is always a ``Box`` with the new dtype.
///
/// ```swift
/// var env = try DtypeObservation(env: CartPole(), dtype: .float16)
/// ```
public struct DtypeObservation: Wrapper {
    public var env: any Env
    /// The data type of converted observations.
    public let dtype: DType
    public let observationSpace: any Space

    /// Creates the wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap.
    ///   - dtype: The dtype observations are cast to.
    public init(env: any Env, dtype: DType) throws {
        self.env = env
        self.dtype = dtype
        self.observationSpace = try Self.transformedSpace(env.observationSpace, dtype: dtype)
    }

    /// Returns the ``Box`` that holds `space`'s values cast to `dtype`.
    ///
    /// ``Discrete`` becomes a scalar `[start, start + n - 1]` box, ``MultiDiscrete`` becomes
    /// `[start, start + nvec - 1]`, and ``MultiBinary`` becomes `[0, 1]`.
    ///
    /// - Throws: ``GymnazoError/invalidObservationSpace`` for any other space, and
    ///   ``GymnazoError/invalidConfiguration(_:)`` for `float64`, which MLX cannot compute with on
    ///   the GPU.
    public static func transformedSpace(_ space: any Space, dtype: DType) throws -> Box {
        guard dtype != .float64 else {
            throw GymnazoError.invalidConfiguration(
                "Observations cannot be cast to float64, which MLX cannot compute with on the "
                    + "GPU. Use float32.")
        }
        switch space {
        case let box as Box:
            return Box(low: box.low, high: box.high, dtype: dtype)
        case let discrete as Discrete:
            return Box(
                low: MLXArray(Float(discrete.start)),
                high: MLXArray(Float(discrete.start + discrete.n - 1)),
                dtype: dtype
            )
        case let multiDiscrete as MultiDiscrete:
            return Box(
                low: multiDiscrete.start,
                high: multiDiscrete.start + multiDiscrete.nvec - 1,
                dtype: dtype
            )
        case let multiBinary as MultiBinary:
            guard let shape = multiBinary.shape else {
                throw GymnazoError.invalidObservationSpace
            }
            return Box(low: 0, high: 1, shape: shape, dtype: dtype)
        default:
            throw GymnazoError.invalidObservationSpace
        }
    }

    /// Casts one observation to `dtype`.
    public static func transform(_ observation: MLXArray, dtype: DType) -> MLXArray {
        observation.asType(dtype)
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let result = try env.reset(seed: seed, options: options)
        return Reset(obs: Self.transform(result.obs, dtype: dtype), info: result.info)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try env.step(action)
        return Step(
            obs: Self.transform(result.obs, dtype: dtype),
            reward: result.reward,
            terminated: result.terminated,
            truncated: result.truncated,
            info: result.info
        )
    }
}
