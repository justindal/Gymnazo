//
//  GrayscaleObservation.swift
//  Gymnazo
//
//  Converts RGB image observations to grayscale.
//

import MLX

/// Converts RGB image observations to grayscale.
///
/// This wrapper reduces the dimensionality of image observations by converting
/// 3-channel RGB images to single-channel grayscale using standard luminance weights.
///
/// ## Overview
///
/// `GrayscaleObservation` uses the ITU-R BT.601 standard for luminance:
/// ```
/// grayscale = 0.299*R + 0.587*G + 0.114*B
/// ```
///
/// This is commonly used in reinforcement learning to reduce the observation space
/// complexity while preserving important visual information.
///
/// ## Example
///
/// ```swift
/// var env = CarRacing()
///     .grayscale()           // [96, 96, 3] -> [96, 96]
///     .timeLimited(1000)
///
/// // Or with keepDim to preserve channel dimension:
/// var env = CarRacing()
///     .grayscale(keepDim: true)  // [96, 96, 3] -> [96, 96, 1]
/// ```
///
/// ## Topics
///
/// ### Creating a Grayscale Wrapper
/// - ``init(env:keepDim:)``
///
/// ### Configuration
/// - ``keepDim``
public struct GrayscaleObservation: Wrapper {
    public var env: any Env
    public let keepDim: Bool
    public let observationSpace: any Space

    public var spec: EnvSpec? {
        get { env.spec }
        set { env.spec = newValue }
    }
    public var renderMode: RenderMode? {
        get { env.renderMode }
        set { env.renderMode = newValue }
    }

    /// Creates a grayscale observation wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap (must have MLXArray observations with shape [H, W, 3])
    ///   - keepDim: If true, output shape is [H, W, 1]. If false, output shape is [H, W].
    public init(env: any Env, keepDim: Bool = false) throws {
        self.env = env
        self.keepDim = keepDim
        self.observationSpace = try Self.transformedSpace(env.observationSpace, keepDim: keepDim)
    }

    /// Returns the grayscale ``Box`` for an RGB `space` with shape `[H, W, 3]`.
    ///
    /// - Throws: ``GymnazoError/invalidObservationSpace`` when `space` isn't an `[H, W, 3]` ``Box``.
    public static func transformedSpace(_ space: any Space, keepDim: Bool = false) throws -> Box {
        guard let innerBox = space as? Box,
            let shape = innerBox.shape,
            shape.count == 3,
            shape[2] == 3
        else {
            throw GymnazoError.invalidObservationSpace
        }

        let newShape: [Int] = keepDim ? [shape[0], shape[1], 1] : [shape[0], shape[1]]
        let low = grayscale(innerBox.low, keepDim: keepDim)
        let high = grayscale(innerBox.high, keepDim: keepDim)
        return Box(
            low: low.reshaped(newShape),
            high: high.reshaped(newShape),
            dtype: innerBox.dtype ?? .uint8
        )
    }

    /// Converts one `[..., 3]` RGB observation to grayscale.
    ///
    /// - Parameters:
    ///   - observation: The RGB observation.
    ///   - keepDim: If true, keeps a trailing channel axis of size 1.
    ///   - dtype: The output dtype, normally the transformed space's dtype.
    public static func transform(
        _ observation: MLXArray,
        keepDim: Bool = false,
        dtype: DType = .uint8
    ) -> MLXArray {
        grayscale(observation, keepDim: keepDim).asType(dtype)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try env.step(action)
        return Step(
            obs: toGrayscale(result.obs),
            reward: result.reward,
            terminated: result.terminated,
            truncated: result.truncated,
            info: result.info
        )
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let result = try env.reset(seed: seed, options: options)
        return Reset(obs: toGrayscale(result.obs), info: result.info)
    }

    private func toGrayscale(_ obs: MLXArray) -> MLXArray {
        Self.transform(obs, keepDim: keepDim, dtype: observationSpace.dtype ?? .uint8)
    }

    private static func grayscale(_ value: MLXArray, keepDim: Bool) -> MLXArray {
        let r = value[.ellipsis, 0].asType(.float32)
        let g = value[.ellipsis, 1].asType(.float32)
        let b = value[.ellipsis, 2].asType(.float32)

        let gray = 0.299 * r + 0.587 * g + 0.114 * b

        if keepDim {
            return gray.expandedDimensions(axis: -1)
        }
        return gray
    }
}
