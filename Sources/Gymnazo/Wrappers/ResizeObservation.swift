//
//  ResizeObservation.swift
//  Gymnazo
//
//  Resizes image observations to a specified shape.
//

import MLX

/// Resizes image observations to a specified shape.
///
/// This wrapper resizes image observations using nearest-neighbor interpolation,
/// allowing you to standardize observation dimensions across different environments.
///
/// ## Overview
///
/// `ResizeObservation` is commonly used to:
/// - Match observations to standard CNN input sizes (e.g., 84×84 for Atari-style networks)
/// - Reduce observation dimensionality for faster training
/// - Standardize inputs when combining different environments
///
/// ## Example
///
/// ```swift
/// var env = CarRacing()
///     .resized(to: (84, 84))     // [96, 96, 3] -> [84, 84, 3]
///     .frameStacked(4)
///     .timeLimited(1000)
/// ```
///
/// ## Topics
///
/// ### Creating a Resize Wrapper
/// - ``init(env:shape:)``
///
/// ### Configuration
/// - ``targetHeight``
/// - ``targetWidth``
public struct ResizeObservation: Wrapper {
    public var env: any Env
    public let targetHeight: Int
    public let targetWidth: Int
    public let observationSpace: any Space

    public var spec: EnvSpec? {
        get { env.spec }
        set { env.spec = newValue }
    }
    public var renderMode: RenderMode? {
        get { env.renderMode }
        set { env.renderMode = newValue }
    }

    /// Creates a resize observation wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap (must have MLXArray observations with shape [H, W, ...])
    ///   - shape: Target (height, width) for the resized observations
    public init(env: any Env, shape: (Int, Int)) throws {
        self.env = env
        self.targetHeight = shape.0
        self.targetWidth = shape.1
        self.observationSpace = try Self.transformedSpace(env.observationSpace, shape: shape)
    }

    /// Returns the resized ``Box`` for an image `space` with shape `[H, W, ...]`.
    ///
    /// - Throws: ``GymnazoError/invalidResizeShape`` for a non-positive target or a space that
    ///   isn't a ``Box`` of rank 2 or more.
    public static func transformedSpace(_ space: any Space, shape: (Int, Int)) throws -> Box {
        guard shape.0 > 0, shape.1 > 0 else {
            throw GymnazoError.invalidResizeShape
        }
        guard let innerBox = space as? Box,
            let innerShape = innerBox.shape,
            innerShape.count >= 2,
            innerShape[0] > 0,
            innerShape[1] > 0
        else {
            throw GymnazoError.invalidResizeShape
        }
        let indicesH = resizeIndices(source: innerShape[0], target: shape.0)
        let indicesW = resizeIndices(source: innerShape[1], target: shape.1)

        var newShape = [shape.0, shape.1]
        if innerShape.count > 2 {
            newShape.append(contentsOf: innerShape[2...])
        }

        let low = innerBox.low.take(indicesH, axis: 0).take(indicesW, axis: 1)
        let high = innerBox.high.take(indicesH, axis: 0).take(indicesW, axis: 1)
        return Box(
            low: low.reshaped(newShape),
            high: high.reshaped(newShape),
            dtype: innerBox.dtype ?? .uint8
        )
    }

    /// Resizes one `[H, W]` or `[H, W, C]` observation with nearest-neighbor sampling.
    ///
    /// - Parameters:
    ///   - observation: The observation to resize.
    ///   - shape: Target (height, width).
    ///   - dtype: The output dtype, normally the transformed space's dtype.
    public static func transform(
        _ observation: MLXArray,
        shape: (Int, Int),
        dtype: DType = .uint8
    ) -> MLXArray {
        let originalShape = observation.shape
        let inputNdim = originalShape.count

        var input = observation.asType(.float32)

        if inputNdim == 2 {
            input = input.expandedDimensions(axis: 0).expandedDimensions(axis: -1)
        } else if inputNdim == 3 {
            input = input.expandedDimensions(axis: 0)
        }

        let indicesH = resizeIndices(source: originalShape[0], target: shape.0)
        let indicesW = resizeIndices(source: originalShape[1], target: shape.1)

        var resized = input.take(indicesH, axis: 1)
        resized = resized.take(indicesW, axis: 2)

        resized = resized.squeezed(axis: 0)

        if inputNdim == 2 {
            resized = resized.squeezed(axis: -1)
        }

        return resized.asType(dtype)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try env.step(action)
        return Step(
            obs: resize(result.obs),
            reward: result.reward,
            terminated: result.terminated,
            truncated: result.truncated,
            info: result.info
        )
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let result = try env.reset(seed: seed, options: options)
        return Reset(obs: resize(result.obs), info: result.info)
    }

    private func resize(_ obs: MLXArray) -> MLXArray {
        Self.transform(
            obs,
            shape: (targetHeight, targetWidth),
            dtype: observationSpace.dtype ?? .uint8
        )
    }

    private static func resizeIndices(source: Int, target: Int) -> MLXArray {
        let scale = Float(source) / Float(target)
        var indices = [Int32]()
        indices.reserveCapacity(target)
        for i in 0..<target {
            let src = min(Int(Float(i) * scale), source - 1)
            indices.append(Int32(src))
        }
        return MLXArray(indices)
    }
}
