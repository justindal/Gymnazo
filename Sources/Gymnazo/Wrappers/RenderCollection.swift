import MLX

/// Collects render outputs until the caller requests a frame collection, mirroring
/// Gymnasium's `RenderCollection`.
///
/// A frame is captured after every reset and step. ``render()`` returns the captured
/// frames as ``RenderOutput/collection(_:)``. Copies of the wrapper share one frame buffer.
public struct RenderCollection: Wrapper {
    public var env: any Env
    public var renderMode: RenderMode?
    /// Whether ``render()`` clears the collected frames after returning them.
    public let popFrames: Bool
    /// Whether ``reset(seed:options:)`` discards frames from the previous episode.
    public let resetClean: Bool
    /// The frames collected since they were last cleared.
    public var frames: [RenderOutput] { buffer.frames }

    private final class FrameBuffer {
        var frames: [RenderOutput] = []
    }

    private let buffer = FrameBuffer()

    /// Creates a render-collecting wrapper around an environment.
    ///
    /// - Parameters:
    ///   - env: Environment whose frames should be collected.
    ///   - popFrames: Clear frames each time ``render()`` returns them. Default `true`.
    ///   - resetClean: Clear frames on reset. Default `true`.
    public init(env: any Env, popFrames: Bool = true, resetClean: Bool = true) {
        self.env = env
        self.renderMode = env.renderMode
        self.popFrames = popFrames
        self.resetClean = resetClean
    }

    /// Resets the wrapped environment and captures its initial frame.
    ///
    /// - Parameters:
    ///   - seed: Optional deterministic reset seed.
    ///   - options: Environment-specific reset options.
    /// - Returns: The wrapped reset result.
    /// - Throws: If reset or frame capture fails.
    public mutating func reset(
        seed: UInt64?,
        options: EnvOptions?
    ) throws -> Reset {
        if resetClean {
            buffer.frames.removeAll(keepingCapacity: true)
        }
        let result = try env.reset(seed: seed, options: options)
        try capture()
        return result
    }

    /// Steps the wrapped environment and captures its frame.
    ///
    /// - Parameter action: MLX action passed to the wrapped environment.
    /// - Returns: The wrapped step result.
    /// - Throws: If stepping or frame capture fails.
    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try env.step(action)
        try capture()
        return result
    }

    /// Returns all captured frames, clearing them when ``popFrames`` is `true`.
    ///
    /// This is the ``Env/render()`` requirement, so it also runs when the wrapper is
    /// held as `any Env`, which is how `make` returns it for `rgb_array_list`.
    ///
    /// - Returns: A collection output, including an empty collection when no frame was captured.
    public func render() throws -> RenderOutput? {
        let result = RenderOutput.collection(buffer.frames)
        if popFrames {
            buffer.frames.removeAll(keepingCapacity: true)
        }
        return result
    }

    /// Returns the captured frames and clears them regardless of ``popFrames``.
    @discardableResult
    public func takeFrames() -> [RenderOutput] {
        defer { buffer.frames.removeAll(keepingCapacity: true) }
        return buffer.frames
    }

    private func capture() throws {
        if let frame = try env.render() {
            buffer.frames.append(frame)
        }
    }
}
