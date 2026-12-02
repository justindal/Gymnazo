import MLX

/// Collects render outputs until the caller requests a frame collection, mirroring
/// Gymnasium's `RenderCollection`.
///
/// A frame is captured after every reset and step. ``render()`` returns the captured
/// frames as ``RenderOutput/collection(_:)``.
public struct RenderCollection: Wrapper {
    public var env: any Env
    public var renderMode: RenderMode?
    /// Whether ``render()`` clears the collected frames after returning them.
    public let popFrames: Bool
    /// Whether ``reset(seed:options:)`` discards frames from the previous episode.
    public let resetClean: Bool
    /// The frames collected since they were last cleared.
    public private(set) var frames: [RenderOutput] = []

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
            frames.removeAll(keepingCapacity: true)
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
    /// - Returns: A collection output, including an empty collection when no frame was captured.
    public mutating func render() throws -> RenderOutput? {
        let result = RenderOutput.collection(frames)
        if popFrames {
            frames.removeAll(keepingCapacity: true)
        }
        return result
    }

    /// Returns the captured frames and clears them regardless of ``popFrames``.
    public mutating func takeFrames() -> [RenderOutput] {
        defer { frames.removeAll(keepingCapacity: true) }
        return frames
    }

    private mutating func capture() throws {
        if let frame = try env.render() {
            frames.append(frame)
        }
    }
}
