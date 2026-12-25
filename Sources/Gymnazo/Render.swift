import MLX

#if canImport(CoreGraphics)
    import CoreGraphics
#endif

/// How an environment renders, matching Gymnasium's `render_mode` strings.
public enum RenderMode: String, Sendable, Codable, CaseIterable {
    case human = "human"
    case rgbArray = "rgb_array"
    case ansi = "ansi"
    case statePixels = "state_pixels"
    /// Every `rgb_array` frame since the last ``Env/render()`` call, as a ``RenderOutput/collection(_:)``.
    case rgbArrayList = "rgb_array_list"
    /// A depth image, as ``RenderOutput/depthArray(_:)``. No bundled environment renders depth;
    /// custom environments can.
    case depthArray = "depth_array"
    /// Every `depth_array` frame since the last ``Env/render()`` call, as a ``RenderOutput/collection(_:)``.
    case depthArrayList = "depth_array_list"

    /// The single-frame mode a list mode collects, or `nil` for a single-frame mode.
    public var collectedMode: RenderMode? {
        switch self {
        case .rgbArrayList: return .rgbArray
        case .depthArrayList: return .depthArray
        default: return nil
        }
    }
}

/// A frame returned by ``Env/render()``.
public enum RenderOutput {
    /// An ANSI text frame.
    case ansi(String)
    #if canImport(CoreGraphics)
        case rgbArray(CGImage)
        case statePixels(CGImage)
    #endif
    /// A depth frame: one distance per pixel, shape `[height, width]`.
    case depthArray(MLXArray)
    case other(any Sendable)
    /// A collection of frames captured by a render wrapper.
    case collection([RenderOutput])
}

#if canImport(CoreGraphics)
    extension RenderOutput {
        /// The image of an `rgb_array` or `state_pixels` frame, or `nil` for other outputs.
        public var image: CGImage? {
            switch self {
            case .rgbArray(let image), .statePixels(let image):
                return image
            default:
                return nil
            }
        }

        /// Wraps an optional `rgb_array` image.
        static func frame(_ image: CGImage?) -> RenderOutput? {
            image.map { .rgbArray($0) }
        }
    }
#endif

/// Rendering capabilities and timing metadata for an environment.
public struct EnvMetadata: Sendable, Codable, Equatable {
    /// The render modes the environment supports.
    public let renderModes: [RenderMode]
    /// The frame rate for rendering and video, or `nil` if unspecified.
    public let renderFPS: Int?

    /// Creates environment rendering metadata.
    ///
    /// - Parameters:
    ///   - renderModes: Modes supported by the environment.
    ///   - renderFPS: Suggested rendering frame rate.
    public init(renderModes: [RenderMode] = [], renderFPS: Int? = nil) {
        self.renderModes = renderModes
        self.renderFPS = renderFPS
    }

    static func bundled(id: String) -> EnvMetadata {
        switch id {
        case "MetroRunner-v0":
            return EnvMetadata(renderModes: [.human, .ansi, .rgbArray], renderFPS: 15)
        case "FrozenLake", "FrozenLake8x8", "Taxi", "CliffWalking", "KeyDoor":
            return EnvMetadata(renderModes: [.human, .ansi, .rgbArray], renderFPS: 4)
        case "Blackjack", "FallingBlocks":
            return EnvMetadata(renderModes: [.human, .rgbArray], renderFPS: 4)
        case "CartPole":
            return EnvMetadata(renderModes: [.human, .rgbArray], renderFPS: 50)
        case "MountainCar", "MountainCarContinuous", "Pendulum":
            return EnvMetadata(renderModes: [.human, .rgbArray], renderFPS: 30)
        case "Drone":
            return EnvMetadata(renderModes: [.human, .rgbArray], renderFPS: 25)
        case "Acrobot":
            return EnvMetadata(renderModes: [.human, .rgbArray], renderFPS: 15)
        case "FlappyBird", "BrickBreaker":
            return EnvMetadata(renderModes: [.human, .rgbArray], renderFPS: 30)
        case "Snake":
            return EnvMetadata(renderModes: [.human, .rgbArray], renderFPS: 12)
        case "Minesweeper":
            return EnvMetadata(renderModes: [.human, .ansi, .rgbArray], renderFPS: 4)
        case "2048":
            return EnvMetadata(renderModes: [.human, .rgbArray], renderFPS: 10)
        case "LunarLander", "LunarLanderContinuous":
            return EnvMetadata(renderModes: [.human, .rgbArray], renderFPS: 50)
        case "CarRacing", "CarRacingDiscrete":
            return EnvMetadata(
                renderModes: [.human, .rgbArray, .statePixels],
                renderFPS: 50
            )
        default:
            // Versioned ids (`CartPole-v1`) share their base environment's metadata.
            if let dash = id.lastIndex(of: "-"),
                id[id.index(after: dash)...].first == "v",
                Int(id[id.index(dash, offsetBy: 2)...]) != nil
            {
                return bundled(id: String(id[..<dash]))
            }
            return EnvMetadata()
        }
    }
}

extension Env {
    /// Sets the render mode and returns the next frame.
    ///
    /// - Parameter mode: Rendering mode to use for the next frame.
    /// - Returns: The rendered output, when the environment produces one.
    /// - Throws: If rendering fails.
    @discardableResult
    public mutating func render(mode: RenderMode) throws -> RenderOutput? {
        renderMode = mode
        return try render()
    }
}
