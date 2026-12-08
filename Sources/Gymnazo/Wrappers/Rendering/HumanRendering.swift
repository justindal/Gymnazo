#if canImport(CoreGraphics)
    import CoreGraphics
    import Foundation
    import MLX

    #if canImport(SwiftUI)
        import SwiftUI
    #endif

    /// A thread-safe broadcaster of rendered frames.
    ///
    /// ``HumanRendering`` publishes every frame here. Read ``latestFrame`` directly, or
    /// iterate ``frames()`` from UI code (for example with ``FrameStreamView``).
    public final class FrameStream: @unchecked Sendable {
        private let lock = NSLock()
        private var latest: CGImage?
        private var continuations: [UUID: AsyncStream<CGImage>.Continuation] = [:]
        private var count = 0

        /// Creates an empty stream.
        public init() {}

        /// The most recent frame, if any.
        public var latestFrame: CGImage? {
            lock.withLock { latest }
        }

        /// The number of frames published so far.
        public var frameCount: Int {
            lock.withLock { count }
        }

        /// A stream that yields the latest frame on subscription and every frame after it.
        ///
        /// Each call returns an independent stream that buffers only the newest frame.
        public func frames() -> AsyncStream<CGImage> {
            AsyncStream(bufferingPolicy: .bufferingNewest(1)) { continuation in
                let id = UUID()
                let current: CGImage? = lock.withLock {
                    continuations[id] = continuation
                    return latest
                }
                if let current {
                    continuation.yield(current)
                }
                continuation.onTermination = { [weak self] _ in
                    guard let self else { return }
                    self.lock.withLock { _ = self.continuations.removeValue(forKey: id) }
                }
            }
        }

        /// Publishes a frame to every subscriber.
        public func publish(_ frame: CGImage) {
            let targets = lock.withLock {
                latest = frame
                count += 1
                return Array(continuations.values)
            }
            for continuation in targets {
                continuation.yield(frame)
            }
        }

        /// Ends every subscriber's stream.
        public func finish() {
            let targets = lock.withLock {
                defer { continuations.removeAll() }
                return Array(continuations.values)
            }
            for continuation in targets {
                continuation.finish()
            }
        }
    }

    /// Shows an `rgb_array` environment to a person, mirroring Gymnasium's `HumanRendering`.
    ///
    /// Gymnasium opens a pygame window. Gymnazo publishes each frame to a ``FrameStream``
    /// instead; show it with ``FrameStreamView`` or read ``FrameStream/latestFrame``.
    /// The wrapped environment must use ``RenderMode/rgbArray``; the wrapper reports
    /// ``RenderMode/human``, and ``render()`` returns `nil` because frames are pushed
    /// on every reset and step.
    public struct HumanRendering: Wrapper {
        public var env: any Env
        /// Receives a frame after every reset and step.
        public let stream: FrameStream

        /// - Parameters:
        ///   - env: Environment created with `render_mode: "rgb_array"`.
        ///   - stream: Destination for frames; a new stream by default.
        /// - Throws: If the wrapped render mode is not `rgb_array`.
        public init(env: any Env, stream: FrameStream = FrameStream()) throws {
            guard env.renderMode == .rgbArray else {
                throw GymnazoError.invalidConfiguration(
                    "HumanRendering requires render_mode \"rgb_array\", got \(env.renderMode?.rawValue ?? "nil")."
                )
            }
            self.env = env
            self.stream = stream
        }

        public var renderMode: RenderMode? {
            get { .human }
            set {}
        }

        public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
            let result = try env.reset(seed: seed, options: options)
            try publishFrame()
            return result
        }

        public mutating func step(_ action: MLXArray) throws -> Step {
            let result = try env.step(action)
            try publishFrame()
            return result
        }

        @discardableResult
        public func render() throws -> RenderOutput? {
            nil
        }

        public mutating func close() {
            stream.finish()
            env.close()
        }

        private func publishFrame() throws {
            guard let frame = try env.render()?.image else {
                throw GymnazoError.invalidState("HumanRendering expected an rgb_array frame from render().")
            }
            stream.publish(frame)
        }
    }

    /// Replaces or augments observations with rendered pixels, mirroring Gymnasium's
    /// `AddRenderObservation`.
    ///
    /// With `renderOnly: true` the observation becomes the `rgb_array` frame as a
    /// `[height, width, 3]` `uint8` array in a `Box(0, 255)` space. Gymnasium's
    /// `renderOnly: false` returns a dictionary of state and pixels; `Env`
    /// observations are single `MLXArray`s, so that mode is not available here.
    ///
    /// The frame size is read once at creation, which may reset the wrapped
    /// environment if it cannot render before its first reset.
    public struct AddRenderObservation: Wrapper {
        public var env: any Env
        public let observationSpace: any Space
        /// The key the frame is stored under.
        public let renderKey: String

        /// Wraps `env` so its observations are its `rgb_array` frames.
        ///
        /// - Parameters:
        ///   - env: The environment to wrap. Its render mode must be `rgb_array`.
        ///   - renderOnly: Must be `true`; dictionary observations are not supported.
        ///   - renderKey: The key the frame is stored under.
        ///   - obsKey: The key of the original observation, kept for Gymnasium parity.
        /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` when `renderOnly` is `false`.
        public init(
            env: any Env,
            renderOnly: Bool = true,
            renderKey: String = "pixels",
            obsKey: String = "state"
        ) throws {
            guard renderOnly else {
                throw GymnazoError.invalidConfiguration(
                    "AddRenderObservation(renderOnly: false) needs dictionary observations, which Env does not support."
                )
            }
            guard env.renderMode == .rgbArray else {
                throw GymnazoError.invalidConfiguration(
                    "AddRenderObservation requires render_mode \"rgb_array\", got \(env.renderMode?.rawValue ?? "nil")."
                )
            }
            var probe = env
            var frame = try? probe.render()?.image
            if frame == nil {
                _ = try probe.reset(seed: nil, options: nil)
                frame = try probe.render()?.image
            }
            guard let frame else {
                throw GymnazoError.invalidState("AddRenderObservation could not read an rgb_array frame.")
            }
            self.env = probe
            self.renderKey = renderKey
            self.observationSpace = Box(
                low: 0,
                high: 255,
                shape: [frame.height, frame.width, 3],
                dtype: .uint8
            )
        }

        public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
            let result = try env.reset(seed: seed, options: options)
            return Reset(obs: try pixels(), info: result.info)
        }

        public mutating func step(_ action: MLXArray) throws -> Step {
            let result = try env.step(action)
            return Step(
                obs: try pixels(),
                reward: result.reward,
                terminated: result.terminated,
                truncated: result.truncated,
                info: result.info
            )
        }

        private func pixels() throws -> MLXArray {
            guard let pixels = try env.render()?.image?.toMLXArray() else {
                throw GymnazoError.invalidState("AddRenderObservation expected an rgb_array frame from render().")
            }
            return pixels
        }
    }

    extension Env {
        /// Wraps the environment with ``HumanRendering``.
        public func humanRendered(stream: FrameStream = FrameStream()) throws -> HumanRendering {
            try HumanRendering(env: self, stream: stream)
        }

        /// Wraps the environment with ``AddRenderObservation`` so observations are pixels.
        public func renderObservation() throws -> AddRenderObservation {
            try AddRenderObservation(env: self)
        }
    }

    #if canImport(SwiftUI)
        /// Displays the frames of a ``FrameStream``.
        public struct FrameStreamView: View {
            private let stream: FrameStream
            @State private var frame: CGImage?

            /// Creates a view showing the frames of `stream`.
            public init(stream: FrameStream) {
                self.stream = stream
            }

            public var body: some View {
                Group {
                    if let frame {
                        Image(decorative: frame, scale: 1)
                            .resizable()
                            .interpolation(.medium)
                            .aspectRatio(contentMode: .fit)
                    } else {
                        Color.black
                    }
                }
                .task {
                    for await next in stream.frames() {
                        frame = next
                    }
                }
            }
        }
    #endif
#endif
