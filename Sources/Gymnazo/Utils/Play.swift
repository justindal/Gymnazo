#if canImport(CoreGraphics)
    import CoreGraphics
    import MLX
    import Observation

    /// One step taken while playing, passed to ``PlaySession`` callbacks.
    ///
    /// Matches the arguments of Gymnasium's `play` callback:
    /// `(obs_t, obs_tp1, action, reward, terminated, truncated, info)`.
    public struct PlayTransition {
        /// The observation before the action.
        public let observation: MLXArray
        /// The observation after the action.
        public let nextObservation: MLXArray
        /// The action taken.
        public let action: MLXArray
        /// The reward for the action.
        public let reward: Double
        /// Whether the episode reached a terminal state.
        public let terminated: Bool
        /// Whether the episode was truncated.
        public let truncated: Bool
        /// The step's info.
        public let info: Info
    }

    /// Drives an environment from held keys, the engine behind Gymnasium's `play`.
    ///
    /// Call ``keyDown(_:)`` and ``keyUp(_:)`` as keys change and ``tick()`` once per
    /// frame. Each tick looks up the set of held keys in ``keysToAction``, steps with
    /// that action (or ``noop`` when the set has no entry), calls the callback,
    /// resets when the episode ends, and stores the latest `rgb_array` frame.
    /// ``PlayView`` wraps a session in a window with keyboard input.
    ///
    /// ```swift
    /// let session = try PlaySession(
    ///     env: CartPole(renderMode: .rgbArray),
    ///     keysToAction: [["a"]: MLXArray(Int32(0)), ["d"]: MLXArray(Int32(1))],
    ///     noop: MLXArray(Int32(0)),
    ///     seed: 0
    /// )
    /// ```
    @MainActor
    @Observable
    public final class PlaySession {
        /// Actions keyed by the set of keys that must be held together.
        public let keysToAction: [Set<Character>: MLXArray]
        /// The action used when the held keys match no entry.
        public let noop: MLXArray
        /// When `true`, ``tick()`` does nothing until a key is held.
        public let waitOnPlayer: Bool
        /// Target frames per second for ``PlayView``.
        public let fps: Int
        /// The keys currently held.
        public private(set) var pressedKeys: Set<Character> = []
        /// The latest rendered frame.
        public private(set) var frame: CGImage?
        /// Steps taken in the current episode.
        public private(set) var episodeSteps = 0
        /// Total reward in the current episode.
        public private(set) var episodeReward = 0.0
        /// Episodes finished so far.
        public private(set) var completedEpisodes = 0

        @ObservationIgnored private var env: any Env
        @ObservationIgnored private var observation: MLXArray
        @ObservationIgnored private let callback: ((PlayTransition) -> Void)?

        /// Creates a play session and resets the environment.
        ///
        /// - Parameters:
        ///   - env: Environment created with `render_mode: "rgb_array"`.
        ///   - keysToAction: Actions keyed by sets of held keys. Use `KeyEquivalent.upArrow.character`
        ///     and similar for special keys.
        ///   - noop: Action taken when no entry matches.
        ///   - fps: Target frame rate. Defaults to the environment's `renderFPS`, else 30.
        ///   - seed: Seed for the first reset.
        ///   - waitOnPlayer: Only step while a key is held.
        ///   - callback: Called after every step, like Gymnasium's `play(callback=)`.
        /// - Throws: If the render mode is not `rgb_array` or the first reset fails.
        public init(
            env: any Env,
            keysToAction: [Set<Character>: MLXArray],
            noop: MLXArray,
            fps: Int? = nil,
            seed: UInt64? = nil,
            waitOnPlayer: Bool = false,
            callback: ((PlayTransition) -> Void)? = nil
        ) throws {
            guard env.renderMode == .rgbArray else {
                throw GymnazoError.invalidConfiguration(
                    "PlaySession requires render_mode \"rgb_array\", got \(env.renderMode?.rawValue ?? "nil")."
                )
            }
            var env = env
            self.observation = try env.reset(seed: seed, options: nil).obs
            self.frame = try env.render()?.image
            self.env = env
            self.keysToAction = keysToAction
            self.noop = noop
            self.waitOnPlayer = waitOnPlayer
            self.fps = max(1, fps ?? env.spec?.metadata.renderFPS ?? 30)
            self.callback = callback
        }

        /// Records a key press.
        public func keyDown(_ key: Character) {
            pressedKeys.insert(Character(key.lowercased()))
        }

        /// Records a key release.
        public func keyUp(_ key: Character) {
            pressedKeys.remove(Character(key.lowercased()))
        }

        /// The action for the keys currently held.
        public var currentAction: MLXArray {
            keysToAction[pressedKeys] ?? noop
        }

        /// Steps once with ``currentAction``, resetting when the episode ends.
        ///
        /// - Returns: The transition, or `nil` when ``waitOnPlayer`` holds the step.
        /// - Throws: If stepping, resetting or rendering fails.
        @discardableResult
        public func tick() throws -> PlayTransition? {
            if waitOnPlayer && pressedKeys.isEmpty { return nil }
            let action = currentAction
            let result = try env.step(action)
            let transition = PlayTransition(
                observation: observation,
                nextObservation: result.obs,
                action: action,
                reward: result.reward,
                terminated: result.terminated,
                truncated: result.truncated,
                info: result.info
            )
            callback?(transition)
            episodeSteps += 1
            episodeReward += result.reward
            if result.terminated || result.truncated {
                completedEpisodes += 1
                episodeSteps = 0
                episodeReward = 0
                observation = try env.reset(seed: nil, options: nil).obs
            } else {
                observation = result.obs
            }
            frame = try env.render()?.image
            return transition
        }

        /// Closes the environment.
        public func close() {
            env.close()
        }
    }

    /// Keeps a rolling window of values computed from each play step, mirroring
    /// Gymnasium's `PlayPlot`.
    ///
    /// Pass ``record(_:)`` as a ``PlaySession`` callback and show the values with
    /// ``PlayPlotView``.
    ///
    /// ```swift
    /// let plot = PlayPlot(horizon: 200, names: ["reward"]) { [$0.reward] }
    /// let session = try PlaySession(env: env, keysToAction: keys, noop: noop, callback: plot.record)
    /// ```
    @MainActor
    @Observable
    public final class PlayPlot {
        /// The number of most recent steps kept.
        public let horizon: Int
        /// One name per plotted value.
        public let names: [String]
        /// The kept values, one array per name, oldest first.
        public private(set) var series: [[Double]]
        /// The total number of steps recorded.
        public private(set) var recordedSteps = 0

        @ObservationIgnored private let values: (PlayTransition) -> [Double]

        /// Creates a plot model.
        ///
        /// - Parameters:
        ///   - horizon: Steps to keep. Must be positive.
        ///   - names: Names of the values `values` returns, in order.
        ///   - values: Computes the plotted values for a step.
        public init(
            horizon: Int,
            names: [String],
            values: @escaping (PlayTransition) -> [Double]
        ) {
            precondition(horizon > 0, "PlayPlot horizon must be positive")
            self.horizon = horizon
            self.names = names
            self.values = values
            self.series = names.map { _ in [] }
        }

        /// Records the values for one step, dropping steps older than ``horizon``.
        public func record(_ transition: PlayTransition) {
            let next = values(transition)
            precondition(next.count == names.count, "PlayPlot expected \(names.count) values")
            for index in series.indices {
                series[index].append(next[index])
                if series[index].count > horizon {
                    series[index].removeFirst(series[index].count - horizon)
                }
            }
            recordedSteps += 1
        }
    }

    #if canImport(SwiftUI)
        import SwiftUI

        /// Plays a ``PlaySession`` with the keyboard: Gymnasium's `play` as a SwiftUI view.
        ///
        /// The view takes keyboard focus, steps the session at its frame rate, and shows
        /// the latest frame scaled by `zoom`.
        ///
        /// ```swift
        /// WindowGroup {
        ///     PlayView(session: session)
        /// }
        /// ```
        public struct PlayView: View {
            private let session: PlaySession
            private let zoom: CGFloat
            @FocusState private var focused: Bool
            @State private var error: String?

            /// Creates a play view.
            ///
            /// - Parameters:
            ///   - session: The session to drive.
            ///   - zoom: Scale applied to the frame size.
            public init(session: PlaySession, zoom: CGFloat = 1) {
                self.session = session
                self.zoom = zoom
            }

            public var body: some View {
                Group {
                    if let frame = session.frame {
                        Image(decorative: frame, scale: 1)
                            .resizable()
                            .interpolation(.medium)
                            .frame(
                                width: CGFloat(frame.width) * zoom,
                                height: CGFloat(frame.height) * zoom
                            )
                    } else {
                        Color.black
                    }
                }
                .overlay(alignment: .bottomLeading) {
                    if let error {
                        Text(error).foregroundStyle(.red).padding(8)
                    }
                }
                .focusable()
                .focusEffectDisabled()
                .focused($focused)
                .onAppear { focused = true }
                .onKeyPress(phases: [.down, .up]) { press in
                    if press.phase == .down {
                        session.keyDown(press.key.character)
                    } else {
                        session.keyUp(press.key.character)
                    }
                    return .handled
                }
                .task {
                    let interval = Duration.seconds(1) / session.fps
                    while !Task.isCancelled {
                        do {
                            try session.tick()
                        } catch {
                            self.error = String(describing: error)
                            return
                        }
                        try? await Task.sleep(for: interval)
                    }
                }
            }
        }

        #if canImport(Charts)
            import Charts

            /// Draws the rolling values of a ``PlayPlot``, one chart per name.
            public struct PlayPlotView: View {
                private let plot: PlayPlot

                /// Creates a plot view.
                public init(plot: PlayPlot) {
                    self.plot = plot
                }

                public var body: some View {
                    VStack(alignment: .leading, spacing: 12) {
                        ForEach(Array(plot.names.enumerated()), id: \.offset) { index, name in
                            let values = plot.series[index]
                            let first = plot.recordedSteps - values.count
                            VStack(alignment: .leading) {
                                Text(name).font(.caption)
                                Chart(Array(values.enumerated()), id: \.offset) { offset, value in
                                    LineMark(
                                        x: .value("Step", first + offset),
                                        y: .value(name, value)
                                    )
                                }
                                .chartXScale(domain: first...(first + plot.horizon))
                            }
                        }
                    }
                    .padding()
                }
            }
        #endif
    #endif
#endif
