#if canImport(CoreGraphics)
    import CoreGraphics
    import Foundation
    import MLX

    /// Grid layout and drawing for showing several sub-environment frames as one image.
    public enum VectorFrameTiling {
        /// The rows and columns that best fit `count` frames of `frameSize` into `aspectRatio`,
        /// matching Gymnasium's vector `RecordVideo`.
        ///
        /// Only exact factorizations of `count` are considered, so every cell is filled.
        ///
        /// - Parameters:
        ///   - count: Number of frames.
        ///   - frameSize: Width and height of one frame, in pixels.
        ///   - aspectRatio: Target width-to-height ratio of the whole grid, such as `(16, 9)`.
        /// - Returns: The grid's rows and columns.
        public static func gridForAspectRatio(
            count: Int,
            frameSize: (width: Int, height: Int),
            aspectRatio: (width: Int, height: Int)
        ) -> (rows: Int, columns: Int) {
            let count = max(count, 1)
            let target = Double(aspectRatio.width) / Double(aspectRatio.height)
            var best = (rows: 1, columns: count)
            var bestDifference = Double.infinity
            var rows = 1
            while rows * rows <= count {
                if count % rows == 0 {
                    let columns = count / rows
                    let aspect =
                        Double(columns * frameSize.width) / Double(rows * frameSize.height)
                    let difference = abs(aspect - target)
                    if difference < bestDifference {
                        bestDifference = difference
                        best = (rows, columns)
                    }
                }
                rows += 1
            }
            return best
        }

        /// The rows and columns that fit `count` frames of `frameSize` into a screen of
        /// `screenSize`, matching Gymnasium's vector `HumanRendering`.
        ///
        /// The grid grows a row or a column at a time, whichever keeps the scaled frames
        /// largest, until every frame has a cell.
        public static func gridForScreen(
            count: Int,
            frameSize: (width: Int, height: Int),
            screenSize: (width: Int, height: Int)
        ) -> (rows: Int, columns: Int) {
            let widthRatio = Double(frameSize.width) / Double(screenSize.width)
            let heightRatio = Double(frameSize.height) / Double(screenSize.height)
            var rows = 1
            var columns = 1
            while rows * columns < count {
                let rowRatio = Double(rows) * heightRatio
                let columnRatio = Double(columns) * widthRatio
                if rowRatio == columnRatio {
                    rows += 1
                    columns += 1
                } else if rowRatio > columnRatio {
                    columns += 1
                } else {
                    rows += 1
                }
            }
            return (rows, columns)
        }

        /// Draws `frames` into a grid, left to right and top to bottom.
        ///
        /// Each frame is scaled to `cellSize` (the first frame's size by default). Unused
        /// cells and the area outside the grid stay black.
        ///
        /// - Parameters:
        ///   - frames: The frames, in slot order.
        ///   - rows: Grid rows.
        ///   - columns: Grid columns.
        ///   - cellSize: Size of each cell, in pixels.
        ///   - canvasSize: Size of the output image; the grid's size by default.
        /// - Returns: The tiled image, or `nil` when `frames` is empty or drawing fails.
        public static func tile(
            _ frames: [CGImage],
            rows: Int,
            columns: Int,
            cellSize: (width: Int, height: Int)? = nil,
            canvasSize: (width: Int, height: Int)? = nil
        ) -> CGImage? {
            guard let first = frames.first, rows > 0, columns > 0 else { return nil }
            let cell = cellSize ?? (first.width, first.height)
            let canvas = canvasSize ?? (cell.width * columns, cell.height * rows)
            guard canvas.width > 0, canvas.height > 0,
                let context = CGContext(
                    data: nil,
                    width: canvas.width,
                    height: canvas.height,
                    bitsPerComponent: 8,
                    bytesPerRow: 0,
                    space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                )
            else { return nil }
            context.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
            context.fill(CGRect(x: 0, y: 0, width: canvas.width, height: canvas.height))
            context.interpolationQuality = .medium
            for (index, frame) in frames.prefix(rows * columns).enumerated() {
                let row = index / columns
                let column = index % columns
                // Core Graphics puts the origin at the bottom left; row 0 is the top row.
                let rect = CGRect(
                    x: column * cell.width,
                    y: canvas.height - (row + 1) * cell.height,
                    width: cell.width,
                    height: cell.height
                )
                context.draw(frame, in: rect)
            }
            return context.makeImage()
        }
    }

    extension VectorWrappers {
        /// Shows every sub-environment of an `rgb_array` vector to a person, mirroring
        /// Gymnasium's vector `HumanRendering`.
        ///
        /// After every reset and step the sub-environment frames are tiled into one image
        /// of `screenSize` and published to ``stream``. Show it with ``FrameStreamView`` or
        /// read ``FrameStream/latestFrame``. The wrapper reports ``RenderMode/human``, and
        /// ``render()`` returns `nil` for every slot because frames are pushed instead.
        @MainActor
        public final class HumanRendering: VectorWrapper {
            public let env: any VectorEnv
            /// Receives a tiled frame after every reset and step.
            public let stream: FrameStream
            /// Size of the published image; the first sub-environment frame's size if `nil`.
            public private(set) var screenSize: (width: Int, height: Int)?
            /// The grid, chosen from the first frames.
            public private(set) var grid: (rows: Int, columns: Int)?

            /// - Parameters:
            ///   - env: Vector environment whose sub-environments use `render_mode: "rgb_array"`.
            ///   - screenSize: Size of the published image; the sub-environment frame size by default.
            ///   - stream: Destination for frames; a new stream by default.
            /// - Throws: If the render mode is not `rgb_array` or `screenSize` is not positive.
            public init(
                env: any VectorEnv,
                screenSize: (width: Int, height: Int)? = nil,
                stream: FrameStream = FrameStream()
            ) throws {
                guard env.renderMode == .rgbArray else {
                    throw GymnazoError.invalidConfiguration(
                        "HumanRendering requires render_mode \"rgb_array\", got \(env.renderMode?.rawValue ?? "nil")."
                    )
                }
                if let screenSize, screenSize.width <= 0 || screenSize.height <= 0 {
                    throw GymnazoError.invalidConfiguration(
                        "HumanRendering screenSize must be positive, got \(screenSize.width)x\(screenSize.height)."
                    )
                }
                self.env = env
                self.screenSize = screenSize
                self.stream = stream
            }

            public var renderMode: RenderMode? { .human }

            public func reset(seed: UInt64?, options: EnvOptions?) throws -> VectorResetResult {
                let result = try env.reset(seed: seed, options: options)
                try publishFrame()
                return result
            }

            public func step(_ actions: [MLXArray]) throws -> VectorStepResult {
                let result = try env.step(actions)
                try publishFrame()
                return result
            }

            public func render() throws -> [RenderOutput?] {
                Array(repeating: nil, count: numEnvs)
            }

            public func close() {
                stream.finish()
                env.close()
            }

            private func publishFrame() throws {
                let frames = try vectorFrames(from: env, wrapper: "HumanRendering")
                let frameSize = (width: frames[0].width, height: frames[0].height)
                let screen = screenSize ?? frameSize
                screenSize = screen
                let grid =
                    self.grid
                    ?? VectorFrameTiling.gridForScreen(
                        count: frames.count,
                        frameSize: frameSize,
                        screenSize: screen
                    )
                self.grid = grid
                let scale = min(
                    Double(screen.width) / Double(grid.columns * frameSize.width),
                    Double(screen.height) / Double(grid.rows * frameSize.height)
                )
                let cell = (
                    width: max(1, Int(Double(frameSize.width) * scale)),
                    height: max(1, Int(Double(frameSize.height) * scale))
                )
                guard
                    let image = VectorFrameTiling.tile(
                        frames,
                        rows: grid.rows,
                        columns: grid.columns,
                        cellSize: cell,
                        canvasSize: screen
                    )
                else {
                    throw GymnazoError.invalidState("HumanRendering could not draw the tiled frame.")
                }
                stream.publish(image)
            }
        }
    }

    /// Reads one `rgb_array` image per sub-environment.
    @MainActor
    private func vectorFrames(from env: any VectorEnv, wrapper: String) throws -> [CGImage] {
        let outputs = try env.render()
        var frames: [CGImage] = []
        frames.reserveCapacity(outputs.count)
        for output in outputs {
            guard let image = output?.image else {
                throw GymnazoError.invalidState(
                    "\(wrapper) expected an rgb_array frame from every sub-environment."
                )
            }
            frames.append(image)
        }
        guard !frames.isEmpty else {
            throw GymnazoError.invalidState("\(wrapper) received no frames.")
        }
        return frames
    }

    #if canImport(AVFoundation) && canImport(ImageIO)
        extension VectorWrappers {
            /// Records the sub-environments of an `rgb_array` vector to video files, mirroring
            /// Gymnasium's vector `RecordVideo`.
            ///
            /// Every captured frame tiles all sub-environment frames (or only the first, with
            /// `recordFirstOnly`) into one grid whose shape is as close as possible to
            /// `videoAspectRatio`. Episodes are counted on the first sub-environment, as in
            /// Gymnasium. Files are named `{namePrefix}-episode-{n}` when an episode trigger starts
            /// a recording and `{namePrefix}-step-{n}` when a step trigger does. With no trigger,
            /// ``cappedCubicVideoSchedule(_:)`` selects episodes 0, 1, 8, 27, … and every 1000th
            /// episode after 1000.
            ///
            /// Under ``AutoresetMode/sameStep`` the first sub-environment's final frame is never
            /// rendered, so it is missing from the video. A recording with `videoLength == 0`
            /// covers the whole episode and is written when the next one starts or when the
            /// wrapper is closed, so call ``close()`` when you are done.
            ///
            /// ```swift
            /// let envs = try await Gymnazo.makeVec(
            ///     "CartPole-v1", numEnvs: 4, options: ["render_mode": "rgb_array"]
            /// ).recordingVideo(to: videosURL, episodeTrigger: { $0 % 5 == 0 })
            /// ```
            @MainActor
            public final class RecordVideo: VectorWrapper {
                public let env: any VectorEnv

                /// Folder that receives the video files.
                public let videoFolder: URL
                /// Frame rate written into the files.
                public let fps: Int
                /// The container format of the files.
                public let format: VideoFormat
                /// The prefix of each file name.
                public let namePrefix: String
                /// Frames per recording; `0` records until the episode ends.
                public let videoLength: Int
                /// Width-to-height ratio the grid of sub-environment frames aims for.
                public let videoAspectRatio: (width: Int, height: Int)
                /// Whether only the first sub-environment is recorded.
                public let recordFirstOnly: Bool

                /// Whether frames are currently being captured.
                public private(set) var recording = false
                /// Every file finished so far, in order.
                public private(set) var recordedFiles: [URL] = []
                /// Index of the first sub-environment's current episode; `-1` before the first reset.
                public private(set) var episodeID = -1
                /// Index of the last vector step; `-1` before the first step.
                public private(set) var stepID = -1
                /// The grid, chosen from the first captured frames.
                public private(set) var grid: (rows: Int, columns: Int)?

                private let episodeTrigger: ((Int) -> Bool)?
                private let stepTrigger: ((Int) -> Bool)?
                private var writer: (any VideoWriter)?
                private var hasAutoreset = false

                /// Creates a vector video-recording wrapper.
                ///
                /// - Parameters:
                ///   - env: Vector environment whose sub-environments use `render_mode: "rgb_array"`.
                ///   - videoFolder: Folder for the video files; created if needed.
                ///   - videoAspectRatio: Target width-to-height ratio of the frame grid.
                ///   - recordFirstOnly: Record only the first sub-environment.
                ///   - episodeTrigger: Called with each episode index; `true` starts a recording.
                ///   - stepTrigger: Called with each vector step index; `true` starts a recording.
                ///   - videoLength: Frames per recording, or `0` for whole episodes.
                ///   - namePrefix: File name prefix.
                ///   - fps: Frame rate; defaults to the spec's `renderFPS`, or 30.
                ///   - format: ``VideoFormat/mp4`` (default) or ``VideoFormat/gif``.
                /// - Throws: If the render mode is not `rgb_array`, or a size or count is invalid.
                public init(
                    env: any VectorEnv,
                    videoFolder: URL,
                    videoAspectRatio: (width: Int, height: Int) = (1, 1),
                    recordFirstOnly: Bool = false,
                    episodeTrigger: ((Int) -> Bool)? = nil,
                    stepTrigger: ((Int) -> Bool)? = nil,
                    videoLength: Int = 0,
                    namePrefix: String = "rl-video",
                    fps: Int? = nil,
                    format: VideoFormat = .mp4
                ) throws {
                    guard env.renderMode == .rgbArray else {
                        throw GymnazoError.invalidConfiguration(
                            "RecordVideo requires render_mode \"rgb_array\", got \(env.renderMode?.rawValue ?? "nil")."
                        )
                    }
                    guard videoLength >= 0 else {
                        throw GymnazoError.invalidConfiguration(
                            "videoLength must be >= 0, got \(videoLength).")
                    }
                    guard videoAspectRatio.width > 0, videoAspectRatio.height > 0 else {
                        throw GymnazoError.invalidConfiguration(
                            "videoAspectRatio must be positive, got \(videoAspectRatio.width):\(videoAspectRatio.height)."
                        )
                    }
                    let resolvedFPS = fps ?? env.spec?.metadata.renderFPS ?? 30
                    guard resolvedFPS > 0 else {
                        throw GymnazoError.invalidConfiguration(
                            "Video fps must be positive, got \(resolvedFPS).")
                    }
                    self.env = env
                    self.videoFolder = videoFolder
                    self.videoAspectRatio = videoAspectRatio
                    self.recordFirstOnly = recordFirstOnly
                    self.episodeTrigger = resolvedEpisodeTrigger(
                        episodeTrigger, stepTrigger: stepTrigger)
                    self.stepTrigger = stepTrigger
                    self.videoLength = videoLength
                    self.namePrefix = namePrefix
                    self.fps = resolvedFPS
                    self.format = format
                }

                public func reset(seed: UInt64?, options: EnvOptions?) throws -> VectorResetResult {
                    try startEpisode()
                    let result = try env.reset(seed: seed, options: options)
                    hasAutoreset = false
                    try captureIfRecording()
                    return result
                }

                public func step(_ actions: [MLXArray]) throws -> VectorStepResult {
                    let result = try env.step(actions)
                    stepID += 1

                    let firstDone =
                        result.terminations[0].item(Bool.self)
                        || result.truncations[0].item(Bool.self)
                    switch env.autoresetMode {
                    case .nextStep:
                        if hasAutoreset {
                            try startEpisode()
                        }
                        hasAutoreset = firstDone
                    case .sameStep:
                        if firstDone {
                            try startEpisode()
                        }
                    case .disabled:
                        break
                    }

                    if let stepTrigger, stepTrigger(stepID) {
                        try startRecording(name: "\(namePrefix)-step-\(stepID)")
                    }
                    try captureIfRecording()
                    return result
                }

                /// Finishes any open recording and closes the wrapped vector.
                public func close() {
                    try? stopRecording()
                    env.close()
                }

                /// Starts a recording now, finishing any recording in progress first.
                public func startRecording(name: String) throws {
                    if recording {
                        try stopRecording()
                    }
                    let url = videoFolder.appending(path: "\(name).\(format.fileExtension)")
                    writer = try makeVideoWriter(url: url, format: format, fps: fps)
                    recording = true
                }

                /// Finishes the current recording, if any, and writes its file.
                public func stopRecording() throws {
                    guard recording, let writer else { return }
                    recording = false
                    self.writer = nil
                    let hadFrames = writer.frameCount > 0
                    try writer.finish()
                    if hadFrames {
                        recordedFiles.append(writer.url)
                    }
                }

                private func startEpisode() throws {
                    episodeID += 1
                    if recording && videoLength == 0 {
                        try stopRecording()
                    }
                    if let episodeTrigger, episodeTrigger(episodeID) {
                        try startRecording(name: "\(namePrefix)-episode-\(episodeID)")
                    }
                }

                private func captureIfRecording() throws {
                    guard recording else { return }
                    var frames = try vectorFrames(from: env, wrapper: "RecordVideo")
                    if recordFirstOnly {
                        frames = [frames[0]]
                    }
                    let grid =
                        self.grid
                        ?? VectorFrameTiling.gridForAspectRatio(
                            count: frames.count,
                            frameSize: (frames[0].width, frames[0].height),
                            aspectRatio: videoAspectRatio
                        )
                    self.grid = grid
                    guard
                        let frame = VectorFrameTiling.tile(
                            frames, rows: grid.rows, columns: grid.columns)
                    else {
                        throw GymnazoError.invalidState("RecordVideo could not draw the tiled frame.")
                    }
                    try writer?.append(frame)
                    if videoLength > 0, (writer?.frameCount ?? 0) >= videoLength {
                        try stopRecording()
                    }
                }
            }
        }

        extension VectorEnv {
            /// Records the sub-environments to video files. See ``VectorWrappers/RecordVideo``.
            public func recordingVideo(
                to videoFolder: URL,
                videoAspectRatio: (width: Int, height: Int) = (1, 1),
                recordFirstOnly: Bool = false,
                episodeTrigger: ((Int) -> Bool)? = nil,
                stepTrigger: ((Int) -> Bool)? = nil,
                videoLength: Int = 0,
                namePrefix: String = "rl-video",
                fps: Int? = nil,
                format: VideoFormat = .mp4
            ) throws -> VectorWrappers.RecordVideo {
                try VectorWrappers.RecordVideo(
                    env: self,
                    videoFolder: videoFolder,
                    videoAspectRatio: videoAspectRatio,
                    recordFirstOnly: recordFirstOnly,
                    episodeTrigger: episodeTrigger,
                    stepTrigger: stepTrigger,
                    videoLength: videoLength,
                    namePrefix: namePrefix,
                    fps: fps,
                    format: format
                )
            }
        }
    #endif

    extension VectorEnv {
        /// Shows the sub-environments as one tiled image. See ``VectorWrappers/HumanRendering``.
        public func humanRendered(
            screenSize: (width: Int, height: Int)? = nil,
            stream: FrameStream = FrameStream()
        ) throws -> VectorWrappers.HumanRendering {
            try VectorWrappers.HumanRendering(env: self, screenSize: screenSize, stream: stream)
        }
    }
#endif
