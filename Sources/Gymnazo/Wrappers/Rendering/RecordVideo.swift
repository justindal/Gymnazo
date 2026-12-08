#if canImport(CoreGraphics) && canImport(AVFoundation) && canImport(ImageIO)
    import CoreGraphics
    import Foundation
    import MLX

    /// Records `rgb_array` frames of selected episodes or step ranges to video files,
    /// mirroring Gymnasium's `RecordVideo`.
    ///
    /// The wrapped environment must use ``RenderMode/rgbArray``. Files are named
    /// `{namePrefix}-episode-{n}` when an episode trigger starts a recording and
    /// `{namePrefix}-step-{n}` when a step trigger does. With no trigger,
    /// ``cappedCubicVideoSchedule(_:)`` selects episodes 0, 1, 8, 27, … and every
    /// 1000th episode after 1000.
    ///
    /// A recording with `videoLength == 0` covers the whole episode and is written when
    /// the next episode starts or when the wrapper is closed, so call ``close()`` when
    /// you are done.
    ///
    /// ```swift
    /// var env = try await Gymnazo.make("CartPole", options: ["render_mode": "rgb_array"])
    ///     .recordingVideo(to: videosURL, episodeTrigger: { $0 % 10 == 0 })
    /// ```
    public final class RecordVideo: Wrapper {
        public var env: any Env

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

        /// Whether frames are currently being captured.
        public private(set) var recording = false
        /// Every file finished so far, in order.
        public private(set) var recordedFiles: [URL] = []
        /// Index of the current episode; `-1` before the first reset.
        public private(set) var episodeID = -1
        /// Index of the last step; `-1` before the first step.
        public private(set) var stepID = -1

        private let episodeTrigger: ((Int) -> Bool)?
        private let stepTrigger: ((Int) -> Bool)?
        private var writer: (any VideoWriter)?

        /// Creates a video-recording wrapper.
        ///
        /// - Parameters:
        ///   - env: Environment created with `render_mode: "rgb_array"`.
        ///   - videoFolder: Folder for the video files; created if needed.
        ///   - episodeTrigger: Called with each episode index; `true` starts a recording.
        ///   - stepTrigger: Called with each global step index; `true` starts a recording.
        ///   - videoLength: Frames per recording, or `0` for whole episodes.
        ///   - namePrefix: File name prefix.
        ///   - fps: Frame rate; defaults to the spec's `renderFPS`, or 30.
        ///   - format: ``VideoFormat/mp4`` (default) or ``VideoFormat/gif``.
        /// - Throws: If the render mode is not `rgb_array` or `videoLength` is negative.
        public init(
            env: any Env,
            videoFolder: URL,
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
                throw GymnazoError.invalidConfiguration("videoLength must be >= 0, got \(videoLength).")
            }
            let resolvedFPS = fps ?? env.spec?.metadata.renderFPS ?? 30
            guard resolvedFPS > 0 else {
                throw GymnazoError.invalidConfiguration("Video fps must be positive, got \(resolvedFPS).")
            }
            self.env = env
            self.videoFolder = videoFolder
            self.episodeTrigger = resolvedEpisodeTrigger(episodeTrigger, stepTrigger: stepTrigger)
            self.stepTrigger = stepTrigger
            self.videoLength = videoLength
            self.namePrefix = namePrefix
            self.fps = resolvedFPS
            self.format = format
        }

        deinit {
            try? writer?.finish()
        }

        public func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
            let result = try env.reset(seed: seed, options: options)
            episodeID += 1
            if recording && videoLength == 0 {
                try stopRecording()
            }
            if let episodeTrigger, episodeTrigger(episodeID) {
                try startRecording(name: "\(namePrefix)-episode-\(episodeID)")
            }
            if recording {
                try captureFrame()
                if videoLength > 0, (writer?.frameCount ?? 0) >= videoLength {
                    try stopRecording()
                }
            }
            return result
        }

        public func step(_ action: MLXArray) throws -> Step {
            let result = try env.step(action)
            stepID += 1
            if let stepTrigger, stepTrigger(stepID) {
                try startRecording(name: "\(namePrefix)-step-\(stepID)")
            }
            if recording {
                try captureFrame()
                if videoLength > 0, (writer?.frameCount ?? 0) >= videoLength {
                    try stopRecording()
                }
            }
            return result
        }

        /// Finishes any open recording and closes the wrapped environment.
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

        private func captureFrame() throws {
            guard let frame = try env.render()?.image else {
                throw GymnazoError.invalidState(
                    "RecordVideo expected an rgb_array frame from render()."
                )
            }
            try writer?.append(frame)
        }
    }

    extension Env {
        /// Wraps the environment with ``RecordVideo``.
        public func recordingVideo(
            to videoFolder: URL,
            episodeTrigger: ((Int) -> Bool)? = nil,
            stepTrigger: ((Int) -> Bool)? = nil,
            videoLength: Int = 0,
            namePrefix: String = "rl-video",
            fps: Int? = nil,
            format: VideoFormat = .mp4
        ) throws -> RecordVideo {
            try RecordVideo(
                env: self,
                videoFolder: videoFolder,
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
