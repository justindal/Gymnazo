#if canImport(CoreGraphics) && canImport(AVFoundation) && canImport(ImageIO)
    import AVFoundation
    import CoreGraphics
    import CoreVideo
    import Foundation
    import ImageIO
    import UniformTypeIdentifiers

    /// The container written by ``RecordVideo`` and ``saveVideo(frames:videoFolder:fps:format:episodeTrigger:stepTrigger:videoLength:namePrefix:episodeIndex:stepStartingIndex:)``.
    public enum VideoFormat: String, Sendable, Codable, CaseIterable {
        /// H.264 in an MP4 container, written with AVFoundation.
        case mp4
        /// An animated GIF, written with ImageIO.
        case gif

        /// The file name extension for the format.
        public var fileExtension: String { rawValue }
    }

    /// Writes a sequence of frames to a single video file.
    public protocol VideoWriter: AnyObject {
        /// Destination of the finished file.
        var url: URL { get }
        /// Number of frames appended so far.
        var frameCount: Int { get }
        /// Appends one frame. Every frame must have the size of the first.
        func append(_ frame: CGImage) throws
        /// Finalizes the file. Writers produce no file when no frame was appended.
        func finish() throws
    }

    /// Creates a writer for `format`, replacing any file already at `url`.
    public func makeVideoWriter(url: URL, format: VideoFormat, fps: Int) throws -> any VideoWriter {
        guard fps > 0 else {
            throw GymnazoError.invalidConfiguration("Video fps must be positive, got \(fps).")
        }
        switch format {
        case .mp4: return MP4VideoWriter(url: url, fps: fps)
        case .gif: return GIFVideoWriter(url: url, fps: fps)
        }
    }

    // MARK: - MP4

    /// Encodes frames as H.264 with constant frame timing.
    public final class MP4VideoWriter: VideoWriter {
        public let url: URL
        public private(set) var frameCount = 0
        private let fps: Int32
        private var writer: AVAssetWriter?
        private var input: AVAssetWriterInput?
        private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
        private var size: (width: Int, height: Int) = (0, 0)
        private var finished = false

        /// Creates a writer for an MP4 file at `url`.
        public init(url: URL, fps: Int) {
            self.url = url
            self.fps = Int32(fps)
        }

        public func append(_ frame: CGImage) throws {
            guard !finished else {
                throw GymnazoError.invalidState("Cannot append to a finished video.")
            }
            if writer == nil {
                try start(width: frame.width, height: frame.height)
            }
            guard let writer, let input, let adaptor else { return }

            let deadline = Date().addingTimeInterval(10)
            while !input.isReadyForMoreMediaData {
                guard writer.status == .writing, Date() < deadline else {
                    throw GymnazoError.operationFailed(
                        "Video encoder stalled: \(writer.error?.localizedDescription ?? "timed out")."
                    )
                }
                Thread.sleep(forTimeInterval: 0.001)
            }

            let buffer = try pixelBuffer(for: frame, pool: adaptor.pixelBufferPool)
            let time = CMTime(value: CMTimeValue(frameCount), timescale: fps)
            guard adaptor.append(buffer, withPresentationTime: time) else {
                throw GymnazoError.operationFailed(
                    "Failed to append video frame: \(writer.error?.localizedDescription ?? "unknown error")."
                )
            }
            frameCount += 1
        }

        public func finish() throws {
            guard !finished else { return }
            finished = true
            guard let writer, let input else { return }
            input.markAsFinished()
            writer.endSession(atSourceTime: CMTime(value: CMTimeValue(frameCount), timescale: fps))
            let done = DispatchSemaphore(value: 0)
            writer.finishWriting { done.signal() }
            done.wait()
            guard writer.status == .completed else {
                throw GymnazoError.operationFailed(
                    "Failed to finish video: \(writer.error?.localizedDescription ?? "unknown error")."
                )
            }
        }

        private func start(width: Int, height: Int) throws {
            // H.264 requires even dimensions; odd frames are scaled down by one pixel.
            let evenWidth = max(2, width - width % 2)
            let evenHeight = max(2, height - height % 2)
            size = (evenWidth, evenHeight)

            try prepareDestination(url)
            let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
            let input = AVAssetWriterInput(
                mediaType: .video,
                outputSettings: [
                    AVVideoCodecKey: AVVideoCodecType.h264,
                    AVVideoWidthKey: evenWidth,
                    AVVideoHeightKey: evenHeight,
                ]
            )
            input.expectsMediaDataInRealTime = false
            let adaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: input,
                sourcePixelBufferAttributes: [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                    kCVPixelBufferWidthKey as String: evenWidth,
                    kCVPixelBufferHeightKey as String: evenHeight,
                ]
            )
            guard writer.canAdd(input) else {
                throw GymnazoError.operationFailed("Cannot add a video track to \(url.lastPathComponent).")
            }
            writer.add(input)
            guard writer.startWriting() else {
                throw GymnazoError.operationFailed(
                    "Failed to start video: \(writer.error?.localizedDescription ?? "unknown error")."
                )
            }
            writer.startSession(atSourceTime: .zero)
            self.writer = writer
            self.input = input
            self.adaptor = adaptor
        }

        private func pixelBuffer(for frame: CGImage, pool: CVPixelBufferPool?) throws -> CVPixelBuffer {
            var created: CVPixelBuffer?
            if let pool {
                CVPixelBufferPoolCreatePixelBuffer(nil, pool, &created)
            }
            if created == nil {
                CVPixelBufferCreate(
                    nil,
                    size.width,
                    size.height,
                    kCVPixelFormatType_32BGRA,
                    nil,
                    &created
                )
            }
            guard let buffer = created else {
                throw GymnazoError.operationFailed("Could not allocate a video pixel buffer.")
            }

            CVPixelBufferLockBaseAddress(buffer, [])
            defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
            guard
                let context = CGContext(
                    data: CVPixelBufferGetBaseAddress(buffer),
                    width: size.width,
                    height: size.height,
                    bitsPerComponent: 8,
                    bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                    space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                        | CGBitmapInfo.byteOrder32Little.rawValue
                )
            else {
                throw GymnazoError.operationFailed("Could not draw a video frame.")
            }
            context.setFillColor(CGColor(gray: 0, alpha: 1))
            context.fill(CGRect(x: 0, y: 0, width: size.width, height: size.height))
            context.interpolationQuality = .high
            context.draw(frame, in: CGRect(x: 0, y: 0, width: size.width, height: size.height))
            return buffer
        }
    }

    // MARK: - GIF

    /// Writes frames as a looping animated GIF.
    public final class GIFVideoWriter: VideoWriter {
        public let url: URL
        public var frameCount: Int { frames.count }
        private let fps: Int
        private var frames: [CGImage] = []
        private var finished = false

        /// Creates a writer for a GIF file at `url`.
        public init(url: URL, fps: Int) {
            self.url = url
            self.fps = fps
        }

        public func append(_ frame: CGImage) throws {
            guard !finished else {
                throw GymnazoError.invalidState("Cannot append to a finished video.")
            }
            frames.append(frame)
        }

        public func finish() throws {
            guard !finished else { return }
            finished = true
            guard !frames.isEmpty else { return }
            try prepareDestination(url)
            guard
                let destination = CGImageDestinationCreateWithURL(
                    url as CFURL,
                    UTType.gif.identifier as CFString,
                    frames.count,
                    nil
                )
            else {
                throw GymnazoError.operationFailed("Could not create \(url.lastPathComponent).")
            }
            let fileProperties: [CFString: Any] = [
                kCGImagePropertyGIFDictionary: [kCGImagePropertyGIFLoopCount: 0]
            ]
            CGImageDestinationSetProperties(destination, fileProperties as CFDictionary)
            let delay = 1.0 / Double(fps)
            let frameProperties: [CFString: Any] = [
                kCGImagePropertyGIFDictionary: [
                    kCGImagePropertyGIFDelayTime: delay,
                    kCGImagePropertyGIFUnclampedDelayTime: delay,
                ]
            ]
            for frame in frames {
                CGImageDestinationAddImage(destination, frame, frameProperties as CFDictionary)
            }
            frames.removeAll()
            guard CGImageDestinationFinalize(destination) else {
                throw GymnazoError.operationFailed("Failed to write \(url.lastPathComponent).")
            }
        }
    }

    private func prepareDestination(_ url: URL) throws {
        let manager = FileManager.default
        try manager.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        if manager.fileExists(atPath: url.path) {
            try manager.removeItem(at: url)
        }
    }

    // MARK: - Schedules and save_video

    /// Gymnasium's default episode trigger: episodes 0, 1, 8, 27, …, 729, then every 1000th.
    public func cappedCubicVideoSchedule(_ episode: Int) -> Bool {
        guard episode >= 0 else { return false }
        if episode < 1000 {
            let root = Int(pow(Double(episode), 1.0 / 3.0).rounded())
            return root * root * root == episode
        }
        return episode % 1000 == 0
    }

    /// Gymnasium's trigger defaulting: with neither trigger given, record on the capped cubic schedule.
    func resolvedEpisodeTrigger(
        _ episodeTrigger: ((Int) -> Bool)?,
        stepTrigger: ((Int) -> Bool)?
    ) -> ((Int) -> Bool)? {
        if let episodeTrigger { return episodeTrigger }
        guard stepTrigger == nil else { return nil }
        return { episode in cappedCubicVideoSchedule(episode) }
    }

    /// Saves frames as one or more videos, mirroring `gymnasium.utils.save_video.save_video`.
    ///
    /// With no trigger, ``cappedCubicVideoSchedule(_:)`` decides whether the episode is saved.
    /// An episode trigger saves every frame as `{namePrefix}-episode-{episodeIndex}`.
    /// A step trigger saves a clip of `videoLength` frames (or the rest of the episode)
    /// starting at each triggered step, as `{namePrefix}-step-{step}`.
    ///
    /// - Returns: The files written.
    @discardableResult
    public func saveVideo(
        frames: [CGImage],
        videoFolder: URL,
        fps: Int = 30,
        format: VideoFormat = .mp4,
        episodeTrigger: ((Int) -> Bool)? = nil,
        stepTrigger: ((Int) -> Bool)? = nil,
        videoLength: Int? = nil,
        namePrefix: String = "rl-video",
        episodeIndex: Int = 0,
        stepStartingIndex: Int = 0
    ) throws -> [URL] {
        guard !frames.isEmpty else { return [] }
        let episodeTrigger = resolvedEpisodeTrigger(episodeTrigger, stepTrigger: stepTrigger)
        var written: [URL] = []

        func write(_ clip: ArraySlice<CGImage>, name: String) throws {
            let url = videoFolder.appending(path: "\(name).\(format.fileExtension)")
            let writer = try makeVideoWriter(url: url, format: format, fps: fps)
            for frame in clip {
                try writer.append(frame)
            }
            try writer.finish()
            written.append(url)
        }

        if let episodeTrigger, episodeTrigger(episodeIndex) {
            let end = videoLength.map { min($0, frames.count) } ?? frames.count
            try write(frames[0..<end], name: "\(namePrefix)-episode-\(episodeIndex)")
        }
        if let stepTrigger {
            for offset in frames.indices {
                let step = stepStartingIndex + offset
                guard stepTrigger(step) else { continue }
                let end = videoLength.map { min(offset + $0, frames.count) } ?? frames.count
                try write(frames[offset..<end], name: "\(namePrefix)-step-\(step)")
            }
        }
        return written
    }
#endif
