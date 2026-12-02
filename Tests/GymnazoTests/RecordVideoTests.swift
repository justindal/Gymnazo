import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import MLX
import Testing

@testable import Gymnazo

@Suite("RecordVideo and save_video", .serialized)
struct RecordVideoTests {
    private func temporaryFolder() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appending(path: "gymnazo-video-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func names(in folder: URL) throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: folder.path).sorted()
    }

    private func mp4FrameCount(_ url: URL) async throws -> Int {
        let asset = AVURLAsset(url: url)
        let track = try #require(try await asset.loadTracks(withMediaType: .video).first)
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        reader.add(output)
        reader.startReading()
        var count = 0
        while let sample = output.copyNextSampleBuffer() {
            if CMSampleBufferGetNumSamples(sample) > 0 { count += 1 }
        }
        return count
    }

    private func gifFrameCount(_ url: URL) throws -> Int {
        let source = try #require(CGImageSourceCreateWithURL(url as CFURL, nil))
        return CGImageSourceGetCount(source)
    }

    @Test
    func cappedCubicScheduleMatchesGymnasium() {
        let selected = (0..<3001).filter(cappedCubicVideoSchedule)
        #expect(selected == [0, 1, 8, 27, 64, 125, 216, 343, 512, 729, 1000, 2000, 3000])
    }

    @Test
    @MainActor
    func recordsWholeEpisodesAsMP4() async throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }

        var env = try CartPole(renderMode: .rgbArray)
            .recordingVideo(to: folder, episodeTrigger: { _ in true }, fps: 50)
        _ = try env.reset(seed: 1)
        for _ in 0..<9 {
            _ = try env.step(MLXArray(Int32(1)))
        }
        #expect(env.recording)
        _ = try env.reset(seed: 2)
        #expect(env.recordedFiles.map(\.lastPathComponent) == ["rl-video-episode-0.mp4"])
        env.close()

        #expect(try names(in: folder) == ["rl-video-episode-0.mp4", "rl-video-episode-1.mp4"])
        let frames = try await mp4FrameCount(folder.appending(path: "rl-video-episode-0.mp4"))
        #expect(frames == 10)
    }

    @Test
    @MainActor
    func stepTriggerAndVideoLengthProduceFixedClipsAsGIF() throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }

        var env = try RecordVideo(
            env: try MountainCar(renderMode: .rgbArray),
            videoFolder: folder,
            stepTrigger: { $0 % 10 == 0 },
            videoLength: 4,
            namePrefix: "clip",
            format: .gif
        )
        _ = try env.reset(seed: 0)
        for _ in 0..<15 {
            _ = try env.step(MLXArray(Int32(2)))
        }
        env.close()

        #expect(try names(in: folder) == ["clip-step-0.gif", "clip-step-10.gif"])
        #expect(try gifFrameCount(folder.appending(path: "clip-step-0.gif")) == 4)
        #expect(try gifFrameCount(folder.appending(path: "clip-step-10.gif")) == 4)
    }

    @Test
    @MainActor
    func defaultScheduleSkipsUnselectedEpisodes() throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }

        var env = try RecordVideo(env: CartPole(renderMode: .rgbArray), videoFolder: folder, format: .gif)
        for episode in 0..<3 {
            _ = try env.reset(seed: UInt64(episode))
            _ = try env.step(MLXArray(Int32(0)))
        }
        env.close()
        #expect(try names(in: folder) == ["rl-video-episode-0.gif", "rl-video-episode-1.gif"])
    }

    @Test
    func requiresRGBArrayRenderMode() {
        #expect(throws: GymnazoError.self) {
            _ = try RecordVideo(env: CartPole(), videoFolder: FileManager.default.temporaryDirectory)
        }
        #expect(throws: GymnazoError.self) {
            _ = try RecordVideo(
                env: CartPole(renderMode: .human),
                videoFolder: FileManager.default.temporaryDirectory
            )
        }
    }

    @Test
    func saveVideoWritesEpisodeAndStepClips() throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }

        var env = CartPole(renderMode: .rgbArray)
        _ = try env.reset(seed: 4)
        var frames: [CGImage] = []
        for _ in 0..<6 {
            frames.append(try #require(try env.render()?.image))
            _ = try env.step(MLXArray(Int32(1)))
        }

        let written = try saveVideo(
            frames: frames,
            videoFolder: folder,
            fps: 10,
            format: .gif,
            episodeTrigger: { _ in true },
            stepTrigger: { $0 == 12 },
            videoLength: 3,
            episodeIndex: 5,
            stepStartingIndex: 10
        )
        #expect(written.map(\.lastPathComponent) == ["rl-video-episode-5.gif", "rl-video-step-12.gif"])
        #expect(try gifFrameCount(written[0]) == 3)
        #expect(try gifFrameCount(written[1]) == 3)
    }
}
