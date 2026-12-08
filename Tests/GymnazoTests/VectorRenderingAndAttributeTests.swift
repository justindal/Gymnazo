import AVFoundation
import CoreGraphics
import Foundation
import MLX
import Testing

@testable import Gymnazo

@Suite("Vector rendering, recording and attributes", .serialized)
struct VectorRenderingAndAttributeTests {
    @MainActor
    private func cartPoles(_ count: Int, renderMode: RenderMode? = .rgbArray) throws -> SyncVectorEnv {
        let envs: [any Env] = try (0..<count).map { _ in
            try TimeLimit(env: CartPole(renderMode: renderMode), maxEpisodeSteps: 500)
        }
        return try SyncVectorEnv(envs: envs)
    }

    private func temporaryFolder() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appending(path: "gymnazo-vector-video-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func videoSize(_ url: URL) async throws -> CGSize {
        let asset = AVURLAsset(url: url)
        let track = try #require(try await asset.loadTracks(withMediaType: .video).first)
        return try await track.load(.naturalSize)
    }

    private func pixel(_ image: CGImage, x: Int, y: Int) throws -> [Int] {
        let pixels = try #require(image.toMLXArray())
        return (0..<3).map { pixels[y, x, $0].item(Int.self) }
    }

    private func solidImage(width: Int, height: Int, rgb: (CGFloat, CGFloat, CGFloat)) -> CGImage {
        let context = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(CGColor(red: rgb.0, green: rgb.1, blue: rgb.2, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        return context.makeImage()!
    }

    // MARK: render

    @Test
    @MainActor
    func renderReturnsOneFramePerSubEnvironment() throws {
        let envs = try cartPoles(3)
        _ = try envs.reset(seed: 1)
        let frames = try envs.render()
        #expect(frames.count == 3)
        for frame in frames {
            let image = try #require(frame?.image)
            #expect(image.width == 600 && image.height == 400)
        }
        envs.close()
        #expect(throws: GymnazoError.self) { try envs.render() }
    }

    @Test
    @MainActor
    func renderWithoutRenderModeReturnsNilFrames() throws {
        let envs = try cartPoles(2, renderMode: nil)
        _ = try envs.reset(seed: 1)
        let frames = try envs.render()
        #expect(frames.count == 2)
        #expect(frames.allSatisfy { $0 == nil })
    }

    @Test
    @MainActor
    func renderAndCallPassThroughWrappersAndAsyncVectorEnv() throws {
        let envs = try AsyncVectorEnv(envs: [CartPole(renderMode: .rgbArray), CartPole(renderMode: .rgbArray)])
            .rewardsClipped(min: -1, max: 1)
        _ = try envs.reset(seed: 3)
        #expect(try envs.render().count == 2)
        #expect(try envs.call { $0.renderMode } == [.rgbArray, .rgbArray])
    }

    // MARK: call / getAttr / setAttr

    @Test
    @MainActor
    func callRunsOnEverySubEnvironmentAndKeepsChanges() throws {
        let envs = try cartPoles(3)
        let observations = try envs.call { env in try env.reset(seed: 11, options: nil).obs }
        #expect(observations.count == 3)
        #expect(MLX.allClose(observations[0], observations[1]).item(Bool.self))

        _ = try envs.call { env in env.renderMode = nil }
        #expect(try envs.getAttr { $0.renderMode } == [nil, nil, nil])
    }

    @Test
    @MainActor
    func getAttrAndSetAttrFindTheTypeThroughTheWrapperStack() throws {
        let envs = try cartPoles(3)
        _ = try envs.reset(seed: 5)

        #expect(try envs.getAttr(\CartPole.x_threshold) == [2.4, 2.4, 2.4])

        let states: [[Float]?] = [[0, 0, 0.01, 0], [0.5, 0, -0.01, 0], [-0.5, 0, 0, 0]]
        try envs.setAttr(\CartPole.state, values: states)
        #expect(try envs.getAttr(\CartPole.state) == states)

        let result = try envs.step([MLXArray(Int32(1)), MLXArray(Int32(1)), MLXArray(Int32(1))])
        let x = result.observations[0..., 0].asArray(Float.self)
        #expect(abs(x[0] - 0) < 0.01 && abs(x[1] - 0.5) < 0.01 && abs(x[2] + 0.5) < 0.01)

        try envs.setAttr(\CartPole.steps_beyond_terminated, 3)
        #expect(try envs.getAttr(\CartPole.steps_beyond_terminated) == [3, 3, 3])
    }

    @Test
    @MainActor
    func setAttrRejectsWrongCountsAndMissingTypes() throws {
        let envs = try cartPoles(2)
        #expect(throws: GymnazoError.self) {
            try envs.setAttr(\CartPole.state, values: [nil])
        }
        #expect(throws: GymnazoError.self) {
            try envs.getAttr(\Pendulum.renderMode)
        }
        #expect(throws: GymnazoError.self) {
            try envs.setAttr(\Pendulum.renderMode, .rgbArray)
        }
    }

    // MARK: tiling

    @Test
    func aspectRatioGridMatchesGymnasium() {
        let square = VectorFrameTiling.gridForAspectRatio(
            count: 4, frameSize: (600, 400), aspectRatio: (1, 1))
        #expect(square.rows == 2 && square.columns == 2)
        let wide = VectorFrameTiling.gridForAspectRatio(
            count: 6, frameSize: (100, 100), aspectRatio: (16, 9))
        #expect(wide.rows == 2 && wide.columns == 3)
        let prime = VectorFrameTiling.gridForAspectRatio(
            count: 5, frameSize: (100, 100), aspectRatio: (1, 1))
        #expect(prime.rows == 1 && prime.columns == 5)
    }

    @Test
    func screenGridMatchesGymnasium() {
        let grid = VectorFrameTiling.gridForScreen(
            count: 5, frameSize: (600, 400), screenSize: (600, 400))
        // Equal frame and screen ratios grow rows and columns together: 1x1, 2x2, 3x3.
        #expect(grid.rows == 3 && grid.columns == 3)
        let wide = VectorFrameTiling.gridForScreen(
            count: 3, frameSize: (100, 100), screenSize: (400, 100))
        #expect(wide.rows == 1 && wide.columns == 3)
        let one = VectorFrameTiling.gridForScreen(
            count: 1, frameSize: (600, 400), screenSize: (600, 400))
        #expect(one.rows == 1 && one.columns == 1)
    }

    @Test
    func tilePlacesFramesLeftToRightTopToBottom() throws {
        let red = solidImage(width: 4, height: 2, rgb: (1, 0, 0))
        let green = solidImage(width: 4, height: 2, rgb: (0, 1, 0))
        let blue = solidImage(width: 4, height: 2, rgb: (0, 0, 1))
        let image = try #require(VectorFrameTiling.tile([red, green, blue], rows: 2, columns: 2))
        #expect(image.width == 8 && image.height == 4)
        let topLeft = try pixel(image, x: 1, y: 0)
        let topRight = try pixel(image, x: 5, y: 1)
        let bottomLeft = try pixel(image, x: 1, y: 3)
        let bottomRight = try pixel(image, x: 5, y: 3)
        // Color conversion can shift channels slightly, so check which channel dominates.
        func dominant(_ rgb: [Int]) -> Int? {
            guard let top = rgb.max(), top > 200 else { return nil }
            return rgb.firstIndex(of: top)
        }
        #expect(dominant(topLeft) == 0)
        #expect(dominant(topRight) == 1)
        #expect(dominant(bottomLeft) == 2)
        #expect(bottomRight.allSatisfy { $0 < 20 })
    }

    // MARK: HumanRendering

    @Test
    @MainActor
    func humanRenderingPublishesOneTiledFrameOfScreenSize() throws {
        let stream = FrameStream()
        let envs = try cartPoles(4).humanRendered(stream: stream)
        #expect(envs.renderMode == .human)
        _ = try envs.reset(seed: 2)
        _ = try envs.step(Array(repeating: MLXArray(Int32(0)), count: 4))
        #expect(stream.frameCount == 2)
        let frame = try #require(stream.latestFrame)
        #expect(frame.width == 600 && frame.height == 400)
        let grid = try #require(envs.grid)
        #expect(grid.rows == 2 && grid.columns == 2)
        #expect(try envs.render().allSatisfy { $0 == nil })
        envs.close()
    }

    @Test
    @MainActor
    func humanRenderingRequiresRGBArray() throws {
        #expect(throws: GymnazoError.self) {
            try cartPoles(2, renderMode: nil).humanRendered()
        }
    }

    // MARK: RecordVideo

    @Test
    @MainActor
    func recordVideoTilesSubEnvironmentsAndCountsEpisodesOnTheFirst() async throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }

        let envs = try cartPoles(4).recordingVideo(
            to: folder, episodeTrigger: { _ in true }, fps: 50)
        _ = try envs.reset(seed: 1)
        #expect(envs.recording)
        #expect(envs.episodeID == 0)
        var steps = 0
        while envs.episodeID == 0 && steps < 600 {
            _ = try envs.step(Array(repeating: MLXArray(Int32(1)), count: 4))
            steps += 1
        }
        // Next-step autoreset: the episode ends on one step and the new one starts on the next.
        #expect(envs.episodeID == 1)
        #expect(envs.recordedFiles.map(\.lastPathComponent) == ["rl-video-episode-0.mp4"])
        envs.close()

        let size = try await videoSize(folder.appending(path: "rl-video-episode-0.mp4"))
        #expect(Int(size.width) == 1200 && Int(size.height) == 800)
    }

    @Test
    @MainActor
    func recordVideoFirstOnlyAndStepTrigger() async throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }

        let envs = try cartPoles(3).recordingVideo(
            to: folder, recordFirstOnly: true, stepTrigger: { $0 == 0 }, videoLength: 3, fps: 30)
        _ = try envs.reset(seed: 4)
        #expect(!envs.recording)
        for _ in 0..<5 {
            _ = try envs.step(Array(repeating: MLXArray(Int32(0)), count: 3))
        }
        #expect(!envs.recording)
        #expect(envs.recordedFiles.map(\.lastPathComponent) == ["rl-video-step-0.mp4"])
        envs.close()

        let size = try await videoSize(folder.appending(path: "rl-video-step-0.mp4"))
        #expect(Int(size.width) == 600 && Int(size.height) == 400)
    }

    @Test
    @MainActor
    func recordVideoValidatesItsArguments() throws {
        let folder = FileManager.default.temporaryDirectory
        #expect(throws: GymnazoError.self) {
            try cartPoles(2, renderMode: nil).recordingVideo(to: folder)
        }
        #expect(throws: GymnazoError.self) {
            try cartPoles(2).recordingVideo(to: folder, videoAspectRatio: (0, 1))
        }
        #expect(throws: GymnazoError.self) {
            try cartPoles(2).recordingVideo(to: folder, videoLength: -1)
        }
    }
}

@Suite("Bounded vector concurrency")
struct BoundedVectorConcurrencyTests {
    actor Gauge {
        private(set) var running = 0
        private(set) var peak = 0
        func enter() {
            running += 1
            peak = max(peak, running)
        }
        func leave() { running -= 1 }
    }

    @Test(arguments: [1, 2, 3])
    func neverRunsMoreThanTheLimitAndKeepsOrder(limit: Int) async throws {
        let gauge = Gauge()
        let jobs: [@Sendable () async throws -> Int] = (0..<8).map { index in
            {
                await gauge.enter()
                try await Task.sleep(for: .milliseconds(15))
                await gauge.leave()
                return index * 10
            }
        }
        let results = try await boundedConcurrentResults(jobs, maxConcurrency: limit)
        #expect(results == (0..<8).map { $0 * 10 })
        #expect(await gauge.peak == limit)
    }

    @Test
    func rejectsNonPositiveLimits() throws {
        #expect(throws: GymnazoError.self) { try validatedMaxConcurrency(0) }
        #expect(throws: GymnazoError.self) {
            try ParallelValueVectorEnvironment<EpisodeEnvironment>(
                factories: [{ EpisodeEnvironment() }], maxConcurrency: -1)
        }
        #expect(try validatedMaxConcurrency(nil) == nil)
    }

    @Test
    func limitedParallelVectorKeepsSlotOrder() async throws {
        let environment = try ParallelValueVectorEnvironment<EpisodeEnvironment>(
            factories: [{ EpisodeEnvironment() }, { EpisodeEnvironment() }, { EpisodeEnvironment() }],
            autoresetMode: .sameStep,
            maxConcurrency: 1
        )
        _ = try await environment.reset(seed: 3)
        let result = try await environment.step([2, 1, 0])
        #expect(result.observations == [0, 1, 0])
        #expect(result.rewards == [2, 1, 0])
        #expect(result.finalObservations == [2, nil, nil])
    }

    @Test
    func makeValueVecPassesMaxConcurrency() async throws {
        let vector = try await Gymnazo.makeValueVec(
            "CartPole", numEnvs: 3, mode: .parallel, maxConcurrency: 2)
        #expect(vector.maxConcurrency == 2)
        _ = try await vector.reset(seed: 1)
        try await vector.close()
        await #expect(throws: GymnazoError.self) {
            try await Gymnazo.makeValueVec("CartPole", numEnvs: 2, mode: .parallel, maxConcurrency: 0)
        }
    }
}
