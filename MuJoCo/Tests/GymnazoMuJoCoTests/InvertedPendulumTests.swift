import CoreGraphics
import Foundation
import Gymnazo
import MLX
import Testing

@testable import GymnazoMuJoCo

/// Trajectories recorded from Gymnasium by `Scripts/generate-traces.py`.
private struct Fixture: Decodable {
    struct Trace: Decodable {
        let qpos: [Double]
        let qvel: [Double]
        let actions: [Float]
        let states: [[Double]]
        let rewards: [Double]
        let terminated: [Bool]
    }

    let traces: [String: Trace]

    static func load() throws -> Fixture {
        let url = try #require(
            Bundle.module.url(forResource: "inverted-pendulum-v5", withExtension: "json"))
        return try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
    }
}

@Suite("InvertedPendulum", .serialized)
struct InvertedPendulumTests {
    private static func model() throws -> InvertedPendulumModel {
        try InvertedPendulumModel(frameSkip: 2, resetNoiseScale: 0.01)
    }

    @Test(arguments: ["balance", "swing", "rail"])
    func matchesGymnasium(_ name: String) throws {
        let trace = try #require(try Fixture.load().traces[name])
        var model = try Self.model()
        _ = model.reset(positions: trace.qpos, velocities: trace.qvel)

        var largestError = 0.0
        for index in trace.actions.indices {
            let result = try model.step(action: [trace.actions[index]])
            for (value, expected) in zip(model.state, trace.states[index]) {
                largestError = max(largestError, abs(value - expected))
            }
            #expect(result.reward == trace.rewards[index])
            #expect(result.terminated == trace.terminated[index])
        }
        #expect(largestError < 1e-9)
    }

    @Test
    func registersBothIDs() async throws {
        await GymnazoMuJoCo.register()
        for id in ["InvertedPendulum", "InvertedPendulum-v5"] {
            let env = try await Gymnazo.make(id)
            #expect(env.spec?.maxEpisodeSteps == 1_000)
            #expect(env.spec?.rewardThreshold == 950)
            #expect(env.actionSpace.shape == [1])
            #expect(env.observationSpace.shape == [4])

            let typed = try await Gymnazo.makeValue(id)
            #expect(typed.observationSpace.flatDimension == 4)
            #expect(typed.actionSpace.flatDimension == 1)
        }
    }

    @Test
    func readsCreationOptions() async throws {
        await GymnazoMuJoCo.register()
        var env = try await Gymnazo.make(
            "InvertedPendulum", options: ["frame_skip": 1, "reset_noise_scale": 0])
        #expect(try env.reset(seed: 1).obs.asArray(Float.self) == [0, 0, 0, 0])

        for options: EnvOptions in [["gravity": 1], ["frame_skip": 0], ["reset_noise_scale": -1]] {
            await #expect(throws: GymnazoError.self) {
                _ = try await Gymnazo.make("InvertedPendulum", options: options)
            }
            await #expect(throws: GymnazoError.self) {
                _ = try await Gymnazo.makeValue("InvertedPendulum", options: options)
            }
        }
    }

    @Test
    func resetIsSeededAndSmall() throws {
        var first = try Self.model()
        var second = try Self.model()
        let observation = first.reset(seed: 42)
        #expect(observation == second.reset(seed: 42))
        #expect(observation != second.reset(seed: 43))
        #expect(observation.allSatisfy { abs($0) <= 0.01 })
        #expect(first.reset(seed: nil) != observation)
    }

    @Test
    func rejectsInvalidUse() throws {
        var model = try Self.model()
        #expect(throws: GymnazoError.stepBeforeReset) { try model.step(action: [0]) }
        _ = model.reset(seed: 0)
        #expect(throws: GymnazoError.self) { try model.step(action: [.nan]) }
        #expect(throws: GymnazoError.self) { try model.step(action: [0, 0]) }
    }

    @Test
    func copiesMoveOnIndependently() throws {
        var original = try Self.model()
        _ = original.reset(seed: 0)
        var copy = original
        let before = original.state

        _ = try copy.step(action: [3])
        #expect(original.state == before)
        #expect(copy.state != before)

        _ = try original.step(action: [3])
        #expect(original.state == copy.state)
    }

    @Test
    func typedEnvironmentsRunInParallel() async throws {
        await GymnazoMuJoCo.register()
        let vector = try await Gymnazo.makeValueVec(
            "InvertedPendulum", numEnvs: 8, mode: .parallel, autoresetMode: .sameStep)
        _ = try await vector.reset(seed: 0)
        let push = SpaceValue.floatTensor(try TensorValue([Float(1)], shape: [1]))
        for _ in 0..<50 {
            let step = try await vector.step(Array(repeating: push, count: 8))
            #expect(step.rewards.count == 8)
        }
        try await vector.close()
    }

    @Test
    func sceneFollowsTheCart() throws {
        var env = try InvertedPendulum(renderMode: .human)
        _ = try env.reset(seed: 0)
        for _ in 0..<5 { _ = try env.step(MLXArray([Float(3)])) }

        let output = try env.render()
        guard case .other(let value) = output, let scene = value as? MuJoCoScene else {
            Issue.record("expected a scene")
            return
        }
        #expect(scene.capsules.count == 3)
        let position = try env.step(MLXArray([Float(0)])).obs.asArray(Float.self)[0]
        #expect(abs(env.currentScene.capsules[1].center.x - position) < 1e-6)
    }

    @Test
    @MainActor
    func drawsFramesOnTheMainThread() throws {
        try Self.expectMovingFrames()
    }

    @Test
    func drawsFramesOffTheMainThread() async throws {
        try await Task.detached { try Self.expectMovingFrames() }.value
    }

    /// Strong colors differ most between sRGB and the Display P3 values RealityKit writes.
    @Test(arguments: [[255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 179, 179]])
    @MainActor
    func framesKeepTheirColors(_ color: [Int]) throws {
        let frames = try MuJoCoFrameRenderer()
        let parts = color.map { CGFloat($0) / 255 }
        frames.renderer.cameraSettings.colorBackground = .color(
            CGColor(srgbRed: parts[0], green: parts[1], blue: parts[2], alpha: 1))

        let image = try frames.image(of: MuJoCoScene(capsules: []))
        let pixel = try #require(image.toMLXArray())[0, 0].asType(.int32).asArray(Int32.self)
        for (drawn, expected) in zip(pixel, color) {
            #expect(abs(Int(drawn) - expected) <= 3, "drew \(pixel) for \(color)")
        }
    }

    /// Draws the cart before and after a push and checks that both frames show different pixels.
    private static func expectMovingFrames() throws {
        var env = try InvertedPendulum(renderMode: .rgbArray)
        _ = try env.reset(seed: 0)
        let before = try #require(try env.render()?.image)
        for _ in 0..<5 { _ = try env.step(MLXArray([Float(3)])) }
        let after = try #require(try env.render()?.image)

        #expect(before.width == 600 && before.height == 400)
        let first = try #require(before.dataProvider?.data as Data?)
        let second = try #require(after.dataProvider?.data as Data?)
        #expect(Set(first).count > 10)
        #expect(first != second)
    }
}
