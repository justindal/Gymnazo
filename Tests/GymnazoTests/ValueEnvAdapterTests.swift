import CoreGraphics
import Foundation
import MLX
import Testing

@testable import Gymnazo

/// Returns each action as the next observation.
private struct EchoEnvironment<Space: SpaceValueConvertible>: ValueEnvironment {
    let space: Space
    var valueObservationSpace: Space { space }
    var valueActionSpace: Space { space }
    var receivedOptions: ValueResetOptions?

    init(_ space: Space) { self.space = space }

    mutating func resetValue(
        seed: UInt64?, options: ValueResetOptions?
    ) throws -> ValueReset<Space.Value> {
        receivedOptions = options
        var generator = SeededGenerator(seed: seed ?? 0)
        return ValueReset(observation: try space.sample(using: &generator))
    }

    mutating func stepValue(_ action: Space.Value) throws -> ValueStep<Space.Value> {
        ValueStep(
            observation: action, reward: 1, terminated: false, truncated: false,
            info: ["is_success": .bool(true)])
    }

    mutating func close() {}
}

/// Moves a dot along a line and draws it. An episode ends after 5 steps.
private struct DotEnvironment: ValueEnvironment {
    let valueObservationSpace: BoxValueSpace
    let valueActionSpace: DiscreteValueSpace
    private var position = 0

    init() throws {
        valueObservationSpace = try BoxValueSpace(low: 0, high: 8, shape: [1])
        valueActionSpace = try DiscreteValueSpace(n: 2)
    }

    mutating func resetValue(
        seed: UInt64?, options: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        position = 0
        return ValueReset(observation: try TensorValue([0], shape: [1]))
    }

    mutating func stepValue(_ action: Int) throws -> ValueStep<TensorValue<Float>> {
        position += 1
        return ValueStep(
            observation: try TensorValue([Float(position)], shape: [1]), reward: Double(action),
            terminated: position == 5, truncated: false)
    }

    func renderValue(mode: RenderMode) throws -> RenderOutput? {
        guard mode == .rgbArray else { return nil }
        let context = CGContext(
            data: nil, width: 64, height: 64, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        context?.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
        context?.fill(CGRect(x: position * 8, y: 28, width: 8, height: 8))
        return context?.makeImage().map { .rgbArray($0) }
    }

    mutating func close() {}
}

@Suite("Typed environments as an Env", .serialized)
struct ValueEnvAdapterTests {
    @Test
    func adaptedCartPolePlaysTheSameEpisode() throws {
        var adapted = try ValueEnvAdapter(CartPoleValueEnvironment())
        var bundled = CartPole()
        #expect(adapted.observationSpace.shape == bundled.observationSpace.shape)
        #expect(adapted.observationSpace.dtype == bundled.observationSpace.dtype)

        let first = try adapted.reset(seed: 7).obs
        #expect(first.asArray(Float.self) == (try bundled.reset(seed: 7).obs.asArray(Float.self)))
        for index in 0..<200 {
            let action = MLXArray(Int32(index % 3 == 0 ? 0 : 1))
            let step = try adapted.step(action)
            let expected = try bundled.step(action)
            #expect(step.obs.asArray(Float.self) == expected.obs.asArray(Float.self))
            #expect(step.reward == expected.reward)
            #expect(step.terminated == expected.terminated)
            if step.terminated { return }
        }
        Issue.record("The episode never ended.")
    }

    @Test
    func valuesOfEverySpaceSurviveTheConversion() throws {
        let box = try BoxValueSpace(low: -2, high: 2, shape: [2, 3])
        let discrete = try DiscreteValueSpace(n: 3, start: 2)
        let binary = try MultiBinaryValueSpace(shape: [4])
        let multiDiscrete = try MultiDiscreteValueSpace(
            nvec: TensorValue([3, 5], shape: [2]), start: TensorValue([0, 10], shape: [2]))
        let text = try TextValueSpace(minLength: 1, maxLength: 5, charset: ["c", "a", "b"])
        let tuple = TupleValueSpace([AnyValueSpace(discrete), AnyValueSpace(box)])
        try expectEcho(box)
        try expectEcho(discrete)
        try expectEcho(binary)
        try expectEcho(multiDiscrete)
        try expectEcho(text)
        try expectEcho(tuple)
        try expectEcho(
            DictionaryValueSpace([
                "z": AnyValueSpace(binary), "a": AnyValueSpace(tuple),
                "m": AnyValueSpace(multiDiscrete),
            ]))
        try expectEcho(OneOfValueSpace([AnyValueSpace(discrete), AnyValueSpace(box)]))
    }

    private func expectEcho(_ space: some SpaceValueConvertible) throws {
        var env = try ValueEnvAdapter(EchoEnvironment(space))
        for seed in 0..<5 {
            let first = try env.reset(seed: UInt64(seed)).obs
            #expect(env.observationSpace.contains(first), "\(type(of: space))")
            let action = env.actionSpace.sample(key: MLX.key(UInt64(seed)))
            let step = try env.step(action)
            #expect(env.observationSpace.contains(step.obs), "\(type(of: space))")
            #expect(
                step.obs.asType(.float32).asArray(Float.self)
                    == action.asType(.float32).asArray(Float.self), "\(type(of: space))")
            #expect(step.info["is_success"]?.bool == true)
        }
    }

    @Test
    func spacesWithoutAnArrayFormThrow() throws {
        let sequence = try SequenceValueSpace(space: DiscreteValueSpace(n: 2), maxLength: 3)
        #expect(throws: GymnazoError.self) { try ValueEnvAdapter(EchoEnvironment(sequence)) }
    }

    @Test
    func aWrongActionSizeAndFloat64ActionsAreHandled() throws {
        var env = try ValueEnvAdapter(PendulumValueEnvironment())
        _ = try env.reset(seed: 1)
        #expect(throws: GymnazoError.self) {
            try env.step(MLXArray([0.5, 0.5] as [Float]))
        }
        #expect(try env.step(MLXArray([0.5])).obs.shape == [3])
    }

    @Test
    func resetOptionsReachTheTypedEnvironment() throws {
        var env = try ValueEnvAdapter(EchoEnvironment(DiscreteValueSpace(n: 2)))
        _ = try env.reset(options: ["low": -0.5, "level": 3, "name": "maze", "hard": true])
        #expect(
            env.base.receivedOptions == [
                "low": .double(-0.5), "level": .discrete(3), "name": .text("maze"),
                "hard": .bool(true),
            ])
        #expect(throws: GymnazoError.self) {
            try env.reset(options: ["low": CGPoint.zero])
        }
    }

    @Test
    func wrappersKeepTheDrawing() throws {
        let typed = try DotEnvironment().timeLimited(3).rewardsClipped(min: -1, max: 1)
        var env = try ValueEnvAdapter(typed, renderMode: .rgbArray)
        _ = try env.reset(seed: 1)
        #expect(try env.render()?.image?.width == 64)

        var plain = try ValueEnvAdapter(typed)
        _ = try plain.reset(seed: 1)
        #expect(try plain.render() == nil)
    }

    @Test
    @MainActor
    func oneEnvironmentTrainsAndRecords() async throws {
        let agent = try DQN(
            env: try ValueEnvAdapter(DotEnvironment()),
            config: DQNConfig(bufferSize: 200, learningStarts: 20, batchSize: 8), seed: 1)
        try await agent.learn(totalTimesteps: 60, callbacks: nil)
        #expect(try await agent.evaluate(episodes: 2).meanEpisodeLength == 5)

        let folder = FileManager.default.temporaryDirectory
            .appending(path: "gymnazo-adapter-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        var env = try ValueEnvAdapter(DotEnvironment(), renderMode: .rgbArray)
            .recordingVideo(to: folder, episodeTrigger: { _ in true }, fps: 10)
        _ = try env.reset(seed: 1)
        for _ in 0..<5 { _ = try env.step(MLXArray(Int32(1))) }
        env.close()
        let files = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        #expect(files.contains { $0.hasSuffix(".mp4") })
    }

    @Test
    func oneRegistrationServesMakeAndMakeValue() async throws {
        await Gymnazo.registerValue(id: "Dot", maxEpisodeSteps: 3) { options in
            guard options.storage.keys.allSatisfy({ $0 == "size" }) else {
                throw GymnazoError.invalidConfiguration("unexpected option")
            }
            return try DotEnvironment()
        }

        let typed = try await Gymnazo.makeValue("Dot", options: ["size": 2])
        _ = try await typed.reset(seed: 1)
        #expect(try await typed.step(.discrete(1)).reward == 1)
        #expect(typed.observationSpace.flatDimension == 1)

        var env = try await Gymnazo.make("Dot", renderMode: .rgbArray, options: ["size": 2])
        _ = try env.reset(seed: 1)
        #expect(try env.render()?.image != nil)
        #expect(env.spec?.id == "Dot")
        let steps = try (0..<3).map { _ in try env.step(MLXArray(Int32(0))) }
        #expect(steps.map(\.truncated) == [false, false, true])
    }
}
