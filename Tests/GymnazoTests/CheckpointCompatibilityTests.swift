import Foundation
import MLX
import Testing

@testable import Gymnazo

private struct TupleStateEnvironment: Env {
    let observationSpace: any Space
    let actionSpace: any Space = Discrete(n: 2)
    var spec: EnvSpec?
    var renderMode: RenderMode?

    init(_ first: Int, _ second: Int) {
        observationSpace = Tuple(Discrete(n: first), Discrete(n: second))
    }

    mutating func step(_ action: MLXArray) throws -> Step {
        Step(obs: MLXArray([Int32(0), 0]), reward: 0, terminated: false, truncated: false)
    }

    mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        Reset(obs: MLXArray([Int32(0), 0]))
    }

    func render() throws -> RenderOutput? { nil }
    mutating func close() {}
}

@Suite("Checkpoint compatibility", .serialized)
struct CheckpointCompatibilityTests {
    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    }

    @Test @MainActor
    func ppoRejectsAnImageCheckpointForAnUnwrappedEnvironment() async throws {
        var wrapped: any Env = try await Gymnazo.make("CarRacingDiscrete")
        wrapped = try wrapped.grayscale(keepDim: false)
        wrapped = try wrapped.resized(to: (84, 84))
        wrapped = try wrapped.frameStacked(4, paddingType: .reset, stackAxis: -1)
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try await PPO(env: wrapped, seed: 1).save(to: directory)

        await #expect(throws: PersistenceError.self) {
            _ = try await PPO.load(
                from: directory, env: try await Gymnazo.make("CarRacingDiscrete"))
        }
    }

    @Test @MainActor
    func ppoAcceptsMatchingSpacesWithDifferentBounds() async throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try await PPO(
            observationSpace: Box(low: -100, high: 100, shape: [3]),
            actionSpace: Box(low: -1, high: 1, shape: [1]),
            seed: 1
        ).save(to: directory)
        let loaded = try await PPO.load(from: directory, env: try await Gymnazo.make("Pendulum"))
        #expect(await loaded.numTimesteps == 0)
    }

    @Test @MainActor
    func dqnRejectsWeightsWithMismatchedShapes() async throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try await DQN(env: try await Gymnazo.make("CartPole"), seed: 1).save(to: directory)

        await #expect(throws: PersistenceError.self) {
            _ = try await DQN.load(
                from: directory, env: try await Gymnazo.make("MountainCar"))
        }
    }

    @Test @MainActor
    func sacRejectsAMismatchedObservationSpace() async throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try await SAC(env: try await Gymnazo.make("Pendulum"), seed: 1).save(to: directory)

        await #expect(throws: PersistenceError.self) {
            _ = try await SAC.load(
                from: directory, env: try await Gymnazo.make("MountainCarContinuous"))
        }
    }

    @Test @MainActor
    func td3RejectsWeightsWithMismatchedShapes() async throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try await TD3(env: try await Gymnazo.make("Pendulum"), seed: 1).save(to: directory)

        await #expect(throws: PersistenceError.self) {
            _ = try await TD3.load(
                from: directory, env: try await Gymnazo.make("MountainCarContinuous"))
        }
    }

    @Test @MainActor
    func tabularRejectsAMismatchedStateSpace() async throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let agent = try TabularAgent(env: try await Gymnazo.make("FrozenLake"), updateRule: .qLearning)
        try await agent.save(to: directory)
        _ = try TabularAgent.load(from: directory, env: try await Gymnazo.make("FrozenLake"))

        for id in ["FrozenLake8x8", "CartPole"] {
            do {
                _ = try TabularAgent.load(from: directory, env: try await Gymnazo.make(id))
                Issue.record("Expected \(id) to be rejected.")
            } catch {
                #expect(error is PersistenceError)
            }
        }
    }

    @Test
    func tabularRejectsReorderedTupleSizes() async throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let agent = try TabularAgent(env: TupleStateEnvironment(2, 3), updateRule: .qLearning)
        try await agent.save(to: directory)
        _ = try TabularAgent.load(from: directory, env: TupleStateEnvironment(2, 3))

        #expect(throws: PersistenceError.self) {
            _ = try TabularAgent.load(from: directory, env: TupleStateEnvironment(3, 2))
        }
    }

    @Test
    func dqnLoadsWithoutAnEnvironment() async throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let saved = try DQN(
            observationSpace: Box(low: -.infinity, high: .infinity, shape: [4]),
            actionSpace: Discrete(n: 3),
            seed: 1
        )
        try await saved.save(to: directory)

        let loaded = try await DQN.load(from: directory)
        for observation in [[0.5, -0.5, 1, 0], [-1, 2, 0, 3]] as [[Float]] {
            let expected = try await saved.act(observation: observation)
            #expect(try await loaded.act(observation: observation) == expected)
        }

        let checkpoint = try AlgorithmCheckpoint.read(from: directory)
        #expect(checkpoint.dqnObservationSpace?.low == [Float](repeating: -.infinity, count: 4))
    }

    @Test
    func td3LoadsWithoutAnEnvironment() async throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let saved = try TD3(
            observationSpace: Box(low: -1, high: 1, shape: [3]),
            actionSpace: Box(low: -2, high: 2, shape: [2]),
            seed: 1
        )
        try await saved.save(to: directory)

        let loaded = try await TD3.load(from: directory)
        let expected = try await saved.act(observation: [0.5, -0.5, 1])
        #expect(try await loaded.act(observation: [0.5, -0.5, 1]) == expected)
    }

    @Test
    func checkpointsWithoutStoredSpacesNeedAnEnvironment() async throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try await DQN(env: CartPole(), seed: 1).save(to: directory)

        let metadata = directory.appendingPathComponent(AlgorithmCheckpoint.metadataFilename)
        var fields = try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: metadata)) as? [String: Any])
        fields["dqnObservationSpace"] = nil
        fields["dqnActionSpace"] = nil
        try JSONSerialization.data(withJSONObject: fields).write(to: metadata)

        await #expect(throws: PersistenceError.self) {
            _ = try await DQN.load(from: directory)
        }
        _ = try await DQN.load(from: directory, env: CartPole())
    }

    @Test
    func checkpointsWithoutStoredSpacesPass() throws {
        let space = try SpaceDescriptor.from(space: Discrete(n: 2))
        try SpaceDescriptor.requireCompatible(stored: nil, environment: space, role: "action")
    }

    @Test
    func compositeSpacesCompareTheirParts() throws {
        func descriptor(_ size: Int, key: String = "a") throws -> SpaceDescriptor {
            try .from(space: Dict([key: Tuple(Discrete(n: size), Discrete(n: 2))]))
        }
        #expect(try descriptor(3).isStructurallyCompatible(with: descriptor(3)))
        #expect(try !descriptor(3).isStructurallyCompatible(with: descriptor(4)))
        #expect(try !descriptor(3).isStructurallyCompatible(with: descriptor(3, key: "b")))
    }
}
