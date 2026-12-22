import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing

@testable import Gymnazo

extension PPO {
    fileprivate var normalizationStatistics: [NormalizationStatistics] {
        env?.wrapperStack.compactMap { ($0 as? any NormalizationWrapper)?.statistics } ?? []
    }
}

@Suite("Training State Persistence Tests", .serialized)
struct TrainingStatePersistenceTests {
    private struct Directories {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("gymnazo_state_\(UUID().uuidString)")
        var first: URL { root.appendingPathComponent("first") }
        var second: URL { root.appendingPathComponent("second") }
        func remove() { try? FileManager.default.removeItem(at: root) }
    }

    private func arrays(_ file: String, in directory: URL) throws -> [String: [Float]] {
        try MLX.loadArrays(url: directory.appendingPathComponent(file))
            .mapValues { $0.asType(.float32).asArray(Float.self) }
    }

    private func expectSameState(_ first: URL, _ second: URL, slots: Set<String>) throws {
        let saved = try arrays(CheckpointFiles.optimizer, in: first)
        #expect(
            Set(saved.keys.compactMap { $0.split(separator: ".").first.map(String.init) }) == slots)
        for slot in slots {
            let steps = saved.filter { $0.key.hasPrefix("\(slot).") && $0.key.hasSuffix(".step") }
            #expect(!steps.isEmpty)
            #expect(steps.values.allSatisfy { $0[0] > 0 })
        }
        #expect(try arrays(CheckpointFiles.optimizer, in: second) == saved)
        #expect(
            try arrays(CheckpointFiles.policy, in: second)
                == arrays(CheckpointFiles.policy, in: first))
    }

    private var offPolicyConfig: OffPolicyConfig {
        OffPolicyConfig(bufferSize: 100, learningStarts: 8, batchSize: 8)
    }

    @Test(arguments: [false, true])
    func restoredOptimizerContinuesTheSameUpdates(scheduled: Bool) throws {
        let directories = Directories()
        defer { directories.remove() }
        let directory = directories.first
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        let schedule: any LearningRateSchedule =
            scheduled ? LinearSchedule(initialValue: 0.05) : ConstantLearningRate(0.05)
        func makeOptimizer() -> Adam {
            OptimizerConfig.adam().makeScheduled(learningRate: 0.05, schedule: schedule)
        }
        func update(_ model: Linear, _ optimizer: Adam, scale: Float) {
            let gradients = model.trainableParameters().mapValues {
                MLX.ones(like: $0) * scale + $0
            }
            optimizer.update(model: model, gradients: gradients)
            eval(model, optimizer)
        }

        let model = Linear(3, 2)
        let optimizer = makeOptimizer()
        for scale in [Float(1), -2, 0.5] { update(model, optimizer, scale: scale) }
        try OptimizerCheckpoint.save(
            [OptimizerSlot("policy", optimizer, model)], to: directory)
        try model.saveWeights(to: directory.appendingPathComponent(CheckpointFiles.policy))

        let resumed = Linear(3, 2)
        try resumed.loadWeights(from: directory.appendingPathComponent(CheckpointFiles.policy))
        let restored = makeOptimizer()
        try OptimizerCheckpoint.restore(
            [OptimizerSlot("policy", restored, resumed)], from: directory)
        #expect(resumed.weight.asArray(Float.self) == model.weight.asArray(Float.self))

        for scale in [Float(3), -1] {
            update(model, optimizer, scale: scale)
            update(resumed, restored, scale: scale)
        }
        #expect(resumed.weight.asArray(Float.self) == model.weight.asArray(Float.self))
        #expect(resumed.bias?.asArray(Float.self) == model.bias?.asArray(Float.self))

        #expect(throws: PersistenceError.self) {
            try OptimizerCheckpoint.restore(
                [OptimizerSlot("policy", makeOptimizer(), Linear(4, 2))], from: directory)
        }
    }

    @Test
    func optimizerStateOfFrozenParametersIsIgnored() throws {
        let directories = Directories()
        defer { directories.remove() }
        try FileManager.default.createDirectory(
            at: directories.first, withIntermediateDirectories: true)

        let model = Linear(3, 2)
        let optimizer = OptimizerConfig.adam().makeScheduled(learningRate: 0.05)
        optimizer.update(
            model: model, gradients: model.trainableParameters().mapValues { MLX.ones(like: $0) })
        eval(model, optimizer)
        try OptimizerCheckpoint.save(
            [OptimizerSlot("policy", optimizer, model)], to: directories.first)

        let frozen = Linear(3, 2)
        frozen.freeze(recursive: false, keys: ["bias"])
        let restored = OptimizerConfig.adam().makeScheduled(learningRate: 0.05)
        try OptimizerCheckpoint.restore(
            [OptimizerSlot("policy", restored, frozen)], from: directories.first)

        let names = Set(restored.state().flattened(prefix: "policy").map(\.0))
        #expect(names.contains { $0.hasPrefix("policy.weight.") })
        #expect(!names.contains { $0.hasPrefix("policy.bias.") })
    }

    @Test @MainActor
    func dqnRestoresOptimizerState() async throws {
        let directories = Directories()
        defer { directories.remove() }
        let first = directories.first
        let second = directories.second
        let model = try DQN(
            env: try await Gymnazo.make("CartPole"),
            config: DQNConfig(bufferSize: 100, learningStarts: 8, batchSize: 8),
            seed: 1
        )
        try await model.learn(totalTimesteps: 40, callbacks: nil)
        try await model.save(to: first)
        let loaded = try await DQN.load(from: first, env: try await Gymnazo.make("CartPole"))
        try await loaded.save(to: second)
        try expectSameState(first, second, slots: ["policy"])
        try await loaded.learn(totalTimesteps: 60, callbacks: nil, resetProgress: false)
        #expect(await loaded.numTimesteps == 60)
    }

    @Test @MainActor
    func ppoRestoresOptimizerState() async throws {
        let directories = Directories()
        defer { directories.remove() }
        let first = directories.first
        let second = directories.second
        let model = try PPO(
            env: try await Gymnazo.make("CartPole"),
            learningRate: LinearSchedule(initialValue: 3e-4, finalValue: 0),
            config: PPOConfig(nSteps: 16, batchSize: 8, nEpochs: 2),
            seed: 1
        )
        try await model.learn(totalTimesteps: 32, callbacks: nil)
        try await model.save(to: first)
        let loaded = try await PPO.load(from: first, env: try await Gymnazo.make("CartPole"))
        try await loaded.save(to: second)
        try expectSameState(first, second, slots: ["policy"])
        try await loaded.learn(totalTimesteps: 64, callbacks: nil, resetProgress: false)
        #expect(await loaded.numTimesteps == 64)
    }

    @Test @MainActor
    func sacRestoresEveryOptimizer() async throws {
        let directories = Directories()
        defer { directories.remove() }
        let first = directories.first
        let second = directories.second
        let model = try SAC(
            env: try await Gymnazo.make("Pendulum"), config: offPolicyConfig, seed: 1)
        try await model.learn(totalTimesteps: 24, callbacks: nil)
        try await model.save(to: first)
        let loaded = try await SAC.load(from: first, env: try await Gymnazo.make("Pendulum"))
        try await loaded.save(to: second)
        try expectSameState(first, second, slots: ["actor", "critic", "entropy"])
    }

    @Test @MainActor
    func td3RestoresEveryOptimizer() async throws {
        let directories = Directories()
        defer { directories.remove() }
        let first = directories.first
        let second = directories.second
        let model = try TD3(
            env: try await Gymnazo.make("Pendulum"), config: offPolicyConfig, seed: 1)
        try await model.learn(totalTimesteps: 24, callbacks: nil)
        try await model.save(to: first)
        let loaded = try await TD3.load(from: first, env: try await Gymnazo.make("Pendulum"))
        try await loaded.save(to: second)
        try expectSameState(first, second, slots: ["actor", "critic"])
    }

    @Test @MainActor
    func untrainedAgentLeavesNoOptimizerState() async throws {
        let directories = Directories()
        defer { directories.remove() }
        let directory = directories.first
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        let stale = directory.appendingPathComponent(CheckpointFiles.optimizer)
        try Data().write(to: stale)
        let model = try DQN(env: try await Gymnazo.make("CartPole"), seed: 1)
        try await model.save(to: directory)
        #expect(!FileManager.default.fileExists(atPath: stale.path))
        _ = try await DQN.load(from: directory, env: try await Gymnazo.make("CartPole"))
    }

    @Test @MainActor
    func checkpointsCarryNormalizationStatistics() async throws {
        let directories = Directories()
        defer { directories.remove() }
        let directory = directories.first
        let env = try NormalizeReward(
            env: try NormalizeObservation(env: try await Gymnazo.make("CartPole")))
        let model = try PPO(
            env: env, config: PPOConfig(nSteps: 16, batchSize: 8, nEpochs: 1), seed: 1)
        try await model.learn(totalTimesteps: 32, callbacks: nil)
        try await model.save(to: directory)
        let saved = await model.normalizationStatistics
        #expect(saved.count == 2)
        #expect(saved[0].count == 32)
        #expect(saved[1].count > 32)

        let evaluation = try NormalizeObservation(env: try await Gymnazo.make("CartPole"))
        let loaded = try await PPO.load(from: directory, env: evaluation)
        #expect(await loaded.normalizationStatistics == [saved[1]])
    }

    @Test @MainActor
    func frozenNormalizationKeepsItsStatistics() async throws {
        var env = try NormalizeObservation(env: try await Gymnazo.make("CartPole"))
        let statistics = NormalizationStatistics(
            mean: [1, 2, 3, 4], varSum: [9, 9, 9, 9], count: 10)
        try env.setStatistics(statistics)
        env.updateRunningMean = false

        let observation = try env.reset(seed: 1, options: nil).obs.asArray(Float.self)
        #expect(env.statistics == statistics)
        for (value, mean) in zip(observation, statistics.mean) {
            #expect(abs(Double(value) + mean) < 0.06)
        }
        #expect(throws: GymnazoError.self) {
            try env.setStatistics(NormalizationStatistics(mean: [0], varSum: [0], count: 1))
        }
    }

    @Test
    func vectorStatisticsMoveBetweenEnvironments() async throws {
        let source = try await Gymnazo.makeValueVec("CartPole", numEnvs: 2).observationsNormalized()
        _ = try await source.reset(seed: 1)
        let statistics = await source.statistics
        #expect(statistics.count == 2)

        let data = try JSONEncoder().encode(statistics)
        let decoded = try JSONDecoder().decode(NormalizationStatistics.self, from: data)
        let target = try await Gymnazo.makeValueVec("CartPole", numEnvs: 1).observationsNormalized()
        try await target.setStatistics(decoded)
        let copied = await target.statistics
        #expect(copied == statistics)
        try await source.close()
        try await target.close()
    }
}
