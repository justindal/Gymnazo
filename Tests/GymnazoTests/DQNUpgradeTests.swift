import Foundation
import MLX
import MLXNN
import Testing

@testable import Gymnazo

/// Tests of the optional DQN settings. Each result is compared with a slow version in plain Swift.
@Suite("DQN upgrades", .serialized)
struct DQNUpgradeTests {
    private static var observationSpace: Box { Box(low: -1, high: 1, shape: [4]) }

    private func makePolicy(seed: UInt64, dueling: Bool = false) throws -> DQNPolicy {
        try DQNPolicy(
            observationSpace: Self.observationSpace, nActions: 3,
            config: DQNPolicyConfig(netArch: [8], featuresExtractor: .flatten, dueling: dueling),
            initializationKey: MLX.key(seed))
    }

    private func observations(count: Int, seed: UInt64) -> MLXArray {
        MLX.uniform(Float(-1)..<Float(1), [count, 4], key: MLX.key(seed))
    }

    private func rows(_ array: MLXArray) -> [[Float]] {
        let width = array.shape[1]
        let values = array.asArray(Float.self)
        return stride(from: 0, to: values.count, by: width).map {
            Array(values[$0..<($0 + width)])
        }
    }

    private func expectClose(_ actual: [Float], _ expected: [Float], tolerance: Float = 1e-5) {
        #expect(actual.count == expected.count)
        for (a, b) in zip(actual, expected) { #expect(abs(a - b) <= tolerance) }
    }

    /// The agent that made the `dqn-v0.18.0` fixture, with random actions so that rounding on
    /// another Mac can't change what it does.
    private func fixtureAgent(doubleQ: Bool = false, dueling: Bool = false) throws -> DQN {
        try DQN(
            env: SeededDiscreteTrainingEnvironment(),
            learningRate: ConstantLearningRate(0.01),
            policyConfig: DQNPolicyConfig(
                netArch: [4], featuresExtractor: .flatten, dueling: dueling),
            config: DQNConfig(
                bufferSize: 16, learningStarts: 4, batchSize: 4,
                trainFrequency: .init(frequency: 1), targetUpdateInterval: 5,
                explorationInitialEps: 1, explorationFinalEps: 1, doubleQ: doubleQ),
            seed: 43)
    }

    /// Found by path, because resources in the test target would hide the `Bundle.module` of
    /// Gymnazo that other tests read.
    private let fixture = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appendingPathComponent("Fixtures/dqn-v0.18.0")

    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    }

    @Test
    func doubleQScoresTheActionThatTheOnlineNetworkPicks() throws {
        let online = try makePolicy(seed: 1)
        let target = try makePolicy(seed: 2)
        let nextObs = observations(count: 32, seed: 3)
        let rewards = (0..<32).map { Float($0) / 10 }
        let dones = (0..<32).map { Float($0 % 5 == 0 ? 1 : 0) }

        func targets(online: DQNPolicy?) -> [Float] {
            DQN.computeTargetQ(
                target: target, online: online, nextObs: nextObs, rewards: MLXArray(rewards),
                dones: MLXArray(dones), gamma: 0.9
            ).asArray(Float.self)
        }

        let onlineValues = rows(online(obs: nextObs))
        let targetValues = rows(target(obs: nextObs))
        var expectedDouble: [Float] = []
        var expectedPlain: [Float] = []
        for row in 0..<32 {
            var best = 0
            for action in 1..<3 where onlineValues[row][action] > onlineValues[row][best] {
                best = action
            }
            let discount = 0.9 * (1 - dones[row])
            expectedDouble.append(rewards[row] + discount * targetValues[row][best])
            expectedPlain.append(rewards[row] + discount * targetValues[row].max()!)
        }

        online.setTrainingMode(true)
        let double = targets(online: online)
        #expect(online.training)
        expectClose(double, expectedDouble)
        expectClose(targets(online: nil), expectedPlain)
        #expect(double != expectedPlain)
    }

    @Test
    func duelingAddsTheStateValueToCenteredAdvantages() throws {
        let policy = try makePolicy(seed: 4, dueling: true)
        let obs = observations(count: 6, seed: 5)
        let weights = Dictionary(uniqueKeysWithValues: policy.parameters().flattened())

        func linear(_ name: String, _ input: [Float]) throws -> [Float] {
            let weight = rows(try #require(weights["\(name).weight"]))
            let bias = try #require(weights["\(name).bias"]).asArray(Float.self)
            return zip(weight, bias).map { row, bias in
                zip(row, input).reduce(bias) { $0 + $1.0 * $1.1 }
            }
        }

        let actual = rows(policy(obs: obs))
        for (row, observation) in rows(obs).enumerated() {
            let hidden = try linear("qNet.layers.0", observation).map { max($0, 0) }
            let value = try linear("qNet.layers.2.value", hidden)[0]
            let advantages = try linear("qNet.layers.2.advantage", hidden)
            let mean = advantages.reduce(0, +) / Float(advantages.count)
            expectClose(actual[row], advantages.map { value + $0 - mean })
        }
    }

    @Test
    func theSameSeedTrainsTheWeightsOfV018() async throws {
        let agent = try fixtureAgent()
        try await agent.learn(totalTimesteps: 24, callbacks: nil)

        let saved = try MLX.loadArrays(
            url: fixture.appendingPathComponent(CheckpointFiles.policy))
        let expected = saved.sorted { $0.key < $1.key }.flatMap { $0.value.asArray(Float.self) }
        expectClose(await agent.policyParameterValues(), expected, tolerance: 1e-4)
    }

    @Test
    func aCheckpointFromV018LoadsAndKeepsTraining() async throws {
        let agent = try await DQN.load(
            from: fixture, env: SeededDiscreteTrainingEnvironment())
        #expect(!agent.config.doubleQ)
        #expect(!agent.policyConfig.dueling)
        #expect(await agent.numTimesteps == 24)

        let before = await agent.policyParameterValues()
        try await agent.learn(totalTimesteps: 32, callbacks: nil, resetProgress: false)
        #expect(await agent.policyParameterValues() != before)
    }

    @Test(arguments: [(true, false), (false, true), (true, true)])
    func eachSettingTrainsRepeatablyAndIsSaved(doubleQ: Bool, dueling: Bool) async throws {
        let agent = try fixtureAgent(doubleQ: doubleQ, dueling: dueling)
        let initial = await agent.policyParameterValues()
        try await agent.learn(totalTimesteps: 24, callbacks: nil)
        let trained = await agent.policyParameterValues()
        #expect(trained != initial)
        #expect(trained.allSatisfy { $0.isFinite })

        let repeated = try fixtureAgent(doubleQ: doubleQ, dueling: dueling)
        try await repeated.learn(totalTimesteps: 24, callbacks: nil)
        #expect(await repeated.policyParameterValues() == trained)

        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try await agent.save(to: directory)
        let loaded = try await DQN.load(
            from: directory, env: SeededDiscreteTrainingEnvironment())
        #expect(loaded.config.doubleQ == doubleQ)
        #expect(loaded.policyConfig.dueling == dueling)
        #expect(await loaded.policyParameterValues() == trained)
        #expect(await loaded.targetParameterValues() == agent.targetParameterValues())
        try await loaded.learn(totalTimesteps: 32, callbacks: nil, resetProgress: false)
        #expect(await loaded.policyParameterValues() != trained)
    }

    @Test
    func doubleQChangesTheTrainedWeights() async throws {
        let plain = try fixtureAgent()
        let double = try fixtureAgent(doubleQ: true)
        try await plain.learn(totalTimesteps: 24, callbacks: nil)
        try await double.learn(totalTimesteps: 24, callbacks: nil)
        #expect(await plain.policyParameterValues() != double.policyParameterValues())
    }
}
