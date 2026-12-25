import Foundation
import MLX
import Testing

@testable import Gymnazo

private struct ImageTrainingEnvironment: Env {
    let observationSpace: any Space = Box(low: 0, high: 1, shape: [36, 36, 1])
    let actionSpace: any Space
    var spec: EnvSpec?
    var renderMode: RenderMode?

    init(continuous: Bool = false) {
        actionSpace = continuous ? Box(low: -1, high: 1, shape: [1]) : Discrete(n: 2)
    }

    mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        Reset(obs: MLX.ones([36, 36, 1]) * 0.5)
    }

    mutating func step(_ action: MLXArray) throws -> Step {
        Step(obs: MLX.ones([36, 36, 1]) * 0.25, reward: 1, terminated: true, truncated: false)
    }
}

extension PPO {
    fileprivate func valueExtractorParameterValues() -> [Float] {
        let arrays = policy.vfFeatureExtractor.parameters().flattened()
            .sorted { $0.0 < $1.0 }.map(\.1)
        eval(arrays)
        return arrays.flatMap { $0.asArray(Float.self) }
    }
}

extension DQN {
    fileprivate func extractorParameterValues(target: Bool = false) -> [Float] {
        let network = target ? qNetTarget : qNet
        let arrays = network.featuresExtractor.parameters().flattened()
            .sorted { $0.0 < $1.0 }.map(\.1)
        eval(arrays)
        return arrays.flatMap { $0.asArray(Float.self) }
    }

    fileprivate func saveWithoutExtractor(to directory: URL) throws {
        try writeCheckpoint(to: directory, includeBuffer: false)
        let url = directory.appendingPathComponent(CheckpointFiles.policy)
        let weights = try MLX.loadArrays(url: url)
            .filter { !$0.key.hasPrefix("featuresExtractor.") }
        eval(Array(weights.values))
        try MLX.save(arrays: weights, url: url)
    }
}

@Suite("CNN training", .serialized)
struct CNNTrainingTests {
    private func imageDQN() throws -> DQN {
        try DQN(
            env: ImageTrainingEnvironment(),
            policyConfig: DQNPolicyConfig(
                netArch: [16], featuresExtractor: .natureCNN(featuresDim: 16)),
            config: DQNConfig(
                bufferSize: 8, learningStarts: 0, batchSize: 2, tau: 1, targetUpdateInterval: 6),
            seed: 43
        )
    }

    @Test
    @MainActor
    func dqnTrainsItsFeaturesExtractorAndCopiesItToTheTarget() async throws {
        let dqn = try imageDQN()
        let before = await dqn.extractorParameterValues()
        #expect(!before.isEmpty)
        #expect(await dqn.extractorParameterValues(target: true) == before)

        try await dqn.learn(totalTimesteps: 5, callbacks: nil)
        #expect(await dqn.extractorParameterValues() != before)
        #expect(await dqn.extractorParameterValues(target: true) == before)

        let repeated = try imageDQN()
        try await repeated.learn(totalTimesteps: 5, callbacks: nil)
        #expect(await repeated.policyParameterValues() == dqn.policyParameterValues())
    }

    @Test
    @MainActor
    func dqnCheckpointsIncludeTheFeaturesExtractor() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let dqn = try imageDQN()
        try await dqn.learn(totalTimesteps: 5, callbacks: nil)
        try await dqn.save(to: directory)

        let loaded = try await DQN.load(from: directory, env: ImageTrainingEnvironment())
        #expect(await loaded.extractorParameterValues() == dqn.extractorParameterValues())
        #expect(
            await loaded.extractorParameterValues(target: true)
                == dqn.extractorParameterValues(target: true))

        try await dqn.saveWithoutExtractor(to: directory)
        await #expect(throws: PersistenceError.self) {
            _ = try await DQN.load(from: directory, env: ImageTrainingEnvironment())
        }
    }

    @Test
    @MainActor
    func dqnAndPPOCompileCNNUpdatesAcrossMultipleSteps() async throws {
        let dqn = try DQN(
            env: ImageTrainingEnvironment(),
            policyConfig: DQNPolicyConfig(
                netArch: [16], featuresExtractor: .natureCNN(featuresDim: 16)),
            config: DQNConfig(bufferSize: 8, learningStarts: 0, batchSize: 2), seed: 43
        )
        let ppo = try PPO(
            env: ImageTrainingEnvironment(),
            policyConfig: PPOPolicyConfig(
                netArch: .shared([16]), featuresExtractor: .natureCNN(featuresDim: 16)),
            config: PPOConfig(nSteps: 4, batchSize: 2, nEpochs: 2), seed: 43
        )
        let dqnBefore = await dqn.policyParameterValues()
        let ppoBefore = await ppo.policyParameterValues()
        try await dqn.learn(totalTimesteps: 6, callbacks: nil)
        try await ppo.learn(totalTimesteps: 8, callbacks: nil)
        let dqnAfter = await dqn.policyParameterValues()
        let ppoAfter = await ppo.policyParameterValues()
        #expect(dqnAfter != dqnBefore)
        #expect(ppoAfter != ppoBefore)
        #expect(dqnAfter.allSatisfy { $0.isFinite })
        #expect(ppoAfter.allSatisfy { $0.isFinite })
    }
    @Test(arguments: [true, false])
    @MainActor
    func ppoTrainsItsFeaturesExtractor(shared: Bool) async throws {
        let ppo = try PPO(
            env: ImageTrainingEnvironment(),
            policyConfig: PPOPolicyConfig(
                netArch: .shared([16]), featuresExtractor: .natureCNN(featuresDim: 16),
                shareFeaturesExtractor: shared),
            config: PPOConfig(nSteps: 4, batchSize: 2, nEpochs: 2), seed: 43
        )
        let before = await ppo.valueExtractorParameterValues()
        try await ppo.learn(totalTimesteps: 4, callbacks: nil)
        #expect(await ppo.valueExtractorParameterValues() != before)
    }

    @Test
    @MainActor
    func sacAndTD3CompileCNNUpdatesAcrossMultipleSteps() async throws {
        let config = OffPolicyConfig(bufferSize: 8, learningStarts: 0, batchSize: 2)
        let sac = try SAC(
            env: ImageTrainingEnvironment(continuous: true),
            networksConfig: SACNetworksConfig(
                actor: SACActorConfig(
                    netArch: .shared([16]), featuresExtractor: .natureCNN(featuresDim: 16)),
                critic: SACCriticConfig(
                    netArch: [16], featuresExtractor: .natureCNN(featuresDim: 16))
            ), config: config, seed: 43
        )
        let td3 = try TD3(
            env: ImageTrainingEnvironment(continuous: true),
            policyConfig: TD3PolicyConfig(
                netArch: .shared([16]), featuresExtractor: .natureCNN(featuresDim: 16)),
            config: config, seed: 43
        )
        let sacBefore = await sac.criticTargetParameterValues()
        let td3Before = await td3.actorParameterValues()
        try await sac.learn(totalTimesteps: 6, callbacks: nil)
        try await td3.learn(totalTimesteps: 6, callbacks: nil)
        let sacAfter = await sac.criticTargetParameterValues()
        let td3After = await td3.actorParameterValues()
        #expect(sacAfter != sacBefore)
        #expect(td3After != td3Before)
        #expect(sacAfter.allSatisfy { $0.isFinite })
        #expect(td3After.allSatisfy { $0.isFinite })
    }

}
