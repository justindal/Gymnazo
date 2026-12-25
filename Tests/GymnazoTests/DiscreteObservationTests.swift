import MLX
import MLXNN
import Testing

@testable import Gymnazo

@Suite("Discrete observations", .serialized)
struct DiscreteObservationTests {
    private func features(_ extractor: any FeaturesExtractor, _ obs: MLXArray) throws -> MLXArray {
        let layer = try #require(extractor as? any UnaryLayer)
        return layer(obs)
    }

    @Test(arguments: [FeaturesExtractorConfig.auto, .flatten])
    func discreteObservationsAreOneHotEncoded(config: FeaturesExtractorConfig) throws {
        let extractor = try config.make(
            observationSpace: Discrete(n: 4, start: 2), normalizeImages: true
        )
        #expect(extractor.featuresDim == 4)

        let single = try features(extractor, MLXArray(Int32(3)))
        #expect(single.shape == [1, 4])
        #expect(single.asArray(Float.self) == [0, 1, 0, 0])

        let batch = try features(extractor, MLXArray([Int32(2), 5], [2, 1]))
        #expect(batch.shape == [2, 4])
        #expect(batch.asArray(Float.self) == [1, 0, 0, 0, 0, 0, 0, 1])

        let typed = try features(extractor, MLXArray([Float(4)], [1, 1]))
        #expect(typed.asArray(Float.self) == [0, 0, 1, 0])
    }

    @Test
    func multiDiscreteObservationsConcatenateOneHotSegments() throws {
        let extractor = try FeaturesExtractorConfig.auto.make(
            observationSpace: MultiDiscrete([2, 3], start: [0, 1]), normalizeImages: true
        )
        #expect(extractor.featuresDim == 5)

        let single = try features(extractor, MLXArray([Int32(1), 3]))
        #expect(single.shape == [1, 5])
        #expect(single.asArray(Float.self) == [0, 1, 0, 0, 1])

        let batch = try features(extractor, MLXArray([Int32(1), 2, 0, 1], [2, 2]))
        #expect(batch.shape == [2, 5])
        #expect(batch.asArray(Float.self) == [0, 1, 0, 1, 0, 1, 0, 1, 0, 0])
    }

    @Test
    @MainActor
    func dqnTrainsOnDiscreteObservations() async throws {
        let model = try DQN(
            env: try await Gymnazo.make("FrozenLake"),
            policyConfig: DQNPolicyConfig(netArch: [16]),
            config: DQNConfig(
                bufferSize: 64, learningStarts: 0, batchSize: 4,
                trainFrequency: .init(frequency: 1)
            ), seed: 43
        )
        // Sixteen states by sixteen units, the hidden bias, then four action outputs.
        let parameterCount: Int = 16 * 16 + 16 + 16 * 4 + 4
        let before = await model.policyParameterValues()
        #expect(before.count == parameterCount)

        try await model.learn(totalTimesteps: 24, callbacks: nil)
        #expect(await model.policyParameterValues() != before)

        let states = try [3, 14].map { try TensorValue([Float($0)], shape: [1]) }
        let batched = try await model.act(observations: states)
        let single = [
            try await model.act(observation: [3]), try await model.act(observation: [14]),
        ]
        #expect(batched == single)
    }

    @Test
    @MainActor
    func ppoTrainsOnDiscreteObservations() async throws {
        let model = try PPO(
            env: try await Gymnazo.make("FrozenLake"),
            policyConfig: PPOPolicyConfig(netArch: .shared([16])),
            config: PPOConfig(nSteps: 16, batchSize: 8, nEpochs: 2), seed: 43
        )
        let before = await model.policyParameterValues()
        try await model.learn(totalTimesteps: 32, callbacks: nil)
        #expect(await model.policyParameterValues() != before)

        let states = try [3, 14].map { try TensorValue([Float($0)], shape: [1]) }
        let batched = try await model.act(observations: states)
        let single = [
            try await model.act(observation: [3]), try await model.act(observation: [14]),
        ]
        #expect(batched == single)
    }
}
