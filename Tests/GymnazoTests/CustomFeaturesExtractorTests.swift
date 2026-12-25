import Foundation
import MLX
import MLXNN
import Testing

@testable import Gymnazo
// MLXNN has a `Step` too.
import struct Gymnazo.Step

/// Has a convolution, a normalization layer and an array of its own.
private final class GridNetwork: Module, FeaturesExtractor {
    let featuresDim = 8
    let conv: Conv2d
    let norm = LayerNorm(dimensions: 4)
    let output: Linear
    let scale = MLXRandom.uniform(low: 0.5, high: 1.5, [8])

    init(_ space: any Space) {
        let shape = space.shape ?? []
        conv = Conv2d(inputChannels: shape[2], outputChannels: 4, kernelSize: 3)
        output = Linear(4 * (shape[0] - 2) * (shape[1] - 2), 8)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // Fails for a single observation and for integers, so it checks what agents pass.
        precondition(x.ndim == 4 && x.dtype == .float32)
        return relu(output(relu(norm(conv(x))).flattened(start: 1))) * scale
    }
}

/// ``GridNetwork`` with one more layer.
private final class ChangedGridNetwork: Module, FeaturesExtractor {
    let featuresDim = 8
    let conv = Conv2d(inputChannels: 2, outputChannels: 4, kernelSize: 3)
    let norm = LayerNorm(dimensions: 4)
    let output = Linear(4 * 3 * 3, 8)
    let scale = MLX.ones([8])
    let extra = Linear(8, 8)

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        extra(output(norm(conv(x)).flattened(start: 1)) * scale)
    }
}

private final class StateEmbedding: Module, FeaturesExtractor {
    let featuresDim = 6
    let embedding = Embedding(embeddingCount: 16, dimensions: 6)

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        embedding(x).reshaped([-1, 6])
    }
}

private final class ConfigurableNetwork: Module, FeaturesExtractor {
    let featuresDim: Int
    let layers: [any UnaryLayer]

    init(featuresDim: Int, layers: [any UnaryLayer]) {
        self.featuresDim = featuresDim
        self.layers = layers
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        layers.reduce(x) { $1($0) }
    }
}

private final class UnderscoreNetwork: Module, FeaturesExtractor {
    let featuresDim = 4
    let _output = Linear(3, 4)

    func callAsFunction(_ x: MLXArray) -> MLXArray { _output(x) }
}

private struct GridEnvironment: Env {
    let observationSpace: any Space
    let actionSpace: any Space
    var spec: EnvSpec?
    var renderMode: RenderMode?
    private var steps = 0

    init(continuous: Bool = false, pixels: Bool = false) {
        observationSpace = Box(
            low: 0, high: pixels ? 255 : 1, shape: [5, 5, 2], dtype: pixels ? .uint8 : .float32)
        actionSpace = continuous ? Box(low: -1, high: 1, shape: [2]) : Discrete(n: 2)
    }

    private func observation(_ value: Float) -> MLXArray {
        (MLX.ones([5, 5, 2]) * value).asType(observationSpace.dtype ?? .float32)
    }

    mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        steps = 0
        return Reset(obs: observation(0.5))
    }

    mutating func step(_ action: MLXArray) throws -> Step {
        steps += 1
        return Step(
            obs: observation(1 / Float(steps + 1)), reward: Double(steps), terminated: steps == 3,
            truncated: false)
    }
}

private func values(of module: Module) -> [Float] {
    let arrays = module.parameters().flattened().sorted { $0.0 < $1.0 }.map(\.1)
    eval(arrays)
    return arrays.flatMap { $0.asArray(Float.self) }
}

extension DQN {
    fileprivate func extractorValues() -> [Float] { values(of: qNet.featuresExtractor) }
    fileprivate func targetExtractorValues() -> [Float] {
        values(of: qNetTarget.featuresExtractor)
    }
}

extension PPO {
    fileprivate func extractorValues() -> [[Float]] {
        [values(of: policy.piFeatureExtractor), values(of: policy.vfFeatureExtractor)]
    }
}

extension SAC {
    fileprivate func extractorValues() -> [[Float]] {
        [values(of: policy.featuresExtractor), values(of: critic.extractor)]
    }
}

extension TD3 {
    fileprivate func extractorValues() -> [[Float]] {
        [values(of: actor.featuresExtractor), values(of: critic.extractor)]
    }
}

@Suite("Custom features extractors", .serialized)
struct CustomFeaturesExtractorTests {
    private let observation = [Float](repeating: 0.25, count: 50)

    init() {
        FeaturesExtractorRegistry.register("test-grid") { GridNetwork($0) }
    }

    private func dqn() throws -> DQN {
        try DQN(
            env: GridEnvironment(),
            policyConfig: DQNPolicyConfig(netArch: [8], featuresExtractor: .custom("test-grid")),
            config: DQNConfig(
                bufferSize: 16, learningStarts: 0, batchSize: 4,
                trainFrequency: .init(frequency: 1)),
            seed: 7)
    }

    private func ppo(shared: Bool = true) throws -> PPO {
        try PPO(
            env: GridEnvironment(),
            policyConfig: PPOPolicyConfig(
                netArch: .shared([8]), featuresExtractor: .custom("test-grid"),
                shareFeaturesExtractor: shared),
            config: PPOConfig(nSteps: 8, batchSize: 4, nEpochs: 2), seed: 7)
    }

    private var offPolicyConfig: OffPolicyConfig {
        OffPolicyConfig(bufferSize: 16, learningStarts: 0, batchSize: 4)
    }

    private func sac(shared: Bool = false) throws -> SAC {
        try SAC(
            env: GridEnvironment(continuous: true),
            networksConfig: SACNetworksConfig(
                actor: SACActorConfig(
                    netArch: .shared([8]), featuresExtractor: .custom("test-grid")),
                critic: SACCriticConfig(shareFeaturesExtractor: shared)),
            config: offPolicyConfig, seed: 7)
    }

    private func td3(shared: Bool = false) throws -> TD3 {
        try TD3(
            env: GridEnvironment(continuous: true),
            policyConfig: TD3PolicyConfig(
                netArch: .shared([8]), featuresExtractor: .custom("test-grid"),
                shareFeaturesExtractor: shared),
            config: offPolicyConfig, seed: 7)
    }

    @MainActor
    private func withTemporaryDirectory(
        _ body: @MainActor (URL) async throws -> Void
    ) async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        try await body(directory)
    }

    private func message(_ body: () throws -> Void) -> String? {
        do {
            try body()
            return nil
        } catch GymnazoError.invalidConfiguration(let message) {
            return message
        } catch {
            return "Unexpected error: \(error)"
        }
    }

    private func make(
        _ space: any Space = Box(low: -1, high: 1, shape: [3]),
        _ builder: @escaping FeaturesExtractorRegistry.Builder
    ) throws {
        FeaturesExtractorRegistry.register("test-other", builder: builder)
        _ = try FeaturesExtractorConfig.custom("test-other").make(
            observationSpace: space, normalizeImages: true)
    }

    @Test @MainActor
    func dqnTrainsSavesAndLoads() async throws {
        let agent = try dqn()
        let before = await agent.extractorValues()
        #expect(await agent.targetExtractorValues() == before)
        try await agent.learn(totalTimesteps: 8, callbacks: nil)
        let trained = await agent.extractorValues()
        #expect(trained != before)
        #expect(trained.allSatisfy { $0.isFinite })

        let repeated = try dqn()
        #expect(await repeated.extractorValues() == before)
        try await repeated.learn(totalTimesteps: 8, callbacks: nil)
        #expect(await repeated.extractorValues() == trained)

        try await withTemporaryDirectory { directory in
            try await agent.save(to: directory)
            let loaded = try await DQN.load(from: directory)
            #expect(loaded.policyConfig.featuresExtractor == .custom("test-grid"))
            #expect(await loaded.extractorValues() == trained)
            #expect(
                await loaded.targetExtractorValues() == agent.targetExtractorValues())
            #expect(
                try await loaded.act(observation: observation)
                    == agent.act(observation: observation))
        }
    }

    @Test(arguments: [true, false]) @MainActor
    func ppoTrainsSavesAndLoads(shared: Bool) async throws {
        let agent = try ppo(shared: shared)
        let before = await agent.extractorValues()
        #expect((before[0] == before[1]) == shared)
        try await agent.learn(totalTimesteps: 16, callbacks: nil)
        let trained = await agent.extractorValues()
        #expect(trained[0] != before[0])
        #expect(trained[1] != before[1])

        let repeated = try ppo(shared: shared)
        try await repeated.learn(totalTimesteps: 16, callbacks: nil)
        #expect(await repeated.extractorValues() == trained)

        try await withTemporaryDirectory { directory in
            try await agent.save(to: directory)
            let loaded = try await PPO.load(from: directory)
            #expect(await loaded.extractorValues() == trained)
            #expect(
                try await loaded.act(observation: observation)
                    == agent.act(observation: observation))
        }
    }

    @Test(arguments: [true, false]) @MainActor
    func sacTrainsSavesAndLoads(shared: Bool) async throws {
        let agent = try sac(shared: shared)
        let before = await agent.extractorValues()
        #expect((before[0] == before[1]) == shared)
        try await agent.learn(totalTimesteps: 8, callbacks: nil)
        let trained = await agent.extractorValues()
        #expect(trained[0] != before[0])
        #expect(trained[1] != before[1])

        let repeated = try sac(shared: shared)
        try await repeated.learn(totalTimesteps: 8, callbacks: nil)
        #expect(await repeated.extractorValues() == trained)

        try await withTemporaryDirectory { directory in
            try await agent.save(to: directory)
            let loaded = try await SAC.load(from: directory)
            #expect(await loaded.extractorValues() == trained)
            #expect(
                try await loaded.act(observation: observation)
                    == agent.act(observation: observation))
        }
    }

    @Test(arguments: [true, false]) @MainActor
    func td3TrainsSavesAndLoads(shared: Bool) async throws {
        let agent = try td3(shared: shared)
        let before = await agent.extractorValues()
        try await agent.learn(totalTimesteps: 8, callbacks: nil)
        let trained = await agent.extractorValues()
        #expect(trained[0] != before[0])
        #expect(trained[1] != before[1])

        let repeated = try td3(shared: shared)
        #expect(await repeated.extractorValues() == before)
        try await repeated.learn(totalTimesteps: 8, callbacks: nil)
        #expect(await repeated.extractorValues() == trained)

        try await withTemporaryDirectory { directory in
            try await agent.save(to: directory)
            let loaded = try await TD3.load(from: directory)
            #expect(await loaded.extractorValues() == trained)
            #expect(
                try await loaded.act(observation: observation)
                    == agent.act(observation: observation))
        }
    }

    @Test @MainActor
    func batchedAndSingleActionsAgree() async throws {
        let batch = try [0.1, 0.9].map {
            try TensorValue([Float](repeating: $0, count: 50), shape: [5, 5, 2])
        }
        let agent = try td3()
        let together = try await agent.act(observations: batch)
        #expect(together.count == 2)
        for (index, action) in together.enumerated() {
            let alone = try await agent.act(observation: batch[index])
            guard case .continuous(let expected) = action, case .continuous(let actual) = alone
            else {
                Issue.record("Expected continuous actions.")
                return
            }
            #expect(actual.count == 2)
            #expect(zip(actual, expected).allSatisfy { abs($0 - $1) < 1e-5 })
        }
    }

    @Test @MainActor
    func pixelsArriveScaled() async throws {
        let agent = try DQN(
            env: GridEnvironment(pixels: true),
            policyConfig: DQNPolicyConfig(netArch: [8], featuresExtractor: .custom("test-grid")),
            config: DQNConfig(bufferSize: 16, learningStarts: 0, batchSize: 4), seed: 7)
        try await agent.learn(totalTimesteps: 8, callbacks: nil)
        #expect(await agent.extractorValues().allSatisfy { $0.isFinite })
    }

    @Test @MainActor
    func discreteObservationsArriveAsIntegers() async throws {
        FeaturesExtractorRegistry.register("test-embedding") { _ in StateEmbedding() }
        let agent = try DQN(
            env: try await Gymnazo.make("FrozenLake"),
            policyConfig: DQNPolicyConfig(
                netArch: [8], featuresExtractor: .custom("test-embedding")),
            config: DQNConfig(
                bufferSize: 32, learningStarts: 0, batchSize: 4,
                trainFrequency: .init(frequency: 1)),
            seed: 7)
        let before = await agent.extractorValues()
        try await agent.learn(totalTimesteps: 16, callbacks: nil)
        #expect(await agent.extractorValues() != before)

        let states = try [3, 14].map { try TensorValue([Float($0)], shape: [1]) }
        let single = [
            try await agent.act(observation: [3]), try await agent.act(observation: [14]),
        ]
        #expect(try await agent.act(observations: states) == single)
    }

    @Test
    func unregisteredNamesAreReported() {
        let text = message {
            _ = try DQN(
                env: GridEnvironment(),
                policyConfig: DQNPolicyConfig(featuresExtractor: .custom("test-missing")))
        }
        #expect(text?.contains("\"test-missing\"") == true)
        #expect(!FeaturesExtractorRegistry.names.contains("test-missing"))
        #expect(FeaturesExtractorRegistry.names.contains("test-grid"))
    }

    @Test @MainActor
    func loadingReportsAMissingRegistration() async throws {
        try await withTemporaryDirectory { directory in
            try await dqn().save(to: directory)
            let url = directory.appendingPathComponent("metadata.json")
            let metadata = try String(contentsOf: url, encoding: .utf8)
            #expect(metadata.contains("test-grid"))
            try metadata.replacingOccurrences(of: "test-grid", with: "test-missing")
                .write(to: url, atomically: true, encoding: .utf8)
            do {
                _ = try await DQN.load(from: directory)
                Issue.record("Expected an error.")
            } catch GymnazoError.invalidConfiguration(let text) {
                #expect(text.contains("\"test-missing\""))
            }
        }
    }

    @Test @MainActor
    func loadingRejectsANetworkWithNewLayers() async throws {
        FeaturesExtractorRegistry.register("test-changing") { GridNetwork($0) }
        let config = PPOPolicyConfig(featuresExtractor: .custom("test-changing"))
        try await withTemporaryDirectory { directory in
            try await PPO(env: GridEnvironment(), policyConfig: config).save(to: directory)
            _ = try await PPO.load(from: directory)
            FeaturesExtractorRegistry.register("test-changing") { _ in ChangedGridNetwork() }
            do {
                _ = try await PPO.load(from: directory)
                Issue.record("Expected an error.")
            } catch PersistenceError.invalidCheckpoint(let text) {
                #expect(text.contains("extra."))
            }
        }
    }

    @Test
    func networksThatCannotWorkAreRejected() {
        // Three inputs and four features, but the network says five.
        #expect(
            message {
                try make { _ in ConfigurableNetwork(featuresDim: 5, layers: [Linear(3, 4)]) }
            }?.contains("returned [2, 4]") == true)
        // The layer expects seven inputs.
        #expect(
            message {
                try make { _ in ConfigurableNetwork(featuresDim: 4, layers: [Linear(7, 4)]) }
            }?.contains("failed on observations with shape [2, 3]") == true)
        #expect(
            message {
                try make { _ in
                    ConfigurableNetwork(featuresDim: 4, layers: [Linear(3, 4), Dropout(p: 0.1)])
                }
            }?.contains("dropout layer \"layers.1\"") == true)
        #expect(
            message { try make { _ in UnderscoreNetwork() } }?.contains("\"_output\"") == true)
        #expect(
            throws: GymnazoError.invalidFeatureExtractorConfiguration(
                config: "custom", observationSpace: "Dict")
        ) {
            try make(Dict(["state": Box(low: -1, high: 1, shape: [3])])) { GridNetwork($0) }
        }
    }

    @Test
    func seededAgentsKeepTheWeightsThatANetworkSets() throws {
        FeaturesExtractorRegistry.register("test-constant") { _ in
            ConfigurableNetwork(
                featuresDim: 4,
                layers: [Linear(weight: MLX.ones([4, 3]), bias: MLX.zeros([4]))])
        }
        let policy = try DQNPolicy(
            observationSpace: Box(low: -1, high: 1, shape: [3]), nActions: 2,
            config: DQNPolicyConfig(featuresExtractor: .custom("test-constant")),
            initializationKey: MLX.key(7))
        #expect(Set(values(of: policy.featuresExtractor)) == [0, 1])
    }
}
