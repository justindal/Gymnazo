import Foundation
import MLX
import Testing

@testable import Gymnazo

private struct CallbackEvents: Sendable {
    var steps: [Int] = []
    var started = 0
    var ended = 0
    var rolloutStarts = 0
    var rolloutEnds = 0
    var evaluationRewards: [Double] = []
    var logged: Set<String> = []
}

private final class EventStore: @unchecked Sendable {
    private let lock = NSLock()
    private var value = CallbackEvents()

    var events: CallbackEvents { lock.withLock { value } }
    func update(_ body: (inout CallbackEvents) -> Void) { lock.withLock { body(&value) } }
}

private final class RecordingCallback: Callback {
    private let store: EventStore
    private let stopAt: Int?
    private var agent: TrainingAgent?

    init(_ store: EventStore, stopAt: Int? = nil) {
        self.store = store
        self.stopAt = stopAt
    }

    func onAttach(to agent: TrainingAgent) { self.agent = agent }
    func onTrainingStart(locals: CallbackLocals) { store.update { $0.started += 1 } }
    func onTrainingEnd(locals: CallbackLocals) { store.update { $0.ended += 1 } }
    func onRolloutStart(locals: CallbackLocals) { store.update { $0.rolloutStarts += 1 } }
    func onRolloutEnd(locals: CallbackLocals) { store.update { $0.rolloutEnds += 1 } }

    func onStep(locals: CallbackLocals) -> Bool {
        store.update { $0.steps.append(locals.numTimesteps) }
        if locals.numTimesteps == 4 {
            var env: any Env = SeededDiscreteTrainingEnvironment()
            if let result = try? agent?.evaluate(on: &env, episodes: 2) {
                store.update { $0.evaluationRewards = result.episodeRewards }
            }
        }
        return stopAt.map { locals.numTimesteps < $0 } ?? true
    }
}

private final class RecordingLogger: Logger {
    private let store: EventStore
    init(_ store: EventStore) { self.store = store }
    func record(_ key: String, value: Double) { store.update { $0.logged.insert(key) } }
    func record(_ key: String, value: String) {}
    func dump(step: Int) {}
    func getLatest(_ key: String) -> Double? { nil }
}

@Suite("Callbacks during learn", .serialized)
struct LearnCallbackTests {
    private func makeDQN() throws -> DQN {
        try DQN(
            env: SeededDiscreteTrainingEnvironment(),
            policyConfig: DQNPolicyConfig(netArch: [16], featuresExtractor: .flatten),
            config: DQNConfig(
                bufferSize: 64, learningStarts: 0, batchSize: 2,
                trainFrequency: TrainFrequency(frequency: 4)),
            seed: 43
        )
    }

    @Test
    @MainActor
    func dqnRunsCallbacksAndLogsMetrics() async throws {
        let store = EventStore()
        let model = try makeDQN()
        try await model.learn(
            totalTimesteps: 12, callbacks: [RecordingCallback(store)],
            logger: RecordingLogger(store), logInterval: 1)

        let events = store.events
        #expect(events.steps == Array(1...12))
        #expect(events.started == 1)
        #expect(events.ended == 1)
        #expect(events.rolloutStarts == events.rolloutEnds)
        #expect(events.rolloutEnds > 1)
        #expect(events.evaluationRewards == [3, 3])
        #expect(
            events.logged.isSuperset(of: [
                LogKey.Rollout.epRewMean, LogKey.Time.totalTimesteps, LogKey.Train.loss,
                "train/td_error",
            ]))
    }

    @Test
    @MainActor
    func ppoStopsWhenCallbackReturnsFalse() async throws {
        let store = EventStore()
        let model = try PPO(
            env: SeededDiscreteTrainingEnvironment(),
            policyConfig: PPOPolicyConfig(netArch: .shared([16]), featuresExtractor: .flatten),
            config: PPOConfig(nSteps: 4, batchSize: 2, nEpochs: 1), seed: 43)
        try await model.learn(
            totalTimesteps: 40, callbacks: [RecordingCallback(store, stopAt: 6)])
        #expect(await model.numTimesteps == 6)
        #expect(store.events.ended == 1)
        #expect(store.events.evaluationRewards == [3, 3])
    }

    @Test
    @MainActor
    func vectorTrainingRunsCallbacks() async throws {
        let store = EventStore()
        let model = try PPO(
            observationSpace: Box(low: -100, high: 100, shape: [4]),
            actionSpace: Discrete(n: 2),
            policyConfig: PPOPolicyConfig(netArch: .shared([16]), featuresExtractor: .flatten),
            config: PPOConfig(nSteps: 4, batchSize: 2, nEpochs: 1), seed: 43)
        try await model.learn(
            environments: [try CartPoleValueEnvironment(), try CartPoleValueEnvironment()],
            totalTimesteps: 16, callbacks: [RecordingCallback(store)])
        #expect(store.events.steps == Array(stride(from: 2, through: 16, by: 2)))
    }

    @Test
    @MainActor
    func checkpointsAndBestModelCanBeLoaded() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        let best = folder.appendingPathComponent("best")
        let model = try makeDQN()
        try await model.learn(
            totalTimesteps: 8,
            callbacks: [
                CheckpointCallback(saveFreq: 4, savePath: folder, verbose: 0),
                EvalCallback(
                    evalEnv: SeededDiscreteTrainingEnvironment(),
                    config: EvalCallbackConfig(evalFreq: 4, nEvalEpisodes: 1, verbose: 0),
                    bestModelSavePath: best),
            ])

        let last = folder.appendingPathComponent("model_8_steps")
        #expect(
            !FileManager.default.fileExists(
                atPath: last.appendingPathComponent(CheckpointFiles.bufferDirectory).path))
        let loaded = try await DQN.load(from: last, env: SeededDiscreteTrainingEnvironment())
        #expect(await loaded.numTimesteps == 8)
        let loadedBest = try await DQN.load(from: best, env: SeededDiscreteTrainingEnvironment())
        #expect(await loadedBest.numTimesteps == 4)
    }

    @Test
    @MainActor
    func evaluateReturnsEpisodeStatistics() async throws {
        let result = try await makeDQN().evaluate(episodes: 2)
        #expect(result.episodeRewards == [3, 3])
        #expect(result.episodeLengths == [3, 3])
        #expect(result.meanReward == 3)
        #expect(result.stdReward == 0)
        #expect(result.successRate == nil)
    }

    @Test
    func metricNamesMapToLogKeys() {
        #expect(CallbackRunner.logKey(for: "criticLoss") == LogKey.Train.criticLoss)
        #expect(CallbackRunner.logKey(for: "meanQValue") == "train/mean_q_value")
        #expect(CallbackRunner.logKey(for: LogKey.Train.approxKL) == LogKey.Train.approxKL)
    }

    @Test
    @MainActor
    func seededPPOLearnsCartPole() async throws {
        let model = try PPO(
            observationSpace: Box(low: -100, high: 100, shape: [4]),
            actionSpace: Discrete(n: 2),
            learningRate: ConstantLearningRate(1e-3),
            policyConfig: PPOPolicyConfig(featuresExtractor: .flatten),
            config: PPOConfig(nSteps: 128, batchSize: 128, nEpochs: 10), seed: 7)
        let environments = try (0..<8).map { _ in
            try TimeLimitValueEnvironment(CartPoleValueEnvironment(), maxEpisodeSteps: 500)
        }
        try await model.learn(environments: environments, totalTimesteps: 40_960)

        try await model.setEnv(CartPole().timeLimited(500))
        let result = try await model.evaluate(episodes: 10)
        #expect(result.meanReward >= 195, "Mean reward \(result.meanReward)")
    }
}
