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

private final class SeedStore: @unchecked Sendable {
    private let lock = NSLock()
    private var value: [UInt64] = []

    var seeds: [UInt64] { lock.withLock { value } }
    func record(_ seed: UInt64?) { lock.withLock { if let seed { value.append(seed) } } }
}

private struct SeedRecordingEnvironment: Wrapper {
    var env: any Env
    let store: SeedStore

    mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        store.record(seed)
        return try env.reset(seed: seed, options: options)
    }

    mutating func step(_ action: MLXArray) throws -> Step { try env.step(action) }
}

private struct SeedRecordingValueEnvironment: ValueEnvironment {
    var base: CartPoleValueEnvironment
    let store: SeedStore

    var valueObservationSpace: BoxValueSpace {
        base.valueObservationSpace
    }
    var valueActionSpace: DiscreteValueSpace { base.valueActionSpace }

    mutating func resetValue(
        seed: UInt64?, options: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        store.record(seed)
        return try base.resetValue(seed: seed, options: options)
    }

    mutating func stepValue(
        _ action: Int
    ) throws -> ValueStep<TensorValue<Float>> {
        try base.stepValue(action)
    }

    mutating func close() { base.close() }
}

/// Evaluates on its own normalized environment and records which statistics that used.
private final class NormalizedEvaluationCallback: Callback {
    struct Outcome: Sendable {
        var training: NormalizationStatistics
        var evaluation: NormalizationStatistics
        var updatesAfterwards: Bool
    }

    final class Store: @unchecked Sendable {
        private let lock = NSLock()
        private var value: [Outcome] = []
        var outcomes: [Outcome] { lock.withLock { value } }
        func append(_ outcome: Outcome) { lock.withLock { value.append(outcome) } }
    }

    private let store: Store
    private let folder: URL
    private var agent: TrainingAgent?
    private var env: any Env

    init(_ store: Store, folder: URL) throws {
        self.store = store
        self.folder = folder
        self.env = try NormalizeObservation(env: SeededDiscreteTrainingEnvironment())
            .timeLimited(10)
    }

    func onAttach(to agent: TrainingAgent) { self.agent = agent }

    func onStep(locals: CallbackLocals) -> Bool {
        guard locals.numTimesteps % 4 == 0, let agent else { return true }
        do {
            _ = try agent.evaluate(on: &env, episodes: 2)
            try agent.save(to: folder)
            let training = try NormalizeObservation(env: SeededDiscreteTrainingEnvironment())
            try NormalizationCheckpoint.restore(training, from: folder)
            if let evaluation = env.wrapper(of: NormalizeObservation.self) {
                store.append(
                    Outcome(
                        training: training.statistics, evaluation: evaluation.statistics,
                        updatesAfterwards: evaluation.updateRunningMean))
            }
        } catch {
            Issue.record(error)
        }
        return true
    }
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
    @MainActor
    func resumedTrainingDoesNotReplayTheFirstSeed() async throws {
        do {
            let store = SeedStore()
            let model = try TabularAgent(
                env: SeedRecordingEnvironment(env: try FrozenLake(), store: store),
                updateRule: .qLearning, seed: 43)
            try await model.learn(totalTimesteps: 4, callbacks: nil)
            try await model.learn(totalTimesteps: 8, callbacks: nil, resetProgress: false)
            try await model.learn(totalTimesteps: 4, callbacks: nil)
            #expect(store.seeds == [43, 47, 43], "TabularAgent")
        }
        do {
            let store = SeedStore()
            let model = try DQN(
                env: SeedRecordingEnvironment(
                    env: SeededDiscreteTrainingEnvironment(), store: store),
                config: DQNConfig(bufferSize: 64, learningStarts: 100, batchSize: 2), seed: 43)
            try await model.learn(totalTimesteps: 4, callbacks: nil)
            try await model.learn(totalTimesteps: 8, callbacks: nil, resetProgress: false)
            try await model.learn(totalTimesteps: 4, callbacks: nil)
            #expect(store.seeds == [43, 47, 43], "DQN")
        }
        do {
            let store = SeedStore()
            let model = try PPO(
                env: SeedRecordingEnvironment(
                    env: SeededDiscreteTrainingEnvironment(), store: store),
                config: PPOConfig(nSteps: 4, batchSize: 2, nEpochs: 1), seed: 43)
            try await model.learn(totalTimesteps: 4, callbacks: nil)
            try await model.learn(totalTimesteps: 8, callbacks: nil, resetProgress: false)
            try await model.learn(totalTimesteps: 4, callbacks: nil)
            #expect(store.seeds == [43, 47, 43], "PPO")
        }
        do {
            let store = SeedStore()
            let model = try SAC(
                env: SeedRecordingEnvironment(
                    env: SeededContinuousTrainingEnvironment(), store: store),
                config: OffPolicyConfig(bufferSize: 64, learningStarts: 100, batchSize: 2), seed: 43
            )
            try await model.learn(totalTimesteps: 4, callbacks: nil)
            try await model.learn(totalTimesteps: 8, callbacks: nil, resetProgress: false)
            try await model.learn(totalTimesteps: 4, callbacks: nil)
            #expect(store.seeds == [43, 47, 43], "SAC")
        }
        do {
            let store = SeedStore()
            let model = try TD3(
                env: SeedRecordingEnvironment(
                    env: SeededContinuousTrainingEnvironment(), store: store),
                config: OffPolicyConfig(bufferSize: 64, learningStarts: 100, batchSize: 2), seed: 43
            )
            try await model.learn(totalTimesteps: 4, callbacks: nil)
            try await model.learn(totalTimesteps: 8, callbacks: nil, resetProgress: false)
            try await model.learn(totalTimesteps: 4, callbacks: nil)
            #expect(store.seeds == [43, 47, 43], "TD3")
        }
    }

    @Test
    @MainActor
    func resumedTypedTrainingDoesNotReplayTheFirstSeed() async throws {
        let observationSpace = Box(low: -100, high: 100, shape: [4])
        let store = SeedStore()
        let ppo = try PPO(
            observationSpace: observationSpace, actionSpace: Discrete(n: 2),
            config: PPOConfig(nSteps: 4, batchSize: 2, nEpochs: 1), seed: 43)
        for (timesteps, resetProgress) in [(4, true), (8, false)] {
            try await ppo.learn(
                environments: [
                    SeedRecordingValueEnvironment(
                        base: try CartPoleValueEnvironment(), store: store)
                ],
                totalTimesteps: timesteps, callbacks: nil, resetProgress: resetProgress)
        }
        #expect(store.seeds == [43, 47])

        let offPolicyStore = SeedStore()
        let dqn = try makeDQN()
        for (timesteps, resetProgress) in [(4, true), (8, false)] {
            try await dqn.learn(
                environments: [
                    SeedRecordingValueEnvironment(
                        base: try CartPoleValueEnvironment(), store: offPolicyStore)
                ],
                totalTimesteps: timesteps, callbacks: nil, resetProgress: resetProgress)
        }
        #expect(offPolicyStore.seeds == [43, 47])
    }

    @Test
    @MainActor
    func evaluationUsesTrainingNormalizationStatistics() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = NormalizedEvaluationCallback.Store()
        let model = try PPO(
            env: try NormalizeObservation(env: SeededDiscreteTrainingEnvironment()),
            policyConfig: PPOPolicyConfig(netArch: .shared([16]), featuresExtractor: .flatten),
            config: PPOConfig(nSteps: 4, batchSize: 2, nEpochs: 1), seed: 43)
        try await model.learn(
            totalTimesteps: 8,
            callbacks: [try NormalizedEvaluationCallback(store, folder: folder)])

        let outcomes = store.outcomes
        #expect(outcomes.count == 2)
        for outcome in outcomes {
            #expect(outcome.training.count > 0)
            #expect(outcome.evaluation == outcome.training)
            #expect(outcome.updatesAfterwards)
        }
        #expect(outcomes.first?.training != outcomes.last?.training)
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
