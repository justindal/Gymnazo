import Foundation
import MLX
import Testing

@testable import Gymnazo

extension DQN {
    fileprivate var storedPriorities: [Float]? {
        buffer.flatMap { buffer in buffer.priorities?.prefix(buffer.count) }
    }
}

@Suite("Prioritized replay", .serialized)
struct PrioritizedReplayTests {
    private static let settings = PrioritizedReplay()

    private func buffer(
        size: Int, optimizeMemoryUsage: Bool = false, settings: PrioritizedReplay? = settings
    ) throws -> ReplayBuffer {
        var buffer = try ReplayBuffer(
            observationSpace: Box(low: 0, high: 10_000, shape: [1]), actionSpace: Discrete(n: 2),
            config: .init(
                bufferSize: size, optimizeMemoryUsage: optimizeMemoryUsage,
                handleTimeoutTermination: !optimizeMemoryUsage, seed: 1))
        buffer.prioritize(settings)
        return buffer
    }

    /// Adds transitions whose reward is their number.
    private func add(_ range: Range<Int>, to buffer: inout ReplayBuffer) throws {
        for value in range {
            try buffer.add(
                obs: MLXArray([Float(value)]), action: MLXArray(Int32(0)),
                reward: MLXArray(Float(value)), nextObs: MLXArray([Float(value + 1)]),
                terminated: false, truncated: false)
        }
    }

    // MARK: Priorities

    /// Compares the shares of many samples with priorities that a plain list keeps.
    @Test(arguments: [1, 5, 16, 23])
    func rowsAreSampledInProportionToTheirPriority(rows: Int) {
        var generator = SeededGenerator(seed: 4)
        let settings = PrioritizedReplay(alpha: 0.7, epsilon: 0.01)
        var priorities = ReplayPriorities(rows: rows, settings: settings)
        var plain = [Double](repeating: 0, count: rows)
        for _ in 0..<200 {
            let row = Int.random(in: 0..<rows, using: &generator)
            switch Int.random(in: 0..<4, using: &generator) {
            case 0:
                priorities.addTransition(at: row)
                plain[row] = Double(priorities.highest)
            case 1 where rows > 1:
                priorities.removeTransition(at: row)
                plain[row] = 0
            default:
                let error = Float.random(in: -3...3, using: &generator)
                priorities.update(error: error, at: row)
                plain[row] = pow(Double(abs(error)) + 0.01, 0.7)
            }
        }
        priorities.update(error: 1, at: 0)
        plain[0] = pow(1.01, 0.7)

        let draws = 20_000
        var counts = [Double](repeating: 0, count: rows)
        for _ in 0..<(draws / 20) {
            for row in priorities.sample(20, using: &generator) { counts[row] += 1 }
        }
        let total = plain.reduce(0, +)
        for row in 0..<rows {
            #expect(abs(Double(priorities[row]) - plain[row]) < 1e-5)
            #expect(abs(counts[row] / Double(draws) - plain[row] / total) < 0.015)
            if plain[row] == 0 { #expect(counts[row] == 0) }
        }

        let sampled = (0..<rows).filter { plain[$0] > 0 }
        let weights = priorities.weights(of: sampled, beta: 0.5)
        let raw = sampled.map { pow(plain[$0] / total * Double(sampled.count), -0.5) }
        for (weight, value) in zip(weights, raw) {
            #expect(abs(Double(weight) - value / raw.max()!) < 1e-5)
        }
    }

    @Test
    func errorsThatAreNoNumbersKeepSamplingAlive() {
        var priorities = ReplayPriorities(rows: 4, settings: Self.settings)
        for row in 0..<4 { priorities.addTransition(at: row) }
        priorities.update(error: .nan, at: 1)
        priorities.update(error: .infinity, at: 2)
        #expect(priorities.prefix(4) == [1, 1, 1, 1])
    }

    // MARK: Replay buffer

    @Test
    func largeErrorsAreSampledMoreOften() throws {
        var buffer = try buffer(size: 8)
        try add(0..<8, to: &buffer)
        buffer.updatePriorities(of: Array(0..<8), errors: [0, 0, 0, 9, 0, 0, 0, 0])
        let sample = try buffer.sample(8, steps: 1, gamma: 0.9, beta: 1)
        let rewards = sample.rewards.asArray(Float.self)
        #expect(rewards.filter { $0 == 3 }.count > 6)
        #expect(sample.transitions == rewards.map(Int.init))
        #expect(sample.discounts == nil)
    }

    /// Only the newest transitions that still have a next observation can be drawn, and errors of
    /// overwritten ones change nothing.
    @Test(arguments: [false, true], [1, 3])
    func overwrittenTransitionsAreGone(optimizeMemoryUsage: Bool, steps: Int) throws {
        var buffer = try buffer(size: 8, optimizeMemoryUsage: optimizeMemoryUsage)
        try add(0..<5, to: &buffer)
        buffer.beginRun(numEnvs: 1)
        try add(100..<106, to: &buffer)
        // The row for the last observation before the stop takes a number too.
        let expected: Set<Float> =
            optimizeMemoryUsage
            ? [100, 101, 102, 103, 104, 105] : [3, 4, 100, 101, 102, 103, 104, 105]
        let before = try #require(buffer.priorities).prefix(8)
        buffer.updatePriorities(of: [0, 1, 2], errors: [50, 50, 50])
        #expect(buffer.priorities?.prefix(8) == before)

        var seen: Set<Float> = []
        for _ in 0..<20 {
            let sample = try buffer.sample(8, steps: steps, gamma: 1)
            seen.formUnion(sample.obs.asArray(Float.self))
            let weights = try #require(sample.weights).asArray(Float.self)
            #expect(weights.allSatisfy { abs($0 - 1) < 1e-5 })
            // Every transition can be found again by its number.
            buffer.updatePriorities(
                of: sample.transitions, errors: Array(repeating: 1, count: 8))
        }
        #expect(seen == expected)
    }

    @Test
    func turningItOnLaterCoversStoredTransitions() throws {
        var buffer = try buffer(size: 8, optimizeMemoryUsage: true, settings: nil)
        try add(0..<4, to: &buffer)
        buffer.beginRun(numEnvs: 1)
        try add(100..<102, to: &buffer)
        buffer.prioritize(Self.settings)
        #expect(buffer.priorities?.prefix(8) == [1, 1, 1, 1, 0, 1, 1, 0])
        try add(102..<105, to: &buffer)
        #expect(buffer.priorities?.prefix(8) == [1, 1, 0, 1, 0, 1, 1, 1])
        buffer.prioritize(nil)
        #expect(try buffer.sample(4, steps: 1, gamma: 1).weights == nil)
    }

    // MARK: Training

    @Test
    func theLossScalesWithTheWeights() {
        let loss = DQNMath.loss(
            selectedQ: MLXArray([0, 0] as [Float], [2, 1]),
            targetQ: MLXArray([0.5, 3] as [Float], [2, 1]),
            weights: MLXArray([1, 0.5] as [Float]))
        #expect(loss.item(Float.self) == (0.125 + 0.5 * 2.5) / 2)
    }

    @Test
    func betaRisesToOne() {
        let settings = PrioritizedReplay(beta: 0.4)
        #expect(settings.beta(progressRemaining: 1) == 0.4)
        #expect(abs(settings.beta(progressRemaining: 0.5) - 0.7) < 1e-12)
        #expect(settings.beta(progressRemaining: -0.1) == 1)
    }

    private func agent(
        _ settings: PrioritizedReplay?, optimizeMemoryUsage: Bool = false, nSteps: Int = 1,
        gradientSteps: Int = 1
    ) throws -> DQN {
        try DQN(
            env: ValueEnvAdapter(StrictMaskBoxEnvironment(terminates: false)),
            learningRate: ConstantLearningRate(0.01),
            policyConfig: DQNPolicyConfig(netArch: [8], featuresExtractor: .flatten),
            config: DQNConfig(
                bufferSize: 32, learningStarts: 8, batchSize: 8,
                trainFrequency: .init(frequency: 2), gradientSteps: .fixed(gradientSteps),
                targetUpdateInterval: 10, optimizeMemoryUsage: optimizeMemoryUsage,
                handleTimeoutTermination: !optimizeMemoryUsage, nSteps: nSteps,
                prioritizedReplay: settings),
            seed: 5)
    }

    @Test(arguments: [false, true], [1, 3])
    func agentsTrainRepeatably(optimizeMemoryUsage: Bool, nSteps: Int) async throws {
        var weights: [[Float]] = []
        var priorities: [[Float]] = []
        for settings in [nil, Self.settings, Self.settings] {
            let agent = try agent(
                settings, optimizeMemoryUsage: optimizeMemoryUsage, nSteps: nSteps,
                gradientSteps: 3)
            try await agent.learn(totalTimesteps: 60, callbacks: nil)
            weights.append(await agent.policyParameterValues())
            priorities.append(await agent.storedPriorities ?? [])
        }
        #expect(weights[0] != weights[1])
        #expect(weights[1] == weights[2])
        #expect(weights[1].allSatisfy { $0.isFinite })
        #expect(priorities[0].isEmpty)
        #expect(priorities[1] == priorities[2])
        #expect(Set(priorities[1]).count > 4)
    }

    /// Errors wait for two more gradient steps, unless training ends first.
    @Test
    func theLastErrorsArriveAtTheEndOfTraining() async throws {
        let agent = try agent(Self.settings)
        try await agent.learn(totalTimesteps: 8, callbacks: nil)
        #expect(await agent.gradientSteps == 1)
        let priorities = try #require(await agent.storedPriorities)
        #expect(priorities.contains { $0 != 1 })
    }

    @Test
    func checkpointsKeepTheSettingsAndPriorities() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let settings = PrioritizedReplay(alpha: 0.5, beta: 0.3, epsilon: 0.01)
        let agent = try agent(settings)
        try await agent.learn(totalTimesteps: 40, callbacks: nil)
        try await agent.save(to: directory)

        func environment() throws -> any Env {
            try ValueEnvAdapter(StrictMaskBoxEnvironment(terminates: false))
        }
        let loaded = try await DQN.load(from: directory, env: try environment())
        #expect(loaded.config.prioritizedReplay == settings)
        #expect(await loaded.storedPriorities == agent.storedPriorities)
        try await loaded.learn(totalTimesteps: 60, callbacks: nil, resetProgress: false)
        #expect(await loaded.storedPriorities != agent.storedPriorities)

        let uniform = try await DQN.load(
            from: directory, env: try environment(),
            config: DQNConfig(bufferSize: 32, learningStarts: 8, batchSize: 8))
        try await uniform.learn(totalTimesteps: 60, callbacks: nil, resetProgress: false)
        #expect(await uniform.storedPriorities == nil)
    }

    @Test(arguments: [
        PrioritizedReplay(alpha: -0.1), PrioritizedReplay(alpha: 1.1),
        PrioritizedReplay(beta: 2), PrioritizedReplay(epsilon: 0),
    ])
    func settingsOutOfRangeThrow(settings: PrioritizedReplay) {
        #expect(throws: GymnazoError.self) { try agent(settings) }
    }
}
