import Foundation
import MLX
import Testing

@testable import Gymnazo

/// Tests of n-step returns. The sampled transitions are compared with a slow version in plain Swift
/// that reads complete episodes instead of the replay buffer.
@Suite("N-step DQN", .serialized)
struct NStepDQNTests {
    /// One environment's transition. The observation is its position in the list of transitions.
    private struct Transition {
        var reward: Float
        var terminated = false
        var truncated = false
        var mask: [Bool]
        /// Whether training stopped after this transition.
        var stops = false
        var ends: Bool { terminated || truncated }
    }

    private struct Expected: Equatable {
        var reward: Float
        var nextObs: Float
        var done: Float
        var timeout: Float
        var mask: [Bool]
        var discount: Float
    }

    private static let gamma: Float = 0.9

    /// Observations are `1000 * environment + 2 * index`, and the next one is one higher unless the
    /// buffer has to derive it from the next row.
    private func transitions(count: Int, seed: UInt64) -> [Transition] {
        var generator = SeededGenerator(seed: seed)
        return (0..<count).map { index in
            let end = Int.random(in: 0..<8, using: &generator)
            return Transition(
                reward: Float.random(in: -1...1, using: &generator),
                terminated: end == 0, truncated: end == 1,
                mask: [index % 2 == 0, index % 3 == 0, true])
        }
    }

    private func expected(
        _ transitions: [Transition], from index: Int, steps: Int, handlesTimeouts: Bool,
        nextObs: (Int) -> Float
    ) -> Expected {
        var last = index
        var rewards = [transitions[index].reward]
        while rewards.count < steps, !transitions[last].ends, !transitions[last].stops,
            last + 1 < transitions.count
        {
            last += 1
            rewards.append(transitions[last].reward)
        }
        let final = transitions[last]
        let timeout = final.truncated && !final.terminated
        return Expected(
            reward: rewards.reversed().reduce(0) { $1 + Self.gamma * $0 },
            nextObs: nextObs(last),
            done: final.ends && !(handlesTimeouts && timeout) ? 1 : 0,
            timeout: timeout ? 1 : 0, mask: final.mask,
            discount: pow(Self.gamma, Float(rewards.count)))
    }

    private func expectClose(_ actual: Expected, _ expected: Expected) {
        #expect(abs(actual.reward - expected.reward) < 1e-5)
        #expect(abs(actual.discount - expected.discount) < 1e-5)
        #expect(actual.nextObs == expected.nextObs)
        #expect(actual.done == expected.done)
        #expect(actual.timeout == expected.timeout)
        #expect(actual.mask == expected.mask)
    }

    private func rows(_ sample: ReplayBuffer.Sample) throws -> [(obs: Float, result: Expected)] {
        let rewards = sample.rewards.asArray(Float.self)
        let nextObs = sample.nextObs.asArray(Float.self)
        let dones = sample.dones.asArray(Float.self)
        let timeouts = sample.timeouts.asArray(Float.self)
        let masks = try #require(sample.nextActionMasks).asArray(Bool.self)
        let discounts = try #require(sample.discounts).asArray(Float.self)
        return sample.obs.asArray(Float.self).enumerated().map { row, obs in
            (
                obs,
                Expected(
                    reward: rewards[row], nextObs: nextObs[row], done: dones[row],
                    timeout: timeouts[row], mask: Array(masks[(row * 3)..<(row * 3 + 3)]),
                    discount: discounts[row])
            )
        }
    }

    /// Trains one, then three, then two environments, so that the rows of one environment lie at
    /// changing distances and wrap around the end of the buffer.
    @Test(arguments: [2, 3, 5], [200, 37])
    func returnsMatchASlowVersion(steps: Int, bufferSize: Int) throws {
        var buffer = try ReplayBuffer(
            observationSpace: Box(low: 0, high: 10_000, shape: [1]), actionSpace: Discrete(n: 3),
            config: .init(bufferSize: bufferSize, seed: 1))
        var streams: [[Transition]] = []
        var written: [Float] = []
        for (environments, frames) in [(1, 20), (3, 21), (2, 11)] {
            let first = streams.count
            streams += (0..<environments).map {
                transitions(count: frames, seed: UInt64(first + $0))
            }
            buffer.beginRun(numEnvs: environments)
            for frame in 0..<frames {
                let batch = streams[first...].map { $0[frame] }
                let obs = (0..<environments).map { Float(1000 * (first + $0) + 2 * frame) }
                written += obs
                let values = MLXArray(obs, [environments, 1])
                try buffer.addBatch(
                    obs: values, actions: values * 0, rewards: MLXArray(batch.map(\.reward)),
                    nextObs: values + 1, terminations: batch.map(\.terminated),
                    truncations: batch.map(\.truncated), nextActionMasks: batch.map(\.mask))
            }
        }

        var seen: Set<Float> = []
        for (obs, result) in try (0..<20).flatMap({ _ in
            try rows(buffer.sample(30, steps: steps, gamma: Self.gamma))
        }) {
            let stream = Int(obs) / 1000
            let index = (Int(obs) % 1000) / 2
            expectClose(
                result,
                expected(streams[stream], from: index, steps: steps, handlesTimeouts: true) {
                    Float(1000 * stream + 2 * $0 + 1)
                })
            seen.insert(obs)
        }
        #expect(seen.isSubset(of: written.suffix(bufferSize)))
        #expect(seen.count > min(bufferSize, written.count) * 9 / 10)
    }

    /// Training stops twice, and the next observations come from the following rows.
    @Test(arguments: [2, 4], [200, 31])
    func returnsMatchWithDerivedObservationsAndFrameStacks(steps: Int, bufferSize: Int) throws {
        var buffer = try ReplayBuffer(
            observationSpace: Box(low: 0, high: 10_000, shape: [3, 1]),
            actionSpace: Discrete(n: 3),
            config: .init(
                bufferSize: bufferSize, optimizeMemoryUsage: true, handleTimeoutTermination: false,
                frameStack: .init(size: 3), seed: 1))
        var all = transitions(count: 60, seed: 9)
        for stop in [17, 40] { all[stop].stops = true }
        // An episode's observations count up by 1, and episodes are 100 apart.
        var obs: [Float] = []
        var starts: [Int] = []
        for (index, transition) in all.enumerated() {
            let startsEpisode = index == 0 || all[index - 1].ends || all[index - 1].stops
            starts.append(startsEpisode ? index : starts[index - 1])
            obs.append(startsEpisode ? Float(100 * (index + 1)) : obs[index - 1] + 1)
            if index == 0 || all[index - 1].stops { buffer.beginRun(numEnvs: 1) }
            let frame = { (value: Float) in MLXArray([0, 0, value] as [Float], [3, 1]) }
            try buffer.add(
                obs: frame(obs[index]), action: MLXArray(Int32(0)),
                reward: MLXArray(transition.reward), nextObs: frame(obs[index] + 1),
                terminated: transition.terminated, truncated: transition.truncated,
                nextActionMask: transition.mask)
        }

        func stack(endingAt index: Int, oldest: Int) -> [Float] {
            (0..<3).reversed().map { obs[max(index - $0, starts[index], oldest)] }
        }
        // Two rows hold the last observation before a stop, and the oldest row has none after it.
        let oldest = max(0, all.count - (bufferSize - 1) + (bufferSize == 31 ? 1 : 0))
        var seen: Set<Int> = []
        for _ in 0..<20 {
            let sample = try buffer.sample(25, steps: steps, gamma: Self.gamma)
            let stacks = sample.obs.asArray(Float.self)
            let nextStacks = sample.nextObs.asArray(Float.self)
            let rewards = sample.rewards.asArray(Float.self)
            let dones = sample.dones.asArray(Float.self)
            let discounts = try #require(sample.discounts).asArray(Float.self)
            for row in 0..<25 {
                let index = try #require(obs.firstIndex(of: stacks[row * 3 + 2]))
                seen.insert(index)
                #expect(index >= oldest)
                #expect(
                    Array(stacks[(row * 3)..<(row * 3 + 3)])
                        == stack(endingAt: index, oldest: oldest))
                var last = 0
                let result = expected(all, from: index, steps: steps, handlesTimeouts: false) {
                    last = $0
                    return obs[$0] + 1
                }
                #expect(abs(rewards[row] - result.reward) < 1e-5)
                #expect(abs(discounts[row] - result.discount) < 1e-5)
                #expect(dones[row] == result.done)
                // The next observation of a finished episode is never used.
                if result.done == 0 {
                    #expect(
                        Array(nextStacks[(row * 3)..<(row * 3 + 3)])
                            == stack(endingAt: last, oldest: oldest).dropFirst() + [
                                result.nextObs
                            ])
                }
            }
        }
        #expect(seen.count == all.count - oldest)
    }

    @Test
    func oneStepSamplesAreTheUsualOnes() throws {
        var buffer = try ReplayBuffer(
            observationSpace: Box(low: 0, high: 100, shape: [1]), actionSpace: Discrete(n: 2),
            config: .init(bufferSize: 10, seed: 1))
        for value in 0..<10 {
            try buffer.add(
                obs: MLXArray([Float(value)]), action: MLXArray(Int32(0)),
                reward: MLXArray(Float(value)), nextObs: MLXArray([Float(value + 1)]),
                terminated: false, truncated: false)
        }
        var other = buffer
        let usual = try buffer.sample(8)
        let oneStep = try other.sample(8, steps: 1, gamma: 0.9)
        #expect(oneStep.discounts == nil)
        #expect(oneStep.rewards.asArray(Float.self) == usual.rewards.asArray(Float.self))
        #expect(oneStep.nextObs.asArray(Float.self) == usual.nextObs.asArray(Float.self))
    }

    @Test
    func targetsUseTheDiscountOfEachTransition() {
        let target = DQNMath.target(
            rewards: MLXArray([1, 2, 3] as [Float]), dones: MLXArray([0, 0, 1] as [Float]),
            nextQ: MLXArray([10, 20, 30] as [Float], [3, 1]), gamma: 0.9,
            discounts: MLXArray([0.5, 0.25, 0.5] as [Float]))
        #expect(target.shape == [3, 1])
        #expect(target.asArray(Float.self) == [6, 7, 3])
    }

    private func agent(nSteps: Int, doubleQ: Bool = false) throws -> DQN {
        try DQN(
            env: ValueEnvAdapter(StrictMaskBoxEnvironment(terminates: false)),
            learningRate: ConstantLearningRate(0.01),
            policyConfig: DQNPolicyConfig(netArch: [8], featuresExtractor: .flatten),
            config: DQNConfig(
                bufferSize: 64, learningStarts: 8, batchSize: 8,
                trainFrequency: .init(frequency: 2), targetUpdateInterval: 10, doubleQ: doubleQ,
                nSteps: nSteps),
            seed: 5)
    }

    @Test(arguments: [false, true])
    func nStepAgentsTrainRepeatablyAndAreSaved(doubleQ: Bool) async throws {
        var weights: [[Float]] = []
        for nSteps in [1, 3, 3] {
            let agent = try agent(nSteps: nSteps, doubleQ: doubleQ)
            try await agent.learn(totalTimesteps: 60, callbacks: nil)
            weights.append(await agent.policyParameterValues())
        }
        #expect(weights[1] == weights[2])
        #expect(weights[0] != weights[1])
        #expect(weights[1].allSatisfy { $0.isFinite })

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let agent = try agent(nSteps: 3, doubleQ: doubleQ)
        try await agent.learn(totalTimesteps: 30, callbacks: nil)
        try await agent.save(to: directory)
        let loaded = try await DQN.load(
            from: directory,
            env: ValueEnvAdapter(StrictMaskBoxEnvironment(terminates: false)))
        #expect(loaded.config.nSteps == 3)
        let before = await loaded.policyParameterValues()
        try await loaded.learn(totalTimesteps: 60, callbacks: nil, resetProgress: false)
        #expect(await loaded.policyParameterValues() != before)
    }

    @Test
    func nStepsMustBePositive() throws {
        #expect(throws: GymnazoError.self) { try agent(nSteps: 0) }
    }
}
