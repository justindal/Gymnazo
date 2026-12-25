import Foundation
import MLX
import Synchronization
import Testing

@testable import Gymnazo

private protocol StoppableAgent: Actor {
    var numTimesteps: Int { get }
    func learn(totalTimesteps: Int, callbacks: LearnCallbacks?, resetProgress: Bool) async throws
    func evaluate(episodes: Int, deterministic: Bool, callbacks: EvaluateCallbacks?) async throws
        -> EvaluationResult
    func stop()
}

extension DQN: StoppableAgent {}
extension PPO: StoppableAgent {}
extension SAC: StoppableAgent {}
extension TD3: StoppableAgent {}
extension TabularAgent: StoppableAgent {}

/// Holds the threads of its callers until it opens.
private final class ThreadGate: @unchecked Sendable {
    private let condition = NSCondition()
    private var held = 0
    private var isOpen = false
    private var gaveUp = false

    var heldThreads: Int { condition.withLock { held } }
    var timedOut: Bool { condition.withLock { gaveUp } }

    func open() {
        condition.withLock {
            isOpen = true
            condition.broadcast()
        }
    }

    func hold(upTo seconds: TimeInterval) {
        condition.withLock {
            held += 1
            let deadline = Date(timeIntervalSinceNow: seconds)
            while !isOpen && !gaveUp {
                if !condition.wait(until: deadline) { gaveUp = true }
            }
            condition.broadcast()
        }
    }
}

/// Blocks its thread in every step, like an agent that waits for the GPU.
private struct BlockingEnvironment: Env {
    let observationSpace: any Space = Box(low: -1, high: 1, shape: [4])
    let actionSpace: any Space = Discrete(n: 2)
    var spec: EnvSpec?
    var renderMode: RenderMode?
    let gate: ThreadGate

    init(gate: ThreadGate) { self.gate = gate }

    mutating func reset(seed _: UInt64?, options _: EnvOptions?) throws -> Reset {
        Reset(obs: MLXArray([0, 0, 0, 0] as [Float]))
    }

    mutating func step(_: MLXArray) throws -> Step {
        gate.hold(upTo: 10)
        return Step(
            obs: MLXArray([0, 0, 0, 0] as [Float]), reward: 0, terminated: false, truncated: false)
    }
}

/// Never ends its episode.
private struct EndlessEnvironment: Env {
    let observationSpace: any Space = Discrete(n: 1)
    let actionSpace: any Space = Discrete(n: 2)
    var spec: EnvSpec?
    var renderMode: RenderMode?

    mutating func reset(seed _: UInt64?, options _: EnvOptions?) throws -> Reset {
        Reset(obs: MLXArray(Int32(0)))
    }

    mutating func step(_: MLXArray) throws -> Step {
        Step(obs: MLXArray(Int32(0)), reward: 0, terminated: false, truncated: false)
    }
}

@Suite("Agent concurrency", .serialized)
struct AgentConcurrencyTests {
    private func discreteAgents() throws -> [any StoppableAgent] {
        [
            try DQN(
                env: SeededDiscreteTrainingEnvironment(),
                policyConfig: DQNPolicyConfig(netArch: [8], featuresExtractor: .flatten),
                config: DQNConfig(bufferSize: 64, learningStarts: 0, batchSize: 2), seed: 1),
            try PPO(
                env: SeededDiscreteTrainingEnvironment(),
                policyConfig: PPOPolicyConfig(netArch: .shared([8]), featuresExtractor: .flatten),
                config: PPOConfig(nSteps: 8, batchSize: 4, nEpochs: 1), seed: 1),
            try TabularAgent(env: EndlessEnvironment(), updateRule: .qLearning, seed: 1),
        ]
    }

    private func continuousAgents() throws -> [any StoppableAgent] {
        let config = OffPolicyConfig(bufferSize: 64, learningStarts: 2, batchSize: 2)
        return [
            try SAC(
                env: SeededContinuousTrainingEnvironment(),
                networksConfig: SACNetworksConfig(
                    actor: SACActorConfig(netArch: .shared([8]), featuresExtractor: .flatten),
                    critic: SACCriticConfig(netArch: [8], featuresExtractor: .flatten)),
                config: config, seed: 1),
            try TD3(
                env: SeededContinuousTrainingEnvironment(),
                policyConfig: TD3PolicyConfig(netArch: .shared([8]), featuresExtractor: .flatten),
                config: config, seed: 1),
        ]
    }

    @Test(.timeLimit(.minutes(2)))
    func stopEndsTrainingWithoutCallbacks() async throws {
        let totalTimesteps = 20_000
        for agent in try discreteAgents() + continuousAgents() {
            let training = Task {
                try await agent.learn(
                    totalTimesteps: totalTimesteps, callbacks: nil, resetProgress: true)
            }
            while await agent.numTimesteps == 0 { await Task.yield() }
            await agent.stop()
            try await training.value

            let timesteps = await agent.numTimesteps
            #expect(timesteps > 0 && timesteps < totalTimesteps, "\(type(of: agent))")
        }
    }

    @Test(.timeLimit(.minutes(1)))
    func stopEndsVectorTrainingWithoutCallbacks() async throws {
        let totalTimesteps = 20_000
        let dqn = try DQN(
            observationSpace: Box(low: -100, high: 100, shape: [4]), actionSpace: Discrete(n: 2),
            policyConfig: DQNPolicyConfig(netArch: [8], featuresExtractor: .flatten),
            config: DQNConfig(bufferSize: 64, learningStarts: 0, batchSize: 2), seed: 1)
        let ppo = try PPO(
            observationSpace: Box(low: -100, high: 100, shape: [4]), actionSpace: Discrete(n: 2),
            policyConfig: PPOPolicyConfig(netArch: .shared([8]), featuresExtractor: .flatten),
            config: PPOConfig(nSteps: 8, batchSize: 4, nEpochs: 1), seed: 1)
        let training = Task {
            let environments = [try CartPoleValueEnvironment(), try CartPoleValueEnvironment()]
            try await dqn.learn(environments: environments, totalTimesteps: totalTimesteps)
            try await ppo.learn(environments: environments, totalTimesteps: totalTimesteps)
        }
        while await dqn.numTimesteps == 0 { await Task.yield() }
        await dqn.stop()
        while await ppo.numTimesteps == 0 { await Task.yield() }
        await ppo.stop()
        try await training.value

        #expect(await dqn.numTimesteps < totalTimesteps)
        #expect(await ppo.numTimesteps < totalTimesteps)
    }

    @Test(.timeLimit(.minutes(2)))
    func ppoActsWhileItUpdates() async throws {
        // One rollout and 400 gradient steps.
        let agent = try PPO(
            observationSpace: Box(low: -100, high: 100, shape: [4]), actionSpace: Discrete(n: 2),
            config: PPOConfig(nSteps: 64, batchSize: 16, nEpochs: 50), seed: 1)
        let phase = Mutex(TrainingPhase.preparing)
        let isFinished = Mutex(false)
        let learning = Task {
            defer { isFinished.withLock { $0 = true } }
            try await agent.learn(
                environments: [try CartPoleValueEnvironment(), try CartPoleValueEnvironment()],
                totalTimesteps: 128,
                callbacks: LearnCallbacks(onPhase: { new in phase.withLock { $0 = new } }))
        }

        var actionsDuringUpdate = 0
        while !isFinished.withLock({ $0 }) {
            _ = try await agent.act(observation: [0, 0, 0, 0])
            let current = phase.withLock { $0 }
            if current == .compiling || current == .updating { actionsDuringUpdate += 1 }
        }
        try await learning.value
        // An action from just before the update can be counted too.
        #expect(actionsDuringUpdate > 10)
    }

    @Test(.timeLimit(.minutes(1)))
    func stopEndsEvaluationWithoutCallbacks() async throws {
        let agent = try TabularAgent(env: EndlessEnvironment(), updateRule: .qLearning, seed: 1)
        let evaluation = Task { try await agent.evaluate(episodes: 1) }
        // Stopping before the evaluation has started has no effect, so keep asking.
        let stopping = Task {
            while !Task.isCancelled {
                await agent.stop()
                try? await Task.sleep(for: .milliseconds(1))
            }
        }
        let result = try await evaluation.value
        stopping.cancel()

        #expect(result.episodeRewards.isEmpty)
    }

    @Test(.timeLimit(.minutes(1)))
    func blockedAgentsLeaveSharedThreadsFree() async throws {
        let gate = ThreadGate()
        let agents = try (0...ProcessInfo.processInfo.activeProcessorCount).map { _ in
            try DQN(
                env: BlockingEnvironment(gate: gate),
                policyConfig: DQNPolicyConfig(netArch: [8], featuresExtractor: .flatten),
                config: DQNConfig(bufferSize: 8, learningStarts: 8, batchSize: 1), seed: 1)
        }
        try await withThrowingTaskGroup(of: Void.self) { group in
            for agent in agents {
                group.addTask { try await agent.learn(totalTimesteps: 1, callbacks: nil) }
            }
            // This needs a shared thread while more agents than the machine has cores are blocked.
            group.addTask {
                while gate.heldThreads < agents.count {
                    try await Task.sleep(for: .milliseconds(1))
                }
                gate.open()
            }
            try await group.waitForAll()
        }

        #expect(!gate.timedOut)
    }
}
