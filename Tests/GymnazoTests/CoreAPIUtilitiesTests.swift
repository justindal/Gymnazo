import MLX
import Testing

@testable import Gymnazo

@Suite("Core API utilities")
struct CoreAPIUtilitiesTests {
    /// A one-dimensional walk whose behavior each test can break.
    struct WalkEnv: Env {
        enum Fault { case none, sharedBuffer, unseeded, outsideSpace, nanReward }

        let observationSpace: any Space = Box(low: -10, high: 10, shape: [1])
        let actionSpace: any Space = Discrete(n: 2)
        var spec: EnvSpec? = nil
        var renderMode: RenderMode? = nil

        var fault: Fault = .none
        var position: Float = 0
        var calls: Float = 0
        let buffer = MLXArray([Float(0)])

        mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
            calls += 1
            position = fault == .unseeded ? calls / 10 : Float((seed ?? 0) % 3) / 10
            return Reset(obs: observation())
        }

        mutating func step(_ action: MLXArray) throws -> Step {
            position += action.asArray(Int32.self)[0] == 1 ? 1 : -1
            let reward: Double = fault == .nanReward ? .nan : 1
            return Step(obs: observation(), reward: reward, terminated: false, truncated: false)
        }

        func render() throws -> RenderOutput? {
            renderMode == .ansi ? .ansi("position \(position)") : nil
        }

        private func observation() -> MLXArray {
            let value = fault == .outsideSpace ? Float(100) : position
            if fault == .sharedBuffer {
                buffer[0] = MLXArray(value)
                return buffer
            }
            return MLXArray([value])
        }
    }

    // MARK: checkEnv

    @Test
    func checkEnvPassesBundledEnvironments() async throws {
        for id in ["CartPole-v1", "FrozenLake-v1", "Pendulum-v1", "Taxi-v4"] {
            let env = try await Gymnazo.make(id)
            try Gymnazo.checkEnv(env.unwrapped, skipRenderCheck: true)
        }
    }

    @Test
    func checkEnvChecksRenderOutput() async throws {
        let env = try await Gymnazo.make("FrozenLake-v1", options: ["render_mode": "ansi"])
        let warnings = try Gymnazo.checkEnv(env)
        #expect(warnings.contains { $0.contains("wrapped") })

        var walk = WalkEnv()
        walk.renderMode = .ansi
        walk.spec = EnvSpec(
            id: "Walk-v0",
            entryPoint: { _ in WalkEnv() },
            metadata: EnvMetadata(renderModes: [.rgbArray], renderFPS: 30)
        )
        #expect(throws: EnvCheckError.self) { try Gymnazo.checkEnv(walk) }
    }

    @Test
    func checkEnvWarnsWithoutRenderMode() throws {
        let warnings = try Gymnazo.checkEnv(WalkEnv())
        #expect(warnings.contains { $0.contains("No render mode") })
    }

    @Test
    func checkEnvCatchesFaults() throws {
        for fault in [WalkEnv.Fault.sharedBuffer, .unseeded, .outsideSpace, .nanReward] {
            var env = WalkEnv()
            env.fault = fault
            #expect(throws: EnvCheckError.self, "fault \(fault)") {
                try Gymnazo.checkEnv(env)
            }
        }
    }

    @Test
    func checkEnvSkipsDeterminismForNondeterministicSpecs() throws {
        var env = WalkEnv()
        env.fault = .unseeded
        env.spec = EnvSpec(id: "Walk-v0", entryPoint: { _ in WalkEnv() }, nondeterministic: true)
        try Gymnazo.checkEnv(env)
    }

    struct PushEnv: Env {
        let observationSpace: any Space = Box(low: -10, high: 10, shape: [1])
        let actionSpace: any Space
        var spec: EnvSpec? = nil
        var renderMode: RenderMode? = nil

        mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
            Reset(obs: MLXArray([Float(0)]))
        }

        mutating func step(_ action: MLXArray) throws -> Step {
            Step(obs: MLXArray([Float(1)]), reward: 0, terminated: true, truncated: false)
        }
    }

    @Test
    func checkEnvWarnsAboutAsymmetricActionBox() throws {
        let symmetric = PushEnv(actionSpace: Box(low: -1, high: 1, shape: [1]))
        #expect(!(try Gymnazo.checkEnv(symmetric)).contains { $0.contains("not symmetric") })

        let asymmetric = PushEnv(actionSpace: Box(low: 0, high: 2, shape: [1]))
        #expect((try Gymnazo.checkEnv(asymmetric)).contains { $0.contains("not symmetric") })
    }

    // MARK: Wrapper attributes

    @Test
    func wrapperLookupFindsOutermostMatch() async throws {
        let env = try await Gymnazo.make("CartPole-v1", recordEpisodeStatistics: true)
        #expect(env.hasWrapper(TimeLimit.self))
        #expect(env.hasWrapper(OrderEnforcing.self))
        #expect(env.hasWrapper(CartPole.self))
        #expect(!env.hasWrapper(NormalizeReward.self))
        #expect(env.wrapper(of: (any Wrapper).self) != nil)
        #expect(env.wrapperStack.count == 5)
        #expect(env.wrapperStack.last is CartPole)
        #expect(env.wrapperAttribute(\RecordEpisodeStatistics.episodeCount) == 0)
        #expect(env.wrapperAttribute(\NormalizeReward.gamma) == nil)
    }

    @Test
    func setWrapperAttributeWritesThroughValueWrappers() async throws {
        var env = try await Gymnazo.make("CartPole-v1")
        _ = try env.reset(seed: 0)

        let set = env.setWrapperAttribute(\CartPole.state, [0, 0, 0.5, 0])
        #expect(set)
        #expect(env.wrapperAttribute(\CartPole.state) == [0, 0, 0.5, 0])
        #expect(env.unwrapped is CartPole)
        #expect((env.unwrapped as? CartPole)?.state == [0, 0, 0.5, 0])

        let changed = env.updateWrapper(of: CartPole.self) { $0.renderMode = .rgbArray }
        #expect(changed)
        #expect(env.renderMode == .rgbArray)
        let missing = env.updateWrapper(of: NormalizeReward.self) { _ in }
        #expect(!missing)
    }

    @Test
    func updateWrapperKeepsStructWrapperOrder() throws {
        var env: any Env = CartPole().rewardsTransformed { $0 * 2 }
        env = try env.timeLimited(3)
        let changed = env.updateWrapper(of: CartPole.self) { $0.steps_beyond_terminated = 7 }
        #expect(changed)
        #expect(env is TimeLimit)
        #expect(env.wrapper(of: TransformReward.self) != nil)
        #expect(env.wrapperAttribute(\CartPole.steps_beyond_terminated) == 7)
    }
}
