import MLX
import Testing

@testable import Gymnazo

/// Observation is `[action, steps]`; reward is 1 per step; terminates after `episodeLength` steps.
private final class EchoCountingEnv: Env {
    let actionSpace: any Space
    let observationSpace: any Space
    var spec: EnvSpec? = nil
    var renderMode: RenderMode? = nil
    var actions: [Float] = []
    private var steps = 0
    private let episodeLength: Int

    init(episodeLength: Int = 100, actionSpace: any Space = Box(low: -2, high: 2, shape: [1])) {
        self.episodeLength = episodeLength
        self.actionSpace = actionSpace
        self.observationSpace = Box(low: -100, high: 100, shape: [2])
    }

    func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        steps = 0
        actions = []
        return Reset(obs: MLXArray([Float(0), Float(0)]))
    }

    func step(_ action: MLXArray) throws -> Step {
        steps += 1
        let value = action.asType(.float32).reshaped([-1]).asArray(Float.self)[0]
        actions.append(value)
        return Step(
            obs: MLXArray([value, Float(steps)]),
            reward: 1,
            terminated: steps >= episodeLength,
            truncated: false
        )
    }
}

/// Emits a flat composite observation from a fixed array.
private final class CompositeEnv: Env {
    let actionSpace: any Space = Discrete(n: 2)
    let observationSpace: any Space
    var spec: EnvSpec? = nil
    var renderMode: RenderMode? = nil
    private let value: [Float]

    init(observationSpace: any Space, value: [Float]) {
        self.observationSpace = observationSpace
        self.value = value
    }

    func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        Reset(obs: MLXArray(value))
    }

    func step(_ action: MLXArray) throws -> Step {
        Step(obs: MLXArray(value), reward: 0, terminated: false, truncated: false)
    }
}

private func floats(_ array: MLXArray) -> [Float] {
    array.asType(.float32).reshaped([-1]).asArray(Float.self)
}

private func ints(_ array: MLXArray) -> [Int] {
    array.asType(.int32).reshaped([-1]).asArray(Int32.self).map { Int($0) }
}

@Suite("Gymnasium wrapper parity on the Env path")
struct EnvWrapperParityTests {
    @Test
    func repeatActionSumsRewardsAndStopsAtTermination() throws {
        var env = try EchoCountingEnv(episodeLength: 5).actionsRepeated(3)
        _ = try env.reset(seed: 0)
        let first = try env.step(MLXArray([Float(1)]))
        #expect(first.reward == 3)
        #expect(floats(first.obs) == [1, 3])
        let second = try env.step(MLXArray([Float(1)]))
        #expect(second.reward == 2)
        #expect(second.terminated)
        #expect(throws: GymnazoError.self) { try EchoCountingEnv().actionsRepeated(0) }
    }

    @Test
    func maxAndSkipPoolsTheLastTwoObservations() throws {
        var env = try EchoCountingEnv().maxAndSkip(4)
        _ = try env.reset(seed: 0)
        let result = try env.step(MLXArray([Float(-1)]))
        #expect(result.reward == 4)
        #expect(floats(result.obs) == [-1, 4])
        #expect(throws: GymnazoError.self) { try EchoCountingEnv().maxAndSkip(1) }
    }

    @Test
    func delayObservationReturnsZerosFirst() throws {
        var env = try EchoCountingEnv().observationsDelayed(by: 2)
        #expect(try floats(env.reset(seed: 0).obs) == [0, 0])
        #expect(try floats(env.step(MLXArray([Float(1)])).obs) == [0, 0])
        #expect(try floats(env.step(MLXArray([Float(2)])).obs) == [0, 0])
        #expect(try floats(env.step(MLXArray([Float(1.5)])).obs) == [1, 1])
        #expect(try floats(env.reset(seed: 0).obs) == [0, 0])
        #expect(throws: GymnazoError.self) { try EchoCountingEnv().observationsDelayed(by: -1) }
    }

    @Test
    func stickyActionIsReproducibleAndRepeats() throws {
        func run(seed: UInt64) throws -> [Float] {
            let base = EchoCountingEnv()
            var env = try base.stickyActions(probability: 0.5, duration: 1...3)
            _ = try env.reset(seed: seed)
            for index in 0..<40 {
                _ = try env.step(MLXArray([Float(index % 2)]))
            }
            return base.actions
        }
        let first = try run(seed: 3)
        #expect(try first == run(seed: 3))
        let expected = (0..<40).map { Float($0 % 2) }
        #expect(first != expected)
        #expect(first[0] == 0)

        let base = EchoCountingEnv()
        var never = try base.stickyActions(probability: 0)
        _ = try never.reset(seed: 0)
        for index in 0..<10 { _ = try never.step(MLXArray([Float(index)])) }
        #expect(base.actions == (0..<10).map { Float($0) })

        #expect(throws: GymnazoError.self) { try EchoCountingEnv().stickyActions(probability: 1) }
        #expect(throws: GymnazoError.self) {
            try EchoCountingEnv().stickyActions(probability: 0.1, duration: 0...2)
        }
    }

    @Test
    func timeAwareAppendsStepsForBoxObservations() throws {
        var env = try EchoCountingEnv().timeLimited(10).timeAware()
        let space = try #require(env.observationSpace as? Box)
        #expect(space.shape == [3])
        #expect(floats(space.high) == [100, 100, 10])
        #expect(try floats(env.reset(seed: 0).obs) == [0, 0, 0])
        #expect(try floats(env.step(MLXArray([Float(1)])).obs) == [1, 1, 1])

        var normalized = try EchoCountingEnv().timeAware(normalizeTime: true, maxEpisodeSteps: 4)
        _ = try normalized.reset(seed: 0)
        #expect(try floats(normalized.step(MLXArray([Float(1)])).obs)[2] == 0.25)

        #expect(throws: GymnazoError.self) { try EchoCountingEnv().timeAware() }
    }

    @Test
    func timeAwareUsesTheMakeSpec() async throws {
        var env = try await Gymnazo.make("CartPole").timeAware(normalizeTime: true)
        #expect(env.maxEpisodeSteps == 500)
        #expect(env.observationSpace.shape == [5])
        let reset = try env.reset(seed: 0)
        #expect(floats(reset.obs)[4] == 0)
        let step = try env.step(MLXArray(Int32(0)))
        #expect(abs(floats(step.obs)[4] - 1.0 / 500.0) < 1e-6)
    }

    @Test
    func timeAwareInsertsTimeIntoDictObservations() throws {
        let space = Dict([
            "a": Box(low: 0, high: 10, shape: [1]),
            "z": Box(low: 0, high: 10, shape: [2]),
        ])
        var env = try CompositeEnv(observationSpace: space, value: [1, 2, 3])
            .timeAware(maxEpisodeSteps: 5)
        let wrapped = try #require(env.observationSpace as? Dict)
        #expect(wrapped.spaces.keys.sorted() == ["a", "time", "z"])
        _ = try env.reset(seed: 0)
        #expect(try floats(env.step(MLXArray(Int32(0))).obs) == [1, 1, 2, 3])
        #expect(throws: GymnazoError.self) {
            try CompositeEnv(observationSpace: space, value: [1, 2, 3])
                .timeAware(maxEpisodeSteps: 5, dictTimeKey: "a")
        }
    }

    @Test
    func filterObservationSlicesDictAndTuple() throws {
        let dictSpace = Dict([
            "a": Box(low: 0, high: 10, shape: [1]),
            "b": Box(low: 0, high: 10, shape: [2]),
            "c": Box(low: 0, high: 10, shape: [1]),
        ])
        var dictEnv = try CompositeEnv(observationSpace: dictSpace, value: [1, 2, 3, 4])
            .filteringObservation(keys: ["c", "a"])
        let filtered = try #require(dictEnv.observationSpace as? Dict)
        #expect(filtered.spaces.keys.sorted() == ["a", "c"])
        let dictObs = try dictEnv.reset(seed: 0).obs
        #expect(floats(dictObs) == [1, 4])
        #expect(filtered.contains(dictObs))

        let tupleSpace = Tuple([
            Box(low: 0, high: 10, shape: [2]),
            Box(low: 0, high: 10, shape: [1]),
            Box(low: 0, high: 10, shape: [1]),
        ])
        var tupleEnv = try CompositeEnv(observationSpace: tupleSpace, value: [1, 2, 3, 4])
            .filteringObservation(indices: [2, 0])
        #expect(try floats(tupleEnv.reset(seed: 0).obs) == [4, 1, 2])

        #expect(throws: GymnazoError.self) {
            try CompositeEnv(observationSpace: dictSpace, value: [1, 2, 3, 4])
                .filteringObservation(keys: ["missing"])
        }
        #expect(throws: GymnazoError.self) {
            try CompositeEnv(observationSpace: tupleSpace, value: [1, 2, 3, 4])
                .filteringObservation(indices: [3])
        }
        #expect(throws: GymnazoError.self) {
            try EchoCountingEnv().filteringObservation(keys: ["a"])
        }
    }

    @Test
    func transformActionMapsActionsAndSpace() throws {
        let base = EchoCountingEnv()
        let source = Box(low: -1, high: 1, shape: [1])
        var env = base.actionsTransformed(actionSpace: source) { $0 * 2 }
        #expect((env.actionSpace as? Box)?.shape == [1])
        #expect(floats((env.actionSpace as! Box).high) == [1])
        _ = try env.reset(seed: 0)
        _ = try env.step(MLXArray([Float(0.5)]))
        #expect(base.actions == [1])
    }

    @Test
    func discretizeObservationMatchesGymnasiumBins() throws {
        let space = Box(low: MLXArray([Float(-1.2), -0.07]), high: MLXArray([Float(0.6), 0.07]))
        let base = CompositeEnv(observationSpace: space, value: [-0.4452088, 0])
        var env = try base.observationsDiscretized(bins: 10)
        let discrete = try #require(env.observationSpace as? Discrete)
        #expect(discrete.n == 100)
        let obs = try env.reset(seed: 0).obs
        #expect(ints(obs) == [45])
        #expect(discrete.contains(obs))

        var multi = try base.observationsDiscretized(bins: [10, 4], multidiscrete: true)
        let multiSpace = try #require(multi.observationSpace as? MultiDiscrete)
        let multiObs = try multi.reset(seed: 0).obs
        #expect(ints(multiObs) == [4, 2])
        #expect(multiSpace.contains(multiObs))

        let edges = env.revertObservation(MLXArray([Int32(45)]))
        #expect(abs(floats(edges.low)[0] - (-0.48)) < 1e-5)
        #expect(abs(floats(edges.high)[1] - 0.014) < 1e-5)

        let upperEdge = CompositeEnv(observationSpace: space, value: [0.6, 0.07])
        var clipped = try upperEdge.observationsDiscretized(bins: 10)
        #expect(try ints(clipped.reset(seed: 0).obs) == [99])

        let unbounded = CompositeEnv(
            observationSpace: Box(low: -.infinity, high: .infinity, shape: [1]),
            value: [0]
        )
        #expect(throws: GymnazoError.self) { try unbounded.observationsDiscretized(bins: 4) }
        #expect(throws: GymnazoError.self) { try base.observationsDiscretized(bins: [2, 2, 2]) }
    }

    @Test
    func discretizeActionUsesBinCenters() throws {
        let base = EchoCountingEnv(actionSpace: Box(low: -2, high: 2, shape: [1]))
        var env = try base.actionsDiscretized(bins: 4)
        #expect((env.actionSpace as? Discrete)?.n == 4)
        _ = try env.reset(seed: 0)
        for index in 0..<4 {
            _ = try env.step(MLXArray([Int32(index)]))
        }
        #expect(base.actions == [-1.5, -0.5, 0.5, 1.5])
        #expect(ints(env.revertAction(MLXArray([Float(0.4)]))) == [2])

        let inner = CompositeEnv(observationSpace: Box(low: -1, high: 1, shape: [2]), value: [0, 0])
        let flat = try DiscretizeAction(env: DummyBoxEnv(low: -1, high: 1, shape: [2]), bins: 10)
        #expect((flat.actionSpace as? Discrete)?.n == 100)
        let action = try flat.action(MLXArray([Int32(32)]))
        #expect(action.shape == [2])
        let values = floats(action)
        #expect(abs(values[0] - (-0.3)) < 1e-5)
        #expect(abs(values[1] - (-0.5)) < 1e-5)

        let multi = try DiscretizeAction(
            env: DummyBoxEnv(low: -1, high: 1, shape: [2]), bins: 10, multidiscrete: true)
        #expect(try floats(multi.action(MLXArray([Int32(3), Int32(2)]))) == floats(action))
        #expect(throws: GymnazoError.self) { try inner.actionsDiscretized(bins: 3) }
    }

    @Test
    func gymnasiumValidationChanges() throws {
        #expect(throws: GymnazoError.self) {
            try RescaleAction(env: DummyBoxEnv(), sourceLow: 1, sourceHigh: 1)
        }
        #expect(throws: GymnazoError.self) { try DummyBoxEnv().rewardsNormalized(gamma: 1.5) }
        #expect(throws: GymnazoError.self) { try DummyBoxEnv().rewardsNormalized(epsilon: 0) }
        #expect(throws: GymnazoError.self) { try DummyBoxEnv().observationsNormalized(epsilon: 0) }
        _ = try DummyBoxEnv().rewardsNormalized(gamma: 1)
    }
}
