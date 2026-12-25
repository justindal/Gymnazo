import MLX
import Testing

@testable import Gymnazo

final class DummyBoxEnv: Env {
    let actionSpace: any Space
    let observationSpace: any Space
    var spec: EnvSpec? = nil
    var renderMode: RenderMode? = nil

    init(low: Float = -2.0, high: Float = 2.0, shape: [Int] = [2]) {
        self.actionSpace = Box(low: low, high: high, shape: shape, dtype: .float32)
        self.observationSpace = Box(low: low, high: high, shape: shape, dtype: .float32)
    }

    func step(_ action: MLXArray) throws -> Step {
        return Step(obs: action, reward: 0.0, terminated: false, truncated: false, info: [:])
    }

    func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let zeros = MLXArray.zeros(actionSpace.shape ?? [1], type: Float.self)
        return Reset(obs: zeros, info: [:])
    }
}

final class DummyDiscreteEnv: Env {
    let actionSpace: any Space = Discrete(n: 3)
    let observationSpace: any Space = Box(low: -1.0, high: 1.0, shape: [1], dtype: .float32)
    var spec: EnvSpec? = nil
    var renderMode: RenderMode? = nil

    func step(_ action: MLXArray) throws -> Step {
        Step(obs: action, reward: 0.0, terminated: false, truncated: false, info: [:])
    }

    func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        Reset(obs: MLXArray([0.0 as Float]), info: [:])
    }
}

@Suite("Action wrappers on Box spaces")
struct ActionWrappersTests {
    @Test
    func testClipAction() async throws {
        let env = DummyBoxEnv(low: -1.0, high: 1.0, shape: [3])
        var wrapper = ClipAction(env: env)
        _ = try wrapper.reset(seed: 0, options: nil)
        let action = MLXArray([2.0 as Float, -2.0 as Float, 0.5 as Float])
        let result = try wrapper.step(action)
        let obs = result.obs.asArray(Float.self)
        #expect(abs(obs[0] - 1.0) < 1e-6)
        #expect(abs(obs[1] - (-1.0)) < 1e-6)
        #expect(abs(obs[2] - 0.5) < 1e-6)
    }

    @Test
    func testRescaleAction() async throws {
        let env = DummyBoxEnv(low: 0.0, high: 2.0, shape: [2])
        var wrapper = try RescaleAction(env: env, sourceLow: -1.0, sourceHigh: 1.0)
        _ = try wrapper.reset(seed: 0, options: nil)

        let action = MLXArray([-1.0 as Float, 1.0 as Float])
        let result = try wrapper.step(action)
        let obs = result.obs.asArray(Float.self)
        #expect(abs(obs[0] - 0.0) < 1e-6)
        #expect(abs(obs[1] - 2.0) < 1e-6)
    }

    @Test
    func testClipActionThrowsForNonBoxSpace() async throws {
        let env = DummyDiscreteEnv()
        var wrapper = ClipAction(env: env)
        _ = try wrapper.reset(seed: 0, options: nil)

        do {
            _ = try wrapper.step(MLXArray([1.0 as Float]))
            Issue.record("Expected ClipAction to throw on non-Box action space")
        } catch let error as GymnazoError {
            #expect(
                error
                    == .invalidActionType(
                        expected: "Box",
                        actual: "Discrete"
                    )
            )
        } catch {
            Issue.record("Expected GymnazoError, got \(error)")
        }
    }

    @Test
    func testRescaleActionThrowsForNonBoxSpace() async throws {
        let env = DummyDiscreteEnv()
        var wrapper = RescaleAction(env: env)
        _ = try wrapper.reset(seed: 0, options: nil)

        do {
            _ = try wrapper.step(MLXArray([1.0 as Float]))
            Issue.record("Expected RescaleAction to throw on non-Box action space")
        } catch let error as GymnazoError {
            #expect(
                error
                    == .invalidActionType(
                        expected: "Box",
                        actual: "Discrete"
                    )
            )
        } catch {
            Issue.record("Expected GymnazoError, got \(error)")
        }
    }

    @Test
    func rescaleActionAdvertisesItsSourceRange() throws {
        let base = DummyBoxEnv(low: -2.0, high: 2.0, shape: [2])
        let standard: any Env = try base.actionsRescaled()
        let standardSpace = try #require(standard.actionSpace as? Box)
        #expect(standardSpace.shape == [2])
        #expect(standardSpace.low.asArray(Float.self) == [-1, -1])
        #expect(standardSpace.high.asArray(Float.self) == [1, 1])

        let custom: any Env = try base.actionsRescaled(from: (low: 0, high: 10))
        let customSpace = try #require(custom.actionSpace as? Box)
        #expect(customSpace.low.asArray(Float.self) == [0, 0])
        #expect(customSpace.high.asArray(Float.self) == [10, 10])

        let discrete: any Env = RescaleAction(env: DummyDiscreteEnv())
        #expect(discrete.actionSpace is Discrete)
    }

    @Test
    func doubleActionsAreConverted() throws {
        let action = MLXArray([4.0, -0.5])
        #expect(action.dtype == .float64)

        let base = DummyBoxEnv(low: -2.0, high: 2.0, shape: [2])
        let clipped = try base.actionsClipped().step(action).obs
        #expect(clipped.dtype == .float32)
        #expect(clipped.asArray(Float.self) == [2, -0.5])

        let rescaled = try base.actionsRescaled().step(action).obs
        #expect(rescaled.asArray(Float.self) == [2, -1])

        #expect(!base.actionSpace.contains(action))
        #expect(base.actionSpace.contains(MLXArray([1.0, -0.5])))
    }

    @Test
    @MainActor
    func vectorWrappersConvertDoubleActions() throws {
        let vector = try SyncVectorEnv(envFns: [
            { DummyBoxEnv(low: -2.0, high: 2.0, shape: [2]) },
            { DummyBoxEnv(low: -2.0, high: 2.0, shape: [2]) },
        ])
        let actions = [MLXArray([4.0, -0.5]), MLXArray([0.0, -4.0])]
        #expect(
            try vector.actionsClipped().actions(actions).map { $0.asArray(Float.self) }
                == [[2, -0.5], [0, -2]])
        #expect(
            try vector.actionsRescaled().actions(actions).map { $0.asArray(Float.self) }
                == [[2, -1], [0, -2]])
    }
}
