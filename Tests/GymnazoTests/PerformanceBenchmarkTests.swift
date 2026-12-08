import MLX
import Testing

@testable import Gymnazo

@Suite("Performance benchmark helpers")
struct PerformanceBenchmarkTests {
    @Test
    func benchmarkStepReportsAPositiveRate() throws {
        var env = CartPole()
        let rate = try benchmarkStep(env: &env, targetDuration: .milliseconds(200), seed: 0)
        #expect(rate > 0)
    }

    @Test
    func benchmarkInitReportsAPositiveRate() throws {
        let rate = try benchmarkInit(targetDuration: .milliseconds(200), seed: 0) { CartPole() }
        #expect(rate > 0)
    }

    @Test
    func benchmarkRenderReportsAPositiveRate() throws {
        var env = CartPole(renderMode: .rgbArray)
        _ = try env.reset(seed: 0)
        let rate = try benchmarkRender(env: env, targetDuration: .milliseconds(200))
        #expect(rate > 0)
    }

    @Test
    func benchmarkRenderRequiresARenderMode() {
        #expect(throws: GymnazoError.self) {
            _ = try benchmarkRender(env: CartPole(), targetDuration: .milliseconds(10))
        }
    }
}
