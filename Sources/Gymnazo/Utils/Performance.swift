import Foundation
import MLX

// Gymnasium's `gymnasium.utils.performance` helpers: benchmark_step,
// benchmark_init and benchmark_render. Each runs for about `targetDuration`
// and returns how many operations completed per second.

/// Measures environment steps per second with random actions (Gymnasium's `benchmark_step`).
///
/// The environment is reset with `seed` first, and reset again whenever an
/// episode terminates or truncates. Each observation is evaluated so lazy MLX
/// work is counted.
///
/// - Parameters:
///   - env: The environment to step. It is left wherever the benchmark stopped.
///   - targetDuration: How long to run. Default 5 seconds.
///   - seed: Seed for the first reset and the sampled actions.
/// - Returns: Steps per second.
/// - Throws: If reset or step fails.
public func benchmarkStep<E: Env>(
    env: inout E,
    targetDuration: Duration = .seconds(5),
    seed: UInt64? = nil
) throws -> Double {
    var key = MLX.key(seed ?? UInt64.random(in: 0...UInt64.max))
    let clock = ContinuousClock()
    _ = try env.reset(seed: seed, options: nil)
    var steps = 0
    let start = clock.now
    while clock.now - start < targetDuration {
        let keys = MLX.split(key: key)
        key = keys.0
        let action = env.actionSpace.sample(key: keys.1)
        let result = try env.step(action)
        MLX.eval(result.obs)
        steps += 1
        if result.terminated || result.truncated {
            _ = try env.reset(seed: nil, options: nil)
        }
    }
    return rate(steps, since: start, clock: clock)
}

/// Measures environment creations per second, each followed by a reset
/// (Gymnasium's `benchmark_init`).
///
/// - Parameters:
///   - targetDuration: How long to run. Default 5 seconds.
///   - seed: Seed passed to each reset.
///   - makeEnv: Creates one environment.
/// - Returns: Creations per second.
/// - Throws: If creation or reset fails.
public func benchmarkInit<E: Env>(
    targetDuration: Duration = .seconds(5),
    seed: UInt64? = nil,
    makeEnv: () throws -> E
) throws -> Double {
    let clock = ContinuousClock()
    var inits = 0
    let start = clock.now
    while clock.now - start < targetDuration {
        var env = try makeEnv()
        let result = try env.reset(seed: seed, options: nil)
        MLX.eval(result.obs)
        env.close()
        inits += 1
    }
    return rate(inits, since: start, clock: clock)
}

/// Measures `render()` calls per second (Gymnasium's `benchmark_render`).
///
/// The environment should already be reset and have a render mode set.
///
/// - Parameters:
///   - env: The environment to render.
///   - targetDuration: How long to run. Default 5 seconds.
/// - Returns: Renders per second.
/// - Throws: If the environment has no render mode or rendering fails.
public func benchmarkRender<E: Env>(
    env: E,
    targetDuration: Duration = .seconds(5)
) throws -> Double {
    guard env.renderMode != nil else {
        throw GymnazoError.invalidConfiguration("benchmarkRender requires an environment with a render mode.")
    }
    let clock = ContinuousClock()
    var renders = 0
    let start = clock.now
    while clock.now - start < targetDuration {
        _ = try env.render()
        renders += 1
    }
    return rate(renders, since: start, clock: clock)
}

private func rate(_ count: Int, since start: ContinuousClock.Instant, clock: ContinuousClock)
    -> Double
{
    let elapsed = clock.now - start
    let seconds =
        Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
    return seconds > 0 ? Double(count) / seconds : 0
}
