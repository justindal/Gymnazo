//
//  BoundedConcurrency.swift
//

/// Checks a vector's `maxConcurrency` setting: `nil` (no limit) or a positive count.
func validatedMaxConcurrency(_ maxConcurrency: Int?) throws -> Int? {
    if let maxConcurrency, maxConcurrency < 1 {
        throw GymnazoError.invalidConfiguration(
            "maxConcurrency must be a positive integer or nil, got \(maxConcurrency)."
        )
    }
    return maxConcurrency
}

/// Runs `jobs` concurrently with at most `maxConcurrency` running at once and returns
/// their results in job order.
///
/// A new job starts as soon as a running one finishes, like Gymnasium's
/// `AsyncVectorEnv(max_concurrency=...)` semaphore. `nil` runs every job at once.
func boundedConcurrentResults<Value: Sendable>(
    _ jobs: [@Sendable () async throws -> Value],
    maxConcurrency: Int?
) async throws -> [Value] {
    guard !jobs.isEmpty else { return [] }
    let limit = min(maxConcurrency ?? jobs.count, jobs.count)
    return try await withThrowingTaskGroup(of: (Int, Value).self) { group in
        var next = 0
        func startNext() {
            let index = next
            let job = jobs[index]
            group.addTask { (index, try await job()) }
            next += 1
        }
        while next < limit {
            startNext()
        }
        var results = [Value?](repeating: nil, count: jobs.count)
        while let (index, value) = try await group.next() {
            results[index] = value
            if next < jobs.count {
                startNext()
            }
        }
        return try results.map { value in
            guard let value else {
                throw GymnazoError.invalidState(
                    "A vector operation completed without a result for every environment."
                )
            }
            return value
        }
    }
}
