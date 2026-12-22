import Dispatch

/// An agent that runs on its own dispatch queue instead of Swift's shared threads.
///
/// Training blocks its thread while it waits for the GPU. On the shared threads, one training
/// agent per core would keep every other task in the app from starting.
protocol QueuedAgent: Actor {
    nonisolated var queue: DispatchSerialQueue { get }
    /// The earliest time that ``runWaitingCalls()`` gives way to other calls again.
    var nextWaitingCalls: DispatchTime { get set }
}

extension QueuedAgent {
    /// Runs the calls that arrived since the last time, such as `stop()`.
    ///
    /// Training otherwise suspends only for callbacks, so without any the calls would wait until
    /// it finishes. Giving way costs a few microseconds, which would slow down tabular training,
    /// so this does it at most once per millisecond.
    func runWaitingCalls() async {
        guard DispatchTime.now() >= nextWaitingCalls else { return }
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            queue.async { continuation.resume() }
        }
        nextWaitingCalls = .now() + .milliseconds(1)
    }
}
