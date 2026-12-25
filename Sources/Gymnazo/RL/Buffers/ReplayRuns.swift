/// The training runs that wrote the transitions in a replay buffer, oldest first.
///
/// A run starts by resetting its environments, so no episode goes on from one run into the next.
/// Within a run, the environments take turns, so the next transition of the same environment is
/// ``Run/numEnvs`` transitions later. Transitions are numbered in the order they were written.
struct ReplayRuns {
    struct Run: Codable, Equatable {
        /// The number of the run's first transition.
        var start: Int
        /// The number of environments that took turns. It is 0 for a row that holds no transition,
        /// only the last observation of the run before.
        var numEnvs: Int
    }

    private(set) var runs: [Run]
    /// The number of transitions written so far.
    private(set) var written = 0

    init(numEnvs: Int) {
        runs = [Run(start: 0, numEnvs: numEnvs)]
    }

    /// Restores saved runs. `count` is the number of transitions in the buffer.
    init(runs: [Run], count: Int) {
        self.runs = runs
        written = count
    }

    mutating func begin(numEnvs: Int) {
        if runs.last?.start == written { runs.removeLast() }
        runs.append(Run(start: written, numEnvs: numEnvs))
    }

    /// Counts new transitions, and forgets the runs that a buffer of `capacity` no longer holds.
    mutating func write(_ count: Int, capacity: Int) {
        written += count
        let oldest = written - capacity
        while runs.count > 1, runs[1].start <= oldest { runs.removeFirst() }
    }

    /// Whether the next transition is the first one of a run that follows another run.
    var isBetweenRuns: Bool { runs.count > 1 && runs.last?.start == written }

    /// Counts a row that keeps the last observation of the previous run. Call it only between runs.
    mutating func writeLastObservation() {
        runs.insert(Run(start: written, numEnvs: 0), at: runs.count - 1)
        written += 1
        runs[runs.count - 1].start = written
    }

    /// Whether some rows hold no transition.
    var hasRowsWithoutTransition: Bool { runs.contains { $0.numEnvs == 0 } }

    /// Returns the numbers of the transitions in the run that wrote `transition`, and its
    /// environments.
    func run(of transition: Int) -> (transitions: Range<Int>, numEnvs: Int) {
        var low = 0
        var high = runs.count
        while high - low > 1 {
            let middle = (low + high) / 2
            if runs[middle].start <= transition { low = middle } else { high = middle }
        }
        let end = high < runs.count ? runs[high].start : written
        return (runs[low].start..<end, runs[low].numEnvs)
    }

    /// The runs of the newest `count` transitions, numbered from the oldest of those.
    func saved(count: Int) -> [Run] {
        let oldest = written - count
        return runs.map { Run(start: max(0, $0.start - oldest), numEnvs: $0.numEnvs) }
    }
}
