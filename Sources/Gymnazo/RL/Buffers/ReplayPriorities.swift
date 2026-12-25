import Foundation

/// The priority of each replay row, in a tree of sums that finds a row in a few steps.
///
/// A row is sampled in proportion to its priority, and never when that is 0.
struct ReplayPriorities {
    var settings: PrioritizedReplay
    /// The highest priority so far. New transitions get it, so that each is likely to be used once.
    private(set) var highest: Float
    /// The sum at index 1, the two sums it adds up at 2 and 3, and so on. The rows come last.
    private var sums: [Double]
    private let firstRow: Int

    init(rows: Int, settings: PrioritizedReplay, highest: Float = 1) {
        self.settings = settings
        self.highest = highest
        var width = 1
        while width < rows { width *= 2 }
        firstRow = width
        sums = Array(repeating: 0, count: 2 * width)
    }

    /// Restores the rows that ``prefix(_:)`` returned.
    init(rows: Int, settings: PrioritizedReplay, highest: Float, prefix: [Float]) {
        self.init(rows: rows, settings: settings, highest: highest)
        for (row, priority) in prefix.enumerated() { sums[firstRow + row] = Double(priority) }
        for index in stride(from: firstRow - 1, to: 0, by: -1) {
            sums[index] = sums[2 * index] + sums[2 * index + 1]
        }
    }

    subscript(row: Int) -> Float { Float(sums[firstRow + row]) }

    func prefix(_ rows: Int) -> [Float] {
        sums[firstRow..<(firstRow + rows)].map(Float.init)
    }

    mutating func addTransition(at row: Int) { set(highest, at: row) }

    mutating func removeTransition(at row: Int) { set(0, at: row) }

    /// Sets the priority of a row from the error of its latest prediction.
    mutating func update(error: Float, at row: Int) {
        let priority = Float(pow(Double(abs(error)) + settings.epsilon, settings.alpha))
        // A network that has diverged predicts no numbers, which would spoil every sum.
        guard priority.isFinite else { return set(highest, at: row) }
        highest = max(highest, priority)
        set(priority, at: row)
    }

    private mutating func set(_ priority: Float, at row: Int) {
        var index = firstRow + row
        sums[index] = Double(priority)
        while index > 1 {
            index /= 2
            sums[index] = sums[2 * index] + sums[2 * index + 1]
        }
    }

    /// Draws one row from each of `count` equal shares of the total priority.
    func sample(_ count: Int, using generator: inout SeededGenerator) -> [Int] {
        (0..<count).map { share in
            let position = (Double(share) + Double.random(in: 0..<1, using: &generator))
            return row(at: position / Double(count) * sums[1])
        }
    }

    /// Returns the row where the priorities before it add up to `target`.
    private func row(at target: Double) -> Int {
        var target = target
        var index = 1
        while index < firstRow {
            index *= 2
            // Rounding can leave a target behind the last row that has a priority.
            if target >= sums[index], sums[index + 1] > 0 {
                target -= sums[index]
                index += 1
            }
        }
        return index - firstRow
    }

    /// The loss weight of each row, which makes up for how often it is sampled. The largest is 1.
    func weights(of rows: [Int], beta: Double) -> [Float] {
        let lowest = rows.map { self[$0] }.min() ?? 1
        return rows.map { Float(pow(Double(lowest / self[$0]), beta)) }
    }
}
