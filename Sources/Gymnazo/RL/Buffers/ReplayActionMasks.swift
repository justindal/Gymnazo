import MLX

/// The action mask of the state after each stored transition. Rows without a mask allow every action.
struct ReplayActionMasks {
    private let actionCount: Int
    private var flags: [Bool]

    init(rows: Int, actionCount: Int) {
        self.actionCount = actionCount
        flags = Array(repeating: true, count: rows * actionCount)
    }

    /// Restores the rows that ``prefix(_:)`` returned.
    init(rows: Int, prefix: MLXArray) {
        self.init(rows: rows, actionCount: prefix.dim(1))
        let saved = prefix.asArray(Bool.self).prefix(flags.count)
        flags.replaceSubrange(0..<saved.count, with: saved)
    }

    mutating func write(_ mask: [Bool]?, at row: Int) {
        flags.replaceSubrange(
            range(row), with: mask ?? Array(repeating: true, count: actionCount))
    }

    func gather(_ rows: [Int]) -> MLXArray {
        MLXArray(rows.flatMap { flags[range($0)] }, [rows.count, actionCount])
    }

    func prefix(_ rows: Int) -> MLXArray {
        MLXArray(Array(flags[0..<(rows * actionCount)]), [rows, actionCount])
    }

    private func range(_ row: Int) -> Range<Int> {
        (row * actionCount)..<((row + 1) * actionCount)
    }
}
