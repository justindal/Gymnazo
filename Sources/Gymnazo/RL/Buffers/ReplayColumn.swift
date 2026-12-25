import Foundation
import MLX

/// One field of every replay transition, kept in ordinary memory.
///
/// Reading or writing a row of an `MLXArray` takes GPU work that would wait behind running gradient
/// steps. Copies of a column share their memory until one of them changes.
struct ReplayColumn {
    let rowShape: [Int]
    let dtype: DType
    private let rowBytes: Int
    private var bytes: Data

    /// Creates a column of zeros.
    init(rows: Int, rowShape: [Int], dtype: DType) {
        self.rowShape = rowShape
        self.dtype = dtype
        rowBytes = rowShape.reduce(1, *) * dtype.size
        bytes = Data(count: rows * rowBytes)
    }

    /// Copies the rows `source` of `values`, which has this column's type, to the rows from `row` on.
    mutating func write(_ values: MLXArray, rows source: Range<Int>, at row: Int) {
        precondition(values.dtype == dtype)
        let rowBytes = rowBytes
        guard rowBytes > 0, !source.isEmpty else { return }
        withExtendedLifetime(values) {
            let data = values.asData(access: .noCopyIfContiguous).data
            data.withUnsafeBytes { from in
                bytes.withUnsafeMutableBytes { to in
                    let destination = row * rowBytes..<(row + source.count) * rowBytes
                    let origin = source.lowerBound * rowBytes..<source.upperBound * rowBytes
                    UnsafeMutableRawBufferPointer(rebasing: to[destination])
                        .copyMemory(from: UnsafeRawBufferPointer(rebasing: from[origin]))
                }
            }
        }
    }

    /// Returns the given rows as an array of shape `leadingShape + rowShape`, with zeros for `nil`.
    func gather(_ rows: [Int?], leadingShape: [Int]) -> MLXArray {
        let rowBytes = rowBytes
        var batch = Data(count: rows.count * rowBytes)
        if rowBytes > 0 {
            bytes.withUnsafeBytes { from in
                batch.withUnsafeMutableBytes { to in
                    for (index, row) in rows.enumerated() {
                        guard let row else { continue }
                        let destination = index * rowBytes..<(index + 1) * rowBytes
                        let origin = row * rowBytes..<(row + 1) * rowBytes
                        UnsafeMutableRawBufferPointer(rebasing: to[destination])
                            .copyMemory(from: UnsafeRawBufferPointer(rebasing: from[origin]))
                    }
                }
            }
        }
        return MLXArray(batch, leadingShape + rowShape, dtype: dtype)
    }

    /// Returns the first `rows` rows.
    func prefix(_ rows: Int) -> MLXArray {
        MLXArray(bytes.prefix(rows * rowBytes), [rows] + rowShape, dtype: dtype)
    }
}
